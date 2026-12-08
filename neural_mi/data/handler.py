# neural_mi/data/handler.py
import warnings

import numpy as np
from collections import OrderedDict
from typing import Optional

from .processors import PROCESSORS, _UNUSED_SPIKE_WARNED
from .static import StaticDataset
from .shift_windowing import resolve_step_size
from torch.utils.data import Dataset
from neural_mi.messages import logger, user_stacklevel

def _truncate_leading(data, min_len: int):
    """Truncate the leading (sample) dimension to ``min_len``, whether
    ``data`` is a plain tensor or a tuple of tensors sharing that dimension
    (``StaticDataset``'s pair, the joint term's X of a difference). A naive
    ``data[:min_len]``
    on a raw tuple would slice the *outer* 2-element tuple instead of
    truncating each inner tensor.
    """
    if isinstance(data, tuple):
        return tuple(d[:min_len] for d in data)
    return data[:min_len]


# Retention warnings are raised where windowing happens, which is once per
# task. A rigorous run builds 55 gamma-chunks and a sweep one dataset per
# combination, so an undeduplicated warning repeats until it is ignored.
# Warned once per run: the advice does not change between tasks, and the
# per-task numbers are carried in the results frame for anyone who wants
# them. Per process, so a worker pool reports at most once per worker.
_RETENTION_WARNED = set()


def reset_retention_warnings() -> None:
    """Clear the retention-warning dedup cache, called once per ``run()``."""
    _RETENTION_WARNED.clear()
    _UNUSED_SPIKE_WARNED.clear()



def report_retention(per_stream_valid, kept):
    """``(built, retained, retention)`` for windows kept where every stream is valid, warned about once
    per run when fewer than half are kept.

    Retention is part of the result, not just an internal detail: it says what
    fraction of the recording the estimate covers, and so whether a per-window
    figure is per window or per kept window.
    """
    built, retained = int(kept.size), int(kept.sum())
    retention = retained / built if built else 0.0
    if retention < 0.5 and built and 'low' not in _RETENTION_WARNED:
        _RETENTION_WARNED.add('low')
        # Named per stream, so a bundle of three says which of the three
        # did the dropping instead of leaving the caller to guess.
        dropped_by = [f"{name.upper()} ({int((~valid).sum())})"
                      for name, valid in per_stream_valid.items() if not valid.all()]
        warnings.warn(
            f"Window coverage validation kept {retained} of "
            f"{built} windows ({retention:.1%}). "
            f"Dropped per stream: {' and '.join(dropped_by) or 'coverage rules'}. "
            f"The estimate describes the retained windows only. A per-window "
            f"figure is per retained window. For spike data, "
            f"{{'drop_empty_windows': False}} in the stream's processor "
            f"parameters keeps silent windows and estimates the unrestricted "
            f"quantity. Retention falls quickly as more variables are required "
            f"to be simultaneously valid. This is reported once per run. The "
            f"per-task values are in result.runs as 'window_retention'.",
            UserWarning, stacklevel=user_stacklevel()
        )
    return built, retained, retention


class WindowManager:
    """Centralized manager for creating and aligning temporal windows."""

    def __init__(self, window_size, t_start=None, t_end=None, step_size=None):
        self.window_size = window_size
        self.step_size = step_size  # None = step of one whole window, so windows tile
        self.t_start = t_start
        self.t_end = t_end
        self.window_times = None
        self.valid_windows = None
        self.n_windows = 0
        self._observers = []  # Datasets that need to be notified
        if t_start is not None and t_end is not None:
            self.create_windows()
        
    def register_observer(self, observer):
        """Register a dataset to be notified of changes."""
        if observer not in self._observers:
            self._observers.append(observer)
    
    def _notify_observers(self):
        """Notify all registered datasets of window changes (lightweight updates only)."""
        for observer in self._observers:
            observer._on_window_manager_updated()

    def update_parameters(self, window_size=None, t_start=None, t_end=None, step_size=None):
        """Update window parameters and regenerate windows."""
        if window_size is not None:
            self.window_size = window_size
        if step_size is not None:
            self.step_size = step_size
        if t_start is not None:
            self.t_start = t_start
        if t_end is not None:
            self.t_end = t_end

        if self.t_start is not None and self.t_end is not None:
            self.create_windows()
            self._notify_observers()

    def resolve_step(self):
        """The step between two window starts in time units: ``step_size`` as given, or one window when it
        is ``None`` (:func:`neural_mi.data.shift_windowing.resolve_step_size`)."""
        return resolve_step_size(self.window_size, self.step_size)

    def create_windows(self):
        """Create window times for a given temporal range."""
        if self.t_start is None or self.t_end is None:
            raise RuntimeError("t_start and t_end parameters need to be set to create windows")
        step = self.resolve_step()
        self.window_times = np.arange(self.t_start, self.t_end, step)
        self.n_windows = len(self.window_times)
        # Initialize all windows as valid - will be updated by datasets
        self.valid_windows = np.full(self.window_times.size, True, dtype=bool)

    def __len__(self):
        """len() will return however many valid windows there are"""
        return self.n_windows


def _trailing_width(data):
    """Size of a built dataset tensor's trailing axis.

    Returns a tuple of widths for the compound ``(a_data, c_data)`` path, and
    ``None`` when the side is absent. Used by the ``*_window_width`` properties
    on both paired dataset classes, so the two report the width the same way.
    """
    if data is None:
        return None
    if isinstance(data, tuple):
        return tuple(d.shape[-1] for d in data)
    return data.shape[-1]


class _NamedStreams:
    """Holds an ordered mapping of named streams, and the parts of the API that
    do not care whether the streams carry a window grid.

    Shared by :class:`AlignedStreams` and :class:`AlignedStaticStreams` so the
    accessors, the length and the per-stream noise/precision helpers exist once.
    What differs between the two is alignment: a grid and a validity fold on one
    side, a truncation to a common length on the other.
    """

    def _adopt_streams(self, streams, owner):
        """Store the streams in order, dropping ``None`` entries."""
        self._streams = OrderedDict(
            (name, ds) for name, ds in streams.items() if ds is not None
        )
        if not self._streams:
            raise ValueError(
                f"{owner} needs at least one stream and every entry was None."
            )

    @property
    def stream_names(self):
        """The streams' names, in order."""
        return tuple(self._streams)

    def stream(self, name):
        """One stream's dataset by name, or ``None`` if it is absent."""
        return self._streams.get(name)

    @property
    def _reference_stream(self):
        """The first stream, which fixes the sample count for the bundle."""
        return next(iter(self._streams.values()))

    def __len__(self):
        return len(self._reference_stream)

    def __getitem__(self, idx):
        return tuple(dataset[idx] for dataset in self._streams.values())


class AlignedStreams(_NamedStreams, Dataset):
    """Any number of named streams sharing one window grid.

    Alignment is a fold, not a pairwise operation: the grid spans the range
    every stream covers, and a window survives only where every stream is
    valid. Writing those folds over a collection instead of over a fixed pair
    is what lets a third stream share the grid instead of deriving its own and being reconciled afterwards, the point where window origins can disagree.

    Streams are ordered, and the first is the reference for length. A ``None``
    entry is dropped, so a one-stream bundle is the same code path with one
    element and needs no special case.

    :class:`PairedTemporalDataset` is this class with the two names ``'x'`` and
    ``'y'`` and the pair-shaped accessors callers already use.
    """

    def __init__(self, streams, window_size=None,
                 t_start=None, t_end=None,
                 validate_windows=True,
                 step_size=None):
        """
        Parameters
        ----------
        streams : mapping of str to TemporalWindowDataset
            Named streams, not yet initialized with windows. Order is kept, and
            entries whose value is ``None`` are dropped.
        window_size : float
            Window size in time units, shared by every stream.
        t_start, t_end : float, optional
            Bounds for the grid. Defaults to the range every stream covers.
        validate_windows : bool, optional
            Keep only windows where every stream has data. Akin to a
            conditional MI on the presence of data.
        step_size : float or int, optional
            Step between consecutive window starts. See
            :class:`PairedTemporalDataset`.
        """
        self._adopt_streams(streams, 'AlignedStreams')
        self.validate_windows = validate_windows
        # Defined unconditionally so callers can read retention without having
        # to know whether validation ran; 1.0 is the truthful value when it did
        # not, since nothing was dropped.
        self.n_windows_built = 0
        self.n_windows_retained = 0
        self.window_retention = 1.0

        if window_size is None:
            raise ValueError("window_size must be provided")
        self.window_manager = WindowManager(window_size, step_size=step_size)
        self._initialize_windows(t_start, t_end)
        for dataset in self._streams.values():
            dataset.set_window_manager(self.window_manager)
        self._build_windows()

        logger.info(f"Created {self.window_manager.n_windows} aligned windows")

    def _initialize_windows(self, t_start, t_end):
        """Create windows over the range every stream covers."""
        extents = [ds.get_temporal_extent() for ds in self._streams.values()]
        data_start = max(start for start, _ in extents)
        # The windows start before every stream's own bound: within the samples
        # of a stream on a regular clock (temporal._SampledStream).
        data_end = min(ds.window_starts_end(self.window_manager.window_size) for ds in self._streams.values())
        # Apply user-specified bounds if provided
        final_start = t_start if t_start is not None else data_start
        final_end = t_end if t_end is not None else data_end
        if final_start >= final_end:
            raise ValueError(
                f"Invalid temporal range: t_start={final_start}, t_end={final_end}"
            )

        self.window_manager.update_parameters(t_start=final_start, t_end=final_end)

    def _build_windows(self):
        """Move every stream into windows, then keep the ones all of them share."""
        # Step 1: Move data to ALL windows, for every stream
        for dataset in self._streams.values():
            dataset.move_data_to_windows()
        # Step 2: Validate and filter if requested
        if self.validate_windows:
            per_stream_valid = OrderedDict(
                (name, dataset.validate_window_coverage())
                for name, dataset in self._streams.items()
            )
            # Only keep windows valid for EVERY stream
            combined_valid = np.logical_and.reduce(list(per_stream_valid.values()))
            self.n_windows_built, self.n_windows_retained, self.window_retention = \
                report_retention(per_stream_valid, combined_valid)

            # Step 3: Update WindowManager's tracking
            self.window_manager.valid_windows = combined_valid
            self.window_manager.n_windows = int(combined_valid.sum())
            # Step 4: Apply the same mask to every stream
            for dataset in self._streams.values():
                dataset.remove_invalid_windows()
            if self.window_manager.n_windows == 0:
                raise ValueError("No valid windows after checking data coverage")
            self.window_manager.window_times = self.window_manager.window_times[combined_valid]
            self.window_manager.valid_windows = np.ones(self.window_manager.n_windows, dtype=bool)

            logger.info(
                f"Window coverage: {self.window_manager.n_windows}/{len(combined_valid)} "
                f"windows have sufficient data"
            )
        else:
            self.window_manager.n_windows = len(self.window_manager.window_times)

    def set_window_size(self, window_size):
        """Change window size and rebuild windows."""
        self.window_manager.update_parameters(window_size=window_size)
        self._build_windows()


class _PairAccessors:
    """The ``x``/``y`` names for the first two streams of a bundle.

    Both paired classes present the same surface, so it lives here once: the
    two datasets by name, their data, their per-side window
    widths, and the pair-shaped noise/precision signatures. Read-only, because
    nothing outside ``__init__`` ever rebound them; callers mutate the dataset
    objects these return.
    """

    @property
    def x_dataset(self):
        return self._streams['x']

    @property
    def y_dataset(self):
        return self._streams.get('y')

    # Small properties for convenient access to main data
    @property
    def x_data(self):
        return self.x_dataset.data

    @property
    def y_data(self):
        return self.y_dataset.data

    @property
    def x_window_width(self):
        """Width of X's built window, read off the trailing axis.

        What that axis counts depends on the processor, and only one of the
        three counts time, so read it against the processor type instead of on
        its own.

        * continuous: ``w`` time slots for ``window_size=w``, covering the
          half-open interval ``[t, t + w)``.
        * categorical: one slot per category under the default
          ``encoding='majority_vote'`` (and under ``'probability'``), and
          ``n_categories`` times the window's sample count under
          ``'full_trajectory'``. Never ``w``: the window size sets how many
          windows are built, not how wide this axis is.
        * spike: ``max_spikes_per_window`` spike slots, capped by the busiest
          window actually present, not a time axis either.

        The two sides therefore differ legitimately in a mixed-type pair, and
        indexing the tensor is otherwise the only way to see what was built.
        """
        return _trailing_width(self.x_dataset.data)

    @property
    def y_window_width(self):
        """Width of Y's built window, read off the trailing axis.

        What that axis counts depends on the processor, and only one of the
        three counts time, so read it against the processor type instead of on
        its own.

        * continuous: ``w`` time slots for ``window_size=w``, covering the
          half-open interval ``[t, t + w)``.
        * categorical: one slot per category under the default
          ``encoding='majority_vote'`` (and under ``'probability'``), and
          ``n_categories`` times the window's sample count under
          ``'full_trajectory'``. Never ``w``: the window size sets how many
          windows are built, not how wide this axis is.
        * spike: ``max_spikes_per_window`` spike slots, capped by the busiest
          window actually present, not a time axis either.

        The two sides therefore differ legitimately in a mixed-type pair, and
        indexing the tensor is otherwise the only way to see what was built.
        """
        return _trailing_width(self.y_dataset.data) if self.y_dataset is not None else None

    def __getitem__(self, idx):
        x_data = self.x_dataset[idx]
        y_data = self.y_dataset[idx] if self.y_dataset else None
        return x_data, y_data


class StreamBundle(_PairAccessors, AlignedStreams):
    """Any number of aligned streams, answering to ``x``/``y`` for the first two.

    The shape every mode can consume: a conditional or interaction run holds
    ``x``, ``y`` and ``w`` on one grid here, and downstream code that only knows
    about ``x_data``/``y_data`` keeps working because those names still resolve.
    """


class PairedTemporalDataset(StreamBundle):
    """Wrapper for paired X and Y datasets with temporal alignment.

    Two named streams over :class:`AlignedStreams`, plus the pair-shaped
    accessors (``x_data``, ``y_window_width``)
    that callers already use. The alignment itself lives in the base class,
    where it is written as a fold and so carries any number of streams.
    """

    def __init__(self, x_dataset, y_dataset=None,
                 window_size=None,
                 t_start=None, t_end=None,
                 validate_windows=True,
                 step_size=None):
        """
        Parameters
        ----------
        x_dataset : TemporalWindowDataset
            Dataset for X variable (not yet initialized with windows)
        y_dataset : TemporalWindowDataset, optional
            Dataset for Y variable (not yet initialized with windows)
        window_size : float
            Window size in time units
        t_start : float, optional
            Start time for windows
        t_end : float, optional
            End time for windows
        validate_windows : bool, optional
            Whether to return/use only "valid" windows where data is present
            Akin to a conditional MI on the presence of data
        step_size : float or int, optional
            Step between consecutive window starts, in the time units of
            ``window_size``. ``None`` (default) gives windows that tile without
            overlap (step = window_size), since a window covers
            ``[t, t + window_size)``.
        """
        super().__init__(
            OrderedDict((('x', x_dataset), ('y', y_dataset))),
            window_size=window_size, t_start=t_start, t_end=t_end,
            validate_windows=validate_windows, step_size=step_size,
        )

class AlignedStaticStreams(_NamedStreams, Dataset):
    """Any number of already-windowed streams, truncated to a common length.

    The static counterpart to :class:`AlignedStreams`: no grid and no window
    validity, since the caller has already done the windowing, but the same
    fold shape so a third stream needs no special case. Streams are ordered and
    the first is the reference.
    """

    def __init__(self, streams):
        self._adopt_streams(streams, 'AlignedStaticStreams')
        if len(self._streams) > 1:
            self._align_datasets()
        logger.info("Created AlignedStaticStreams")

    def _align_datasets(self):
        """Refuse streams whose rows do not line up one for one (data.plan.rows_line_up), as every call
        does with rows built already."""
        from neural_mi.data.plan import rows_line_up
        rows_line_up(OrderedDict((name, len(ds)) for name, ds in self._streams.items()))


class PairedDataset(_PairAccessors, AlignedStaticStreams):
    """
    Dataset object for when both X/Y are given processor type of None. 
    Assumes user already preprocessed data as much as they want, so avoids windowing or any temporal features.
    """

    def __init__(self, x_dataset, y_dataset=None):
        """
        Parameters
        ----------
        x_dataset : StaticDataset
            Dataset for X variable
        y_dataset : StaticDataset, optional
            Dataset for Y variable
        """
        super().__init__(OrderedDict((('x', x_dataset), ('y', y_dataset))))


def create_single_dataset(data, time, proc_type, proc_params, device=None, data_device='cpu'):
    """Create a dataset for a single variable.

    Parameters
    ----------
    data : array-like
        Raw data for this variable.
    time : array-like or None
        Time vector of a continuous or categorical stream. A spike stream reads none,
        because its values are the spike times, and a vector given for it is reported.
    proc_type : str or None
        Processor type: ``'continuous'``, ``'spike'``, ``'categorical'``, or
        ``None`` for pre-processed static data.
    proc_params : dict or None
        Processor-specific parameters extracted from ``processor_params_x/y``.
    device : str, optional
        Compute device. The data is stored on it only with ``data_device='auto'``.
    data_device : str, optional
        Device for storing dataset tensors.  Defaults to ``'cpu'``.  Pass
        ``'auto'`` to co-locate data with the compute device (useful for
        precision analysis where the same dataset is evaluated many times).
    """
    if proc_type is None:
        return StaticDataset(data, device=device, data_device=data_device)

    processor = PROCESSORS.get(proc_type)
    if processor is None:
        raise ValueError(f"Unknown processor type: '{proc_type}'.")
    # Every setting the processor takes, from the caller's parameters or the
    # schema's default (neural_mi.defaults.PROCESSOR_DEFAULTS).
    s = processor.resolve(proc_params)
    if processor.warn is not None:
        processor.warn(s, time)
    return processor.form(s).build(data, time, s, device=device, data_device=data_device)


def _written_step(prm) -> Optional[str]:
    """The step that the settings ``prm`` of one stream write, as they write it, or ``None``."""
    for key in ('step_size', 'step_fraction'):
        if prm.get(key) is not None:
            return f"{key}={prm[key]}"
    return None


def one_grid(params):
    """``(window_size, step)`` of the one grid the streams with ``params`` share, the step as a distance in
    the unit of the window.

    The grid's window and step are those of the first stream that names a
    ``window_size``. Its step is its ``step_size``, its ``step_fraction`` of the
    window, or one window when it names neither
    (:func:`~neural_mi.data.shift_windowing.resolve_step_size`). A stream asking
    for another window, or for a step that comes to another distance on that
    window, is refused, because one grid has one window and one step. A stream
    cut otherwise would sit on rows of its own. A step written as a distance and
    a step written as a fraction that come to one distance share the grid.
    """
    named = [(name, prm or {}) for name, prm in params.items()]
    owner = next((name for name, prm in named if prm.get('window_size') is not None), None)
    if owner is None:
        return None, None
    window_size = params[owner]['window_size']
    step = resolve_step_size(window_size, params[owner].get('step_size'), params[owner].get('step_fraction'))
    for name, prm in named:
        if name == owner:
            continue
        clash = None
        if prm.get('window_size') is not None and prm['window_size'] != window_size:
            clash = (f"window_size={prm['window_size']}", f"window_size={window_size}")
        elif _written_step(prm) is not None and abs(
                resolve_step_size(window_size, prm.get('step_size'), prm.get('step_fraction')) - step
        ) > 1e-12 * max(1.0, step):
            clash = (_written_step(prm), _written_step(params[owner]) or f"a step of one window ({step:g})")
        if clash is not None:
            asked, current = clash
            raise ValueError(
                f"Stream {name!r} asks for {asked} and stream {owner!r} for "
                f"{current}. The streams of one quantity share one grid, with one "
                f"window and one step. Set them equal, or place the stream yourself with "
                f"nmi.offset_quantity, whose spec says where each group of rows sits."
            )
    return window_size, step
