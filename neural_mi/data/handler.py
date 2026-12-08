# neural_mi/data/handler.py
import warnings

import numpy as np
from collections import OrderedDict
from typing import Optional

from .processors import PROCESSORS, _UNUSED_SPIKE_WARNED
from .static import StaticDataset
from .shift_windowing import resolve_step_size
from torch.utils.data import Dataset
from neural_mi.messages import user_stacklevel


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
        if t_start is not None and t_end is not None:
            self.create_windows()
        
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


class PairedDataset(Dataset):
    """The rows of X and Y that a task trains on, one row of each for every index. Each side is a dataset of
    rows built already (``StaticDataset``) or a tensor of rows. ``RowPlan.build`` builds it. X and Y whose rows
    do not line up one for one are refused, as every call refuses them (``data.plan.rows_line_up``)."""

    def __init__(self, x_dataset, y_dataset=None):
        from neural_mi.data.plan import rows_line_up
        self.x_dataset, self.y_dataset = x_dataset, y_dataset
        if y_dataset is not None:
            rows_line_up(OrderedDict((('x', len(x_dataset)), ('y', len(y_dataset)))))

    @property
    def x_data(self):
        return self.x_dataset.data

    @property
    def y_data(self):
        return self.y_dataset.data if self.y_dataset is not None else None

    def __len__(self):
        return len(self.x_dataset)

    def __getitem__(self, idx):
        return self.x_dataset[idx], (self.y_dataset[idx] if self.y_dataset is not None else None)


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
