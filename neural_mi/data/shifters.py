# neural_mi/data/shifters.py
"""The windowing behind a row plan's moves, and the rows a stride thins.

A :class:`~neural_mi.data.plan.RowPlan` of streams on a regular clock windows
each stream by sample number (`WindowShifter`, through `torch.Tensor.unfold`),
in its own samples, and `BundleShifter` keeps the streams in step: a shift is
drawn in the first stream's samples, within one step, and every other stream
moves by the same real time. Every epoch yields the same count of windows, so
the rows' indices, and every train, test and evaluation index computed against
them, stay valid from shift to shift, and only the content at each index
changes. Categorical streams are encoded after the unfold by the encoder
of the categorical processor (`encode_categories`). A stream without a `sample_rate` takes its period from its time
vector (`stream_period`) when that clock is regular.

The rows a quantity builds by offset (the named quantities, transfer entropy,
`custom_quantity`) move under ``use_random_window_offset`` when a ``stride`` above one
thins them: they are built at every step, and `RowPhaseShifter` keeps one in
every ``stride`` from a phase drawn each epoch. At ``stride=1`` they hold every
step already, and a shift by ``s`` would only relabel row ``i`` as row
``s + i``.

The rows of a plan on a grid in time move by `GridShifter`, which windows
every stream again at the starts of the rows plus the shift. `RoleShifter`
packs the moved rows into the roles of a term.

Evaluation never sees a shift. The Trainer measures `test_mi` and `train_mi`,
and everything derived from them, against a snapshot of the rows taken before
any shift.
"""
import warnings
from collections import OrderedDict
from functools import partial
from typing import Callable, Optional

import numpy as np
import torch

from neural_mi.data.arrays import float_tensor
from neural_mi.data.grid import samples_in
from neural_mi.data.processors.categorical import category_width, encode_categories, relabel_categorical_data
from neural_mi.data.rows import PHASES_KEY, Roles, kept_rows, pack
from neural_mi.defaults import processor_setting
from neural_mi.exceptions import InsufficientDataError
from neural_mi.messages import signal_name


def build_shifted_windows(raw: torch.Tensor, window_size: int, step_size: int,
                          shift: int, n_windows: int) -> torch.Tensor:
    """``(T, C)`` -> ``(n_windows, C, window_size)`` via ``unfold``, starting
    at raw sample ``shift``. A view-based slide, no interpolation, no
    time stamps, cost is independent of ``shift`` and negligible relative
    to a training epoch.
    """
    usable = raw[shift:]
    windows = usable.unfold(0, window_size, step_size)[:n_windows]  # (n_windows, C, window_size)
    return windows.contiguous()


def safe_n_windows(n_samples: int, window_size: int, step_size: int, max_shift: int = 0) -> int:
    """Windows of ``window_size`` every ``step_size`` that fit in ``n_samples`` at every shift up to
    ``max_shift`` samples.

    The count is the same at every epoch, whichever shift is drawn, so the
    rows' indices, and the train, test and evaluation rows computed against
    them, stay valid across every shift. Shifts stay within one step, so a
    plan that shifts passes ``step_size - 1``.
    """
    return max(0, (n_samples - max_shift - window_size) // step_size + 1)


class WindowShifter:
    """Holds one raw signal plus windowing params; re-derives windows for an
    arbitrary integer shift on demand.

    Parameters
    ----------
    raw : torch.Tensor
        Shape ``(n_samples, n_channels)``, the unwindowed signal. Integer-dtype for
        categorical data (paired with `encoder`), float for continuous.
    window_size, step_size : int
        Already converted to this side's own raw-sample-count units (see
        `neural_mi.data.grid.samples_in`), same meaning as the window of
        the call (``window_size``, ``step_size``) when no `sample_rate` is
        set.
    encoder : callable, optional
        Applied to each raw ``(n_windows, C, window_size)`` tensor that the unfold cuts, before the tensor is
        returned, e.g. `encode_categories` for categorical data. ``None`` for continuous data, which is used as
        it is.
    signal : str, optional
        The signal in the refusal of a signal without a window, as in "the signal `x`".
    """

    def __init__(self, raw: torch.Tensor, window_size: int, step_size: int,
                encoder: Optional[Callable[[torch.Tensor], torch.Tensor]] = None, max_shift: int = 0,
                signal: str = 'the signal'):
        self.raw = raw
        self.window_size = window_size
        self.step_size = step_size
        self.encoder = encoder
        self.max_shift = max_shift
        self.n_windows = safe_n_windows(raw.shape[0], window_size, step_size, max_shift)
        if self.n_windows <= 0:
            moved = (f" at every shift from 0 to {max_shift} samples. Training(use_random_window_offset=True) draws "
                     f"such a shift within one step" if max_shift else "")
            raise InsufficientDataError(
                f"The {raw.shape[0]} samples of {signal} hold no window of {window_size} samples with a step of "
                f"{step_size} samples{moved}. A shorter window_size or step_size gives windows."
            )

    def windows_at(self, shift: int) -> torch.Tensor:
        raw_windows = build_shifted_windows(self.raw, self.window_size, self.step_size,
                                            shift, self.n_windows)
        return self.encoder(raw_windows) if self.encoder is not None else raw_windows

    def random_shift(self, generator: torch.Generator = None) -> int:
        """A shift within one step: every distinct set of window boundaries, and windows that start
        one sample apart never move."""
        return int(torch.randint(0, max(1, self.step_size), (1,), generator=generator).item())

    @property
    def moves(self) -> bool:
        """Whether a shift can move the windows: they start more than one sample apart."""
        return self.step_size > 1


class RowPhaseShifter:
    """Rows built by offset at every step of their series, kept one in every ``phases`` from a phase
    drawn each epoch: the shift of rows that a stride thins.

    The rows of every phase are cut to the count every phase has, so every
    train, test and evaluation index stays valid from shift to shift, and a
    shift only changes which steps the rows start on. ``x`` may be a pair of
    row arrays (the joint term's X of a difference), each cut the same way.
    """

    def __init__(self, x, y, phases: int):
        self.x, self.y, self.phases = x, y, int(phases)
        n_rows = (x[0] if isinstance(x, tuple) else x).shape[0]
        self.n_windows = kept_rows(n_rows, {PHASES_KEY: self.phases})
        if self.n_windows <= 0:
            raise InsufficientDataError(
                f"The {n_rows} rows are too few to keep one row in every {self.phases} (stride={self.phases}) at "
                f"every phase that Training(use_random_window_offset=True) draws. A shorter stride gives rows."
            )

    def _take(self, data, shift: int):
        rows = slice(shift, shift + self.phases * (self.n_windows - 1) + 1, self.phases)
        return tuple(d[rows] for d in data) if isinstance(data, tuple) else data[rows]

    def windows_at(self, shift: int):
        return self._take(self.x, shift), self._take(self.y, shift)

    def random_shift(self, generator: torch.Generator = None) -> int:
        return int(torch.randint(0, self.phases, (1,), generator=generator).item())

    @property
    def moves(self) -> bool:
        """Whether a shift can move the rows: one in more than one step is kept."""
        return self.phases > 1


def stream_spec(raw, window_size, step_size, encoder=None, period=1.0):
    """One stream's entry for :class:`BundleShifter`.

    ``window_size``/``step_size`` are in this stream's own raw-sample units;
    ``period`` is 1/sample_rate, or 1.0 when the stream has no sample rate.
    """
    return dict(raw=raw, window_size=window_size, step_size=step_size,
                encoder=encoder, period=period)


class BundleShifter:
    """Any number of named streams on a regular clock, windowed together in real time.

    Each stream is windowed by sample number in its own samples, with its own
    period, window and step. A shift is drawn in the first (reference)
    stream's samples, within one step, and converted into every other stream's
    samples, so every stream moves by the same real time even when their
    sample rates differ. The streams are first truncated to a common duration,
    and every stream yields the smallest count of windows any of them reaches
    at every shift.

    Returns the windows by name. Packing them into the roles an estimator
    reads is the caller's job (``pack``).
    """

    def __init__(self, streams, shift=False, offsets=None):
        """
        Parameters
        ----------
        streams : mapping of str to dict
            One entry per stream, in order, the first being the reference. Each
            value takes ``raw``, ``window_size``, ``step_size``, and optionally
            ``encoder`` and ``period`` (default 1.0). ``window_size``/
            ``step_size`` are already in that stream's own raw-sample units.
        shift : bool, optional
            Whether the windows will move. Each stream then keeps one step at
            its end for the shift.
        offsets : list of float, optional
            The offsets that a shift draws, in the unit of the window: whole periods of every stream
            (:meth:`neural_mi.data.plan.RowPlan.offsets`). Each is a whole number of samples of every stream.
        """
        streams = OrderedDict(streams)
        if not streams:
            raise ValueError("A plan that moves its windows needs at least one signal.")
        periods = OrderedDict((name, spec.get('period', 1.0)) for name, spec in streams.items())
        durations = {name: spec['raw'].shape[0] * periods[name] for name, spec in streams.items()}
        duration = min(durations.values())
        self.shifters = OrderedDict.fromkeys(streams)
        # The shortest stream comes first, because it sets how many windows every stream can hold. A refusal then
        # names it.
        for name in sorted(streams, key=durations.get):
            spec, period = streams[name], periods[name]
            # The samples of this stream stamped inside the duration of the shortest stream.
            n_keep = min(spec['raw'].shape[0], samples_in(duration, period))
            self.shifters[name] = WindowShifter(
                spec['raw'][:n_keep], spec['window_size'], spec['step_size'],
                spec.get('encoder'), max_shift=spec['step_size'] - 1 if shift else 0,
                signal=f"the signal {signal_name(name)}",
            )
        self.periods = periods
        self.reference = next(iter(self.shifters))
        # The offsets in the samples of the reference stream (0 alone when the windows cannot move).
        reference_period = periods[self.reference]
        self.offsets = [int(round(offset / reference_period)) for offset in (offsets or [0.0])]
        self.n_windows = min(sh.n_windows for sh in self.shifters.values())
        for shifter in self.shifters.values():
            shifter.n_windows = self.n_windows

    def windows_at(self, shift):
        """Reslice every stream at ``shift``, given in the reference's samples."""
        reference_period = self.periods[self.reference]
        out = OrderedDict()
        for name, shifter in self.shifters.items():
            own_shift = shift if name == self.reference else int(round(shift * reference_period
                                                                        / self.periods[name]))
            out[name] = shifter.windows_at(max(0, min(own_shift, shifter.max_shift)))
        return out

    def random_shift(self, generator: torch.Generator = None) -> int:
        """An offset that the plan draws, in the samples of the reference stream."""
        return self.offsets[int(torch.randint(0, len(self.offsets), (1,), generator=generator).item())]

    @property
    def moves(self) -> bool:
        """Whether a shift can move the windows: the plan draws an offset other than 0."""
        return len(self.offsets) > 1


def prep_shift_side(data, proc_type, proc_params, width=None, in_single_precision: bool = True,
                    signal: str = 'the signal'):
    """One raw stream as ``(raw_tensor, encoder_or_None)`` for a :class:`WindowShifter`: a
    categorical stream relabelled to consecutive codes, as ``CategoricalWindowDataset`` relabels it,
    with the encoder of its encoding, and a continuous one as floats of 32 bits, whatever the type of the values
    that the caller passed (:func:`neural_mi.data.arrays.float_tensor`). With ``in_single_precision=False`` the
    floats of a continuous stream have the type that keeps every value of the caller, as the grid of a quantity
    over time needs (:class:`neural_mi.data.plan.RowPlan`). ``width`` is the width of a longer
    stream that a categorical stream is cut from (:func:`neural_mi.data.processors.categorical.category_width`).
    ``signal`` is the signal in a message, as in "the signal `x`"."""
    if proc_type == 'categorical':
        codes = relabel_categorical_data(data, None if width is None else width['labels'], signal)
        raw = torch.as_tensor(codes, dtype=torch.long)
        n_categories = category_width(data, codes, width)['n_categories']
        return raw, partial(encode_categories, n_categories=n_categories,
                            encoding=processor_setting('categorical', proc_params, 'encoding_method'))
    raw = float_tensor(data, in_single_precision)
    if raw.ndim == 1:
        raw = raw.unsqueeze(-1)
    return raw, None


class RoleShifter:
    """A plan's shifter, packed into a term's roles for the trainer."""

    def __init__(self, shifter, roles: Roles):
        self.shifter, self.roles = shifter, roles

    def random_shift(self, generator: Optional[torch.Generator] = None):
        return self.shifter.random_shift(generator)

    @property
    def moves(self) -> bool:
        return self.shifter.moves

    def windows_at(self, shift):
        return pack(self.shifter.windows_at(shift), self.roles)


class GridShifter:
    """Moves the rows of a plan on a grid in time: every stream windowed again at the rows' starts plus
    one offset, and plus its own lag (``lags``). A row whose moved window fails a stream's rule keeps its unmoved
    windows in every stream."""

    def __init__(self, datasets, managers, times, base, step, lags=None, offsets=None):
        self.datasets, self.managers, self.times, self.base, self.step = datasets, managers, times, base, step
        self.lags = dict(lags or {})
        # The offsets that the plan draws are whole periods of every stream read by its samples. None stands for any
        # time inside one step (:meth:`neural_mi.data.plan.RowPlan.offsets`).
        self.offsets = offsets

    def random_shift(self, generator: Optional[torch.Generator] = None) -> float:
        """An offset that the plan draws, or a time inside one step when every time is such an offset."""
        if self.offsets is not None:
            return self.offsets[int(torch.randint(0, len(self.offsets), (1,), generator=generator).item())]
        return float(torch.rand(1, generator=generator).item()) * self.step

    @property
    def moves(self) -> bool:
        """Whether a shift can move the rows: the plan draws an offset other than 0. Every stream then moves by a
        whole number of its periods, so the rows stay paired."""
        return self.offsets is None or len(self.offsets) > 1

    def windows_at(self, shift: float):
        if not shift:
            return OrderedDict((name, window.clone()) for name, window in self.base.items())
        # What windowing the rows reports was reported at offset 0.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            attach(self.datasets, self.managers, self.times + shift, self.lags, refit=False)
        valid = np.ones(len(self.times), dtype=bool)
        moved = OrderedDict()
        for name, ds in self.datasets.items():
            moved[name] = ds.data
            ok = ds.validate_window_coverage()
            if ok is not None:
                valid &= np.asarray(ok, dtype=bool)
        if not valid.all():
            stay = torch.as_tensor(~valid)
            for name in moved:
                moved[name] = moved[name].clone()
                moved[name][stay] = self.base[name][stay]
        return moved


def attach(datasets, managers, times, lags=None, refit: bool = True) -> None:
    """Put each dataset on the windows that start at ``times`` plus its lag and window it. Each dataset has a manager
    of its own (``managers``, by the name of the dataset). The lag of a stream (``lags``, 0 without one) moves its
    windows against the windows of the first stream (:class:`neural_mi.data.plan.Stream`)."""
    times = np.asarray(times, dtype=float)
    for name, ds in datasets.items():
        manager = managers[name]
        manager.window_times = times + (lags or {}).get(name, 0.0)
        manager.n_windows = len(times)
        manager.valid_windows = np.ones(manager.n_windows, dtype=bool)
        if refit:
            ds.set_window_manager(manager)
        ds.move_data_to_windows()
