# neural_mi/data/offsets.py
"""The one path from streams to the rows of every quantity defined by time offsets.

Every such quantity is :math:`I(A; B \\mid C)` for a choice of signals and
offsets in each group, a spec (:func:`build_offset_arrays`).
Its streams reach the builder as ``(T, C)`` series in one of two ways. Series
that are regularly sampled already come as given. Records of signals put every
stream on one grid of rows one step wide that tile time
(:func:`one_step_series`). A row of that grid without a sample of its own is
missing (:class:`MissingRows`), and a row of a quantity that reads a missing row
is dropped. The rows a spec builds carry their geometry
(:func:`spec_geometry`). A call records it for everything
that depends on the rows' time order (:mod:`neural_mi.data.rows`).

The module also checks the two counts of such a quantity, its stride (:func:`validate_stride`) and its windows
(:func:`validate_window`), for the builder and for the functions of the quantities.
"""
import dataclasses
import warnings
from collections import OrderedDict
from collections.abc import Iterator
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from neural_mi.config import SIGNALS
from neural_mi.data.arrays import float_tensor, refuse_not_finite, refuse_values_that_are_no_numbers
from neural_mi.data.create import prepared_rows
from neural_mi.data.grid import PAUSE_TOLERANCE, whole_at_least
from neural_mi.data.plan import FilledRows, RowPlan, Stream, StreamDrop, read_signal
from neural_mi.data.rows import RowGeometry, offset_rows
from neural_mi.exceptions import DataShapeError, InsufficientDataError
from neural_mi.messages import signal_name, user_stacklevel
from neural_mi.places import check_value, listed_as, read_as, wrong_value


@dataclasses.dataclass(frozen=True)
class MissingRows:
    """The rows of a grid without a sample of their own (:func:`grid_rows`).

    ``rows`` marks them for each stream that has one. ``periods`` gives the
    period of each of these streams and ``step`` the step of the grid, so that a
    message can name the step at which every row of a stream has a sample. The
    message about the dropped rows reads the rest (``ContinuousWindowDataset``):
    ``outside`` marks the missing rows outside the recording, ``pauses`` gives
    the most frequent hole and the longest pause in periods, ``remedy`` the
    ``gap_factor`` with which ``'linear'`` fills the most frequent hole and the
    rows that it keeps, ``created`` the number of the rows that an interpolation
    read between samples, ``gaps`` the ``gap_factor`` and ``methods`` the
    ``interpolation_method`` of each stream. ``between`` marks the missing rows
    between the samples of a stream that is slower than the grid, and ``linear``
    the rows of such a stream that ``'linear'`` keeps. ``filled`` marks the rows
    of each stream of ``created`` that lie in a pause longer than 1.5 periods and
    those that are no recorded sample. It also gives the settings of the
    interpolation (:class:`~neural_mi.data.plan.FilledRows`).

    ``parts`` gives the stream of each series that is a part of a stream of
    another name. A pair of the channels of one recording reads its second
    channel as the series ``y``, a part of the stream ``x``
    (:func:`neural_mi.analysis.pairwise._plan_of_a_pair`). The rows of such a
    series are missing where the rows of its stream are, and a message counts
    the rows that the series reads with the rows of its stream.
    """
    rows: Dict[str, np.ndarray]
    periods: Dict[str, float]
    step: float
    outside: Dict[str, np.ndarray] = dataclasses.field(default_factory=dict)
    pauses: Dict[str, Tuple[Optional[float], Optional[float]]] = dataclasses.field(default_factory=dict)
    remedy: Dict[str, Tuple[float, np.ndarray]] = dataclasses.field(default_factory=dict)
    created: Dict[str, int] = dataclasses.field(default_factory=dict)
    filled: Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = dataclasses.field(default_factory=dict)
    gaps: Dict[str, float] = dataclasses.field(default_factory=dict)
    between: Dict[str, np.ndarray] = dataclasses.field(default_factory=dict)
    methods: Dict[str, Any] = dataclasses.field(default_factory=dict)
    linear: Dict[str, np.ndarray] = dataclasses.field(default_factory=dict)
    approximate: frozenset = frozenset()
    parts: Dict[str, str] = dataclasses.field(default_factory=dict)

    def after_preprocessing(self, rows: Dict[str, np.ndarray], over_time: bool) -> 'MissingRows':
        """The same grid with the marks ``rows`` after a preprocessing
        (:func:`neural_mi.data.streams.missing_after`). A time transform marks the rows that its filter computes
        from a missing row, up to its order after each missing row. The rows that the remedy of such a stream
        keeps lose the same reach after each row that the remedy leaves missing. The filter that the remedy
        would fit can have another order, so with a time transform (``over_time``) the count of the remedy is an
        estimate (``approximate``). The rows that ``'linear'`` keeps for a slower stream lose the same reach."""
        remedy, linear = dict(self.remedy), dict(self.linear)
        approximate = frozenset({*remedy, *linear}) if over_time else self.approximate
        for name, after in rows.items():
            before = np.asarray(self.rows.get(name, np.zeros(len(after), dtype=bool)), dtype=bool)
            added = np.asarray(after, dtype=bool) & ~before
            if (name not in remedy and name not in linear) or not added.any():
                continue
            index = np.arange(len(before))
            last = np.maximum.accumulate(np.where(before, index, -1))
            reach = int(np.max((index - last)[added & (last >= 0)], initial=0))
            if name in remedy:
                gap, kept = remedy[name]
                remedy[name] = (gap, _reached(kept, reach))
            if name in linear:
                linear[name] = _reached(linear[name], reach)
        return dataclasses.replace(self, rows=rows, remedy=remedy, linear=linear, approximate=approximate)


def _reached(kept: np.ndarray, reach: int) -> np.ndarray:
    """The rows of ``kept`` that a time filter of order ``reach`` still computes from kept rows: each missing row
    also takes the ``reach`` rows after it."""
    missing = ~np.asarray(kept, dtype=bool)
    reached = missing.copy()
    for shift in range(1, reach + 1):
        reached[shift:] |= missing[:-shift]
    return ~reached


def _named(names) -> str:
    """The signals of the streams ``names`` in a message, after their word: 'the signal `x`' or 'the signals `x` and
    `y`'."""
    names = [signal_name(name) for name in names]
    return f"the signal{'s' if len(names) > 1 else ''} {listed_as(names)}"


def _reads(groups, parts: Optional[Dict[str, str]] = None) -> 'OrderedDict[str, set]':
    """The offsets at which a spec reads each stream. A series that is a part of a stream (``MissingRows.parts``)
    adds its offsets to the offsets of that stream."""
    read = OrderedDict()
    for entries in groups.values():
        for name, offset in entries:
            read.setdefault((parts or {}).get(name, name), set()).add(offset)
    return read


def _reference_positions(spec: Dict[str, Any], total: int, unlagged: Optional[Dict[str, Any]] = None,
                         stride: int = 1) -> Tuple[int, int]:
    """The first step at which the rows of ``spec`` stand in series of ``total`` steps, and the number of the steps from
    it on at which every offset of a row exists. ``unlagged`` is the spec before a lag moved its offsets. A lag keeps
    the rows of lag 0 and leaves out the rows that it pushes off the series. The first step is then the first of
    those rows, ``stride`` steps apart, that is left."""
    def ends(groups):
        offsets = [offset for entries in groups.values() for _, offset in entries or ()]
        return -min(offsets), total - max(offsets)

    start, end = ends(spec)
    if unlagged is not None:
        first, last = ends(unlagged)
        start, end = first + max(0, -((first - start) // stride)) * stride, min(end, last)
    return start, end - start


def _touches(read, marks: Dict[str, np.ndarray], start: int, n_positions: int) -> np.ndarray:
    """Whether the row at each reference position reads a marked row of a signal."""
    touches = np.zeros(n_positions, dtype=bool)
    for name, offsets in read.items():
        if name in marks:
            rows = np.asarray(marks[name], dtype=bool)
            for offset in offsets:
                touches |= rows[start + offset:start + offset + n_positions]
    return touches


def _rows_left(touches: np.ndarray, stride: int, phases: int) -> Tuple[np.ndarray, int, int]:
    """The reference positions that read no marked row, with the count of the rows of the quantity and of
    those kept.

    With ``phases`` above one the positions come in groups of ``phases`` positions that follow each other, one
    for each phase of a row (:class:`~neural_mi.data.shifters.RowPhaseShifter`). A group is kept when its first
    position, the unmoved row, reads no marked row. A later position of a kept group that reads a marked row is
    replaced by the first, so the row stays unmoved at that phase. A moved window on a grid in time keeps its
    unmoved window in the same way (neural_mi/data/plan.py).
    """
    n_positions = len(touches)
    if phases > 1:
        n_groups = n_positions // phases
        grouped = touches[:n_groups * phases].reshape(n_groups, phases)
        kept = np.flatnonzero(~grouped[:, 0])
        positions = kept[:, None] * phases + np.arange(phases)[None, :]
        positions = np.where(grouped[kept], (kept * phases)[:, None], positions)
        return positions.ravel(), n_groups, len(kept)
    positions = np.arange(0, n_positions, stride)
    total = len(positions)
    positions = positions[~touches[positions]]
    return positions, total, len(positions)


def _filled_rows(name: str, missing: 'MissingRows', rows: np.ndarray, offsets, phases: int) -> Tuple[FilledRows, int]:
    """The rows of a quantity over time that an interpolation of the stream ``name`` fills, and the number of their
    values that are no recorded sample. ``rows`` are the positions of the rows in the series. A row reads one value of
    the stream at each of ``offsets``. The number counts a value once that several rows read. Of rows that move it
    counts the values of the unmoved row, the first of every ``phases`` rows."""
    in_pause, created, settings = missing.filled[name]
    n_in_pause, n_created, read = 0, 0, np.zeros(len(created), dtype=bool)
    for offset in offsets:
        n_in_pause, n_created = n_in_pause + in_pause[rows + offset], n_created + created[rows + offset]
        read[rows[::phases] + offset] = True
    above = n_in_pause > settings['warn_bridged_fraction_above'] * len(offsets)
    return FilledRows(name, above, n_created == len(offsets), settings), int(created[read].sum())


def offset_drops(spec: Dict[str, Any], total_rows: int, missing: 'MissingRows', stride: int = 1,
                 phases: int = 1, unlagged: Optional[Dict[str, Any]] = None) -> Tuple[Tuple[int, int, float], list]:
    """The rows of a quantity over time that read a missing row (:class:`MissingRows`): their count as
    ``(built, kept, share)`` and the :class:`~neural_mi.data.plan.StreamDrop` of each stream, with the rows that
    ``'linear'`` keeps when it fills the most frequent hole of that stream and the values of the kept rows that an
    interpolation read. ``total_rows`` is the length of the series. ``unlagged`` is the spec before a lag
    (:func:`_reference_positions`)."""
    groups = {g: list(spec.get(g) or []) for g in ('A', 'B', 'C')}
    read = _reads(groups, missing.parts)
    start, n_positions = _reference_positions(groups, total_rows, unlagged, stride * phases)
    marks = {name: rows for name, rows in missing.rows.items() if name in read}
    positions, built, kept = _rows_left(_touches(read, marks, start, n_positions), stride, phases)
    drops, all_filled = [], dict(marks)
    for name in read:
        drop = StreamDrop(name, gap_factor=missing.gaps.get(name), interpolation_method=missing.methods.get(name),
                          about=name in missing.approximate)
        if missing.created.get(name):
            drop.filled, drop.created = _filled_rows(name, missing, start + positions, read[name], phases)
        if name in marks:
            none = np.zeros(total_rows, dtype=bool)
            outside = np.asarray(missing.outside.get(name, none), dtype=bool)
            between = np.asarray(missing.between.get(name, none), dtype=bool)
            in_hole = np.asarray(marks[name], dtype=bool) & ~outside & ~between
            drop.hole = built - _rows_left(_touches(read, {name: in_hole}, start, n_positions), stride, phases)[2]
            drop.outside = built - _rows_left(_touches(read, {name: outside}, start, n_positions), stride, phases)[2]
            drop.between = built - _rows_left(_touches(read, {name: between}, start, n_positions), stride, phases)[2]
            if drop.between:
                drop.period, drop.step = missing.periods.get(name), missing.step
                if name in missing.linear:
                    # The rows of a call with 'linear', from its own reading of the stream: a row after the last
                    # sample has no sample after it, so 'linear' leaves it missing.
                    fixed = dict(marks, **{name: ~np.asarray(missing.linear[name], dtype=bool)})
                    drop.linear_keeps = _rows_left(_touches(read, fixed, start, n_positions), stride, phases)[2]
            drop.common, drop.longest = missing.pauses.get(name, (None, None))
            if name in missing.remedy and drop.hole:
                gap, filled = missing.remedy[name]
                all_filled[name] = ~np.asarray(filled, dtype=bool)
                drop.gap = gap
                drop.rescued = _rows_left(_touches(read, dict(marks, **{name: all_filled[name]}), start, n_positions),
                                          stride, phases)[2]
        if drop.any:
            drops.append(drop)
    # Two signals can have their holes at the same time. Then neither interpolation alone brings back a row.
    rescued = [drop for drop in drops if drop.rescued is not None]
    if len(rescued) > 1:
        together = _rows_left(_touches(read, all_filled, start, n_positions), stride, phases)[2]
        for drop in rescued:
            drop.together, drop.about = together, any(other.about for other in rescued)
    return (built, kept, kept / built if built else 0.0), drops


def _kept_positions(groups, marks: Dict[str, np.ndarray], missing: 'MissingRows', start: int, n_positions: int,
                    stride: int, phases: int) -> np.ndarray:
    """The reference positions whose row reads no missing row (:func:`_rows_left`). The call stops when none
    is left."""
    read = _reads(groups, missing.parts)
    positions, _, kept = _rows_left(_touches(read, marks, start, n_positions), stride, phases)
    streams = _named([name for name in read if name in marks])
    if kept == 0:
        span = max(o for entries in groups.values() for _, o in entries) \
            - min(o for entries in groups.values() for _, o in entries) + 1
        slower = {name: period for name, period in missing.periods.items()
                  if name in read and name in marks and period > missing.step * (1 + PAUSE_TOLERANCE)}
        if slower:
            name, period = max(slower.items(), key=lambda item: item[1])
            fix = (f"The signal {signal_name(name)} has one sample every {period:g}. The grid steps by {missing.step:g}, the "
                   f"shortest time step of the signals, so only some of its rows have a sample of their own. When "
                   f"the faster signals are spike signals, nmi.Spikes(data, bin_size={period:g}) gives each of them "
                   f"the step of the signal {signal_name(name)}. Every row then has a sample. "
                   f"nmi.Continuous(data, interpolation_method='linear') reads a value for each row between the "
                   f"samples of the signal {signal_name(name)} instead.")
        else:
            fix = (f"A row of the quantity spans {span} {'row' if span == 1 else 'rows'} of the grid. No stretch of "
                   f"{streams} between two holes is that long.")
        raise InsufficientDataError(f"No row of the quantity is left, because every row reads a row of the grid that "
                                    f"has no sample of its own in {streams}. {fix}")
    return positions


def validate_stride(stride: Any, function: str = "the function") -> int:
    """Check a ``stride`` argument and return it as an int.

    ``stride`` is the offset family's analogue of a processor's ``step_size``:
    the distance in steps between the start of one row and the start of the
    next. These quantities have no single window length
    (``cross_predictive_information`` has ``history_window`` and ``future_window``,
    ``mi_rate`` has ``history_window`` and ``half_window_x``), so a stride cannot be a fraction of a window as a
    processor's ``step_fraction`` is. It counts whole steps, with the one check of a count
    (:func:`neural_mi.places.check_value`).
    """
    entry = {'type': int, 'min': 1, 'reason': f"{function}() counts its stride in time steps. Such a function has no one "
                                              f"window that a fraction of a window could refer to, as step_fraction "
                                              f"does for the window of mi()."}
    check_value(f"{function}(stride=...)", entry, stride)
    return read_as(entry, stride)


def validate_window(value: Any, name: str, function: str = "the function", minimum: int = 1) -> int:
    """Check a window parameter (``history_window``, ``future_window``, ``half_window_x``) and return it as
    an int, with the one check of a count (:func:`neural_mi.places.check_value`).

    A window counts time steps, so it is a whole number, at least ``minimum``: 1 for a window that has to hold
    something, 0 for one that may be empty, such as a conditioning history. A float with a whole value, such as
    2.0, counts.
    """
    entry = {'type': int, 'min': minimum, 'reason': f"{function}() counts its windows in time steps."}
    check_value(f"{function}({name}=...)", entry, value)
    return read_as(entry, value)


# An offset of a spec counts time steps of the series, with any sign.
OFFSET = {'type': int, 'reason': "An offset counts time steps."}


def _pair(entry: Any) -> Optional[Tuple[Any, Any]]:
    """``entry`` as the pair of a name and an offset, or None when it is no such pair. A string is no pair. A name is
    a key of the signals, so it has a hash."""
    if isinstance(entry, str):
        return None
    try:
        name, offset = entry
        hash(name)
    except (TypeError, ValueError):
        return None
    return name, offset


def _pairs(group: str, given: Any) -> list:
    """The pairs of ``group`` of a spec as a list. A group gives one pair after the other, as a list or a tuple does.
    An empty group and None have no pair. A group of another form is refused with the form of a spec."""
    if not isinstance(given, np.ndarray) and not given:
        return []
    entries = list(given) if np.iterable(given) else [given]
    pairs = [_pair(entry) for entry in entries]
    if None in pairs:
        raise TypeError(wrong_value(f"Group {group!r} of the spec", entries if isinstance(given, Iterator) else given,
                                    "a list of pairs (name, offset), as in {'A': [('x', 0)], 'B': [('y', 0)]}"))
    return pairs


def check_spec(spec: Dict[str, Any]) -> Dict[str, list]:
    """The groups A, B and C of an offset specification, each a list of ``(name, offset)`` pairs, with every offset
    as a whole number. A spec needs the groups A and B with one pair each at least and takes no other group. A group
    of another form than pairs is refused. An offset counts time steps, so it is a whole number with the one check of
    a count (:func:`neural_mi.places.check_value`). A float with a whole value, such as 2.0, counts."""
    if not isinstance(spec, dict) or 'A' not in spec or 'B' not in spec:
        raise ValueError(wrong_value("The spec", spec, "a dict with the groups 'A' and 'B'"))
    others = [key for key in spec if key not in ('A', 'B', 'C')]
    if others:
        raise ValueError(f"A spec takes the groups 'A', 'B' and 'C'. This spec also has "
                         f"{', '.join(repr(key) for key in others)}. The call would leave "
                         f"{'it' if len(others) == 1 else 'them'} out.")
    groups = {group: _pairs(group, spec.get(group)) for group in ('A', 'B', 'C')}
    if not groups['A'] or not groups['B']:
        raise ValueError("Groups 'A' and 'B' must each list at least one pair (name, offset).")
    for group, pairs in groups.items():
        for name, offset in pairs:
            check_value(f"The offset of {signal_name(name)} in group {group!r}", OFFSET, offset)
    return {group: [(name, read_as(OFFSET, offset)) for name, offset in pairs] for group, pairs in groups.items()}


def signals_by_name(function: str, data: Any) -> dict:
    """The signals of a call of ``function`` by name. A dict and pairs of a name and a signal are read as ``dict()``
    reads them. One signal in place of the dict, any other value that is no dict and a dict without a signal are
    refused with the form that the function takes."""
    form = f"{function}() takes `data` as a dict of the signals of the call by name, as in {{'x': x, 'y': y}}."
    try:
        # dict() reads the rows of an array of two columns as pairs, so an array or a tensor is refused before it.
        signals = None if isinstance(data, (np.ndarray, torch.Tensor)) else dict(data)
    except (TypeError, ValueError):
        signals = None
    if signals is None:
        raise TypeError(f"{form} It is of the type {type(data).__name__}.")
    if not signals:
        raise ValueError(f"{form} It holds no signal.")
    return signals


def signals_of_spec(function: str, data: Dict[str, Any], groups: Dict[str, list]) -> 'OrderedDict[str, Any]':
    """The signals of ``data`` that the ``groups`` of a spec read, in the order of ``data``. A group that names no
    signal of ``data`` is refused. A signal that no group reads is left out with a warning. The rows contain only the
    samples that every signal has, so such a signal would change them. ``function`` names the function of the call."""
    read = {name for pairs in groups.values() for name, _ in pairs}
    unknown = read - set(data)
    if unknown:
        raise ValueError(f"spec references {_names(unknown)}. data provides only {_names(data)}.")
    others = [name for name in data if name not in read]
    if others:
        warnings.warn(f"No group of the spec reads {_names(others)}. {function}() leaves "
                      f"{'the signal' if len(others) == 1 else 'these signals'} out.", UserWarning,
                      stacklevel=user_stacklevel())
    return OrderedDict((name, signal) for name, signal in data.items() if name in read)


def _read_series(name: str, series: Any, missing: Optional[MissingRows]):
    """A signal of :func:`build_offset_arrays` as an array or a tensor (:func:`neural_mi.data.plan.read_signal`). The
    signals that :func:`neural_mi.data.create.create_dataset` refuses are refused: one that forms no array, one without
    data and one with values that are no real numbers, NaN or infinite. The series of a grid are NaN in the rows that
    ``missing`` marks, so with ``missing`` such a value is no fault of the signal. A record of a signal is refused,
    because its rows need a grid first."""
    if isinstance(series, tuple(SIGNALS.values())):
        raise TypeError(wrong_value(f"The signal {signal_name(name)}", series,
                                    "an array of shape (n_samples, n_channels)")
                        + " nmi.custom_quantity() puts the records of signals on one grid of rows and takes the same "
                          "spec.")
    series = read_signal(name, series)
    if missing is None:
        refuse_not_finite(signal_name(name), series)
    else:
        refuse_values_that_are_no_numbers(signal_name(name), series)
    return series


def build_offset_arrays(data: Dict[str, Any], spec: Dict[str, Any],
                        stride: int = 1, missing: Optional[MissingRows] = None,
                        phases: int = 1) -> Tuple[Any, Any, Any]:
    """Turn an offset specification into aligned, trainable arrays.

    Every quantity in the temporal taxonomy is ``I(A; B | C)`` under a
    different choice of which signals and time offsets go into each group.
    This turns such a choice into the three arrays that a call trains on.
    Every quantity over time builds its rows in the same way. :func:`neural_mi.custom_quantity`
    runs any other spec the same way, with the geometry of the rows. Arrays
    passed to a function by hand do not carry that geometry.

    An offset counts time steps from a common reference: negative is past,
    zero is present, positive is future. All three groups are cut to the same
    valid range, the widest window over which every requested offset
    exists.

    ``stride`` thins that range, keeping every ``stride``-th reference position
    instead of all of them. It applies to the shared reference, never to the
    offsets themselves, so every group stays aligned on the same time points.

    ``missing`` marks the rows of each signal that have no sample of their own
    (:class:`MissingRows`). A reference position whose row reads such a row at
    any of its offsets is dropped. With ``phases`` above one the positions come
    in groups of ``phases`` that follow each other, one for each phase of a row
    (:class:`~neural_mi.data.shifters.RowPhaseShifter`). A group is kept when
    its unmoved row reads no missing row. A phase whose moved row reads one
    holds the unmoved row in its place.

    Parameters
    ----------
    data : dict of str to array-like
        One entry per signal, each of shape ``(n_samples, n_channels)``,
        the samples-first convention used throughout the library. All
        signals must share the same number of samples. A signal that no
        group of ``spec`` reads is left out with a warning. A signal with a
        value that is NaN, infinite or complex and a signal without data are
        refused with the message of a call. With ``missing`` a series may
        hold NaN.
    spec : dict
        Keys ``'A'`` and ``'B'`` are required, ``'C'`` is optional. Each maps
        to a sequence of ``(name, offset)`` pairs.

    Returns
    -------
    tuple of (Tensor, Tensor, Tensor or None)
        Arrays of float32 for A, B and C, each of shape
        ``(n_valid, n_channels, n_offsets)``. C is ``None`` when the group is
        empty or absent.

    Raises
    ------
    ValueError
        If a group mixes signals whose offset counts differ, since the
        result would have no single window length. Give each signal in that
        group the same number of offsets. Groups may differ from one another:
        the joint term reads A and C as a pair, each part with its own window
        length.

    Examples
    --------
    Active information storage, ``I(X_past; X_0)``:

    >>> from neural_mi.data.offsets import build_offset_arrays
    >>> spec = {'A': [('x', s) for s in range(-10, 0)], 'B': [('x', 0)]}
    >>> a, b, c = build_offset_arrays({'x': signal}, spec)   # doctest: +SKIP

    Transfer entropy from x to y, ``I(X_past; Y_0 | Y_past)``:

    >>> spec = {'A': [('x', s) for s in range(-10, 0)],
    ...         'B': [('y', 0)],
    ...         'C': [('y', s) for s in range(-10, 0)]}

    With ``C`` empty the pair is one MI estimate. With ``C`` populated the
    quantity is a difference of two estimates. Its joint term reads the pair
    (A, C). The groups generally have different window lengths, and each part
    keeps its own.
    """
    groups = check_spec(spec)
    signals = signals_of_spec('build_offset_arrays', signals_by_name('build_offset_arrays', data), groups)
    data = {name: _read_series(name, series, missing) for name, series in signals.items()}
    return _rows_by_offset(data, groups, stride, missing, phases)


def _names(names) -> str:
    """The signals of ``names`` as a message lists them, in the order of their names."""
    return listed_as([signal_name(name) for name in sorted(names, key=str)])


def _rows_by_offset(data: Dict[str, Any], groups: Dict[str, list], stride: int, missing: Optional[MissingRows],
                    phases: int, set_by: Optional[str] = None,
                    remedy: Optional[str] = None, unlagged: Optional[Dict[str, Any]] = None) -> Tuple[Any, Any, Any]:
    """The arrays of :func:`build_offset_arrays` for the checked ``groups`` of a spec (:func:`check_spec`). A call
    checked its signals before it made these series, so their values are read as they are. ``unlagged`` is the spec
    before a lag (:func:`_reference_positions`)."""
    tensors = {}
    for name, arr in data.items():
        t = float_tensor(arr)
        if t.ndim != 2:
            raise DataShapeError(
                f"The signal {signal_name(name)} has the shape {tuple(t.shape)}. Expected "
                f"(n_samples, n_channels)."
            )
        tensors[name] = t
    lengths = {t.shape[0] for t in tensors.values()}
    if len(lengths) > 1:
        raise DataShapeError(
            f"Every signal must have the same number of samples. "
            f"{listed_as([f'{signal_name(name)} has {len(t)}' for name, t in tensors.items()])}. "
            f"Cut them to a common length before building offsets."
        )

    stride = validate_stride(stride, 'build_offset_arrays')
    total = lengths.pop()
    start, n_positions = _reference_positions(groups, total, unlagged, stride * phases)
    if n_positions <= 0:
        offsets = [offset for entries in groups.values() for _, offset in entries]
        raise InsufficientDataError(
            f"The offsets{f' that {set_by} set' if set_by else ''} span {min(offsets)} to {max(offsets)} steps and "
            f"leave no row in a series of {total} steps. {remedy or 'Shorter windows or a longer recording give rows.'}"
        )
    # Reference positions are start, start+stride, ... within n_positions, so
    # the count is the number of strided steps that still fit.
    n_valid = (n_positions - 1) // stride + 1
    # The streams whose marks the spec reads. A series that is a part of a stream reads the marks of that stream.
    marked = () if missing is None else _reads(groups, missing.parts)
    marks = {} if missing is None else {name: rows for name, rows in missing.rows.items() if name in marked}
    positions = None
    if marks:
        positions = torch.as_tensor(_kept_positions(groups, marks, missing, start, n_positions, stride, phases))
        n_valid = len(positions)

    out = {}
    for group_name, entries in groups.items():
        if not entries:
            out[group_name] = None
            continue
        by_signal = OrderedDict()
        for (v, o) in entries:
            by_signal.setdefault(v, []).append(o)
        blocks = []
        for v, offs in by_signal.items():
            # Stride the shared reference, not each offset: every column is
            # the same n_valid reference positions, read at its own offset.
            cols = ([tensors[v][start + o::stride][:n_valid] for o in offs] if positions is None
                    else [tensors[v][start + o + positions] for o in offs])
            blocks.append(torch.stack(cols, dim=-1))
        widths = {b.shape[-1] for b in blocks}
        if len(widths) > 1:
            counts = listed_as([f"{signal_name(v)} has {len(o)}" for v, o in by_signal.items()])
            raise ValueError(
                f"Group {group_name!r} gives different offset counts per signal "
                f"({counts}) and has no single window length. Give each signal in the "
                f"group the same number of offsets. Groups may differ from one another: "
                f"the joint term reads A and C as a pair, each part with its own window length."
            )
        out[group_name] = torch.cat(blocks, dim=1)

    return out['A'], out['B'], out['C']


def spec_geometry(spec: Dict[str, Any], stride: int = 1, reach: int = 0) -> RowGeometry:
    """The geometry of the rows a spec builds: each row covers the steps from the earliest offset of any
    group to the latest, and consecutive rows start ``stride`` steps apart. ``reach`` adds the steps that
    an interpolation reads beyond them (:func:`one_step_series`)."""
    offsets = [o for group in ('A', 'B', 'C') for (_, o) in (spec.get(group) or [])]
    return offset_rows(max(offsets) - min(offsets) + 1 + int(reach), stride)


def plan_by_offsets(series: Dict[str, Any], spec: Dict[str, Any], stride: int = 1, shift: bool = False,
                    kinds: Optional[Dict[str, str]] = None, missing: Optional[MissingRows] = None,
                    reach: int = 0, set_by: Optional[str] = None, remedy: Optional[str] = None,
                    unlagged: Optional[Dict[str, Any]] = None) -> RowPlan:
    """The row plan of a quantity at chosen times: the rows of the groups A, B and C of ``spec``
    (:func:`build_offset_arrays`) as the streams ``x``, ``y`` and ``w`` of one plan.

    The plan carries the geometry of the rows. Rows that a stride thins and that shift are built at
    every step, and a term keeps one in every ``stride`` (the plan's ``phases``). ``kinds`` gives the
    kind of the rows of each series. A group of one series has that kind. The kind of a group of several series has a
    pair ``(kind, number of channels)`` for each of them, in the order of their channels in the rows, so that an
    encoder scales each signal by itself. ``missing`` marks the rows of the series without a sample of their own, and
    a row that reads one of them is dropped (:func:`build_offset_arrays`). ``reach`` adds the steps that an
    interpolation reads beyond a row to its geometry. ``set_by`` names the settings that set the offsets, as in
    "history_window=5", for a message about offsets that reach beyond the series. ``remedy`` is the sentence of
    that message that says what gives rows. ``unlagged`` is the spec before a lag moved its offsets. The rows are
    then the rows of lag 0 that the lag leaves in the series.
    """
    phases = stride if stride > 1 and shift else 1
    a, b, c = _rows_by_offset(series, check_spec(spec), 1 if phases > 1 else stride, missing, phases, set_by, remedy,
                              unlagged)
    drop = None
    if missing is not None:
        total = len(next(iter(series.values())))
        drop = offset_drops(spec, total, missing, stride=1 if phases > 1 else stride, phases=phases, unlagged=unlagged)
    streams = OrderedDict(x=Stream(a), y=Stream(b))
    if c is not None:
        streams['w'] = Stream(c)
    signals = {stream: tuple(dict.fromkeys(name for name, _ in spec[group]))
               for stream, group in (('x', 'A'), ('y', 'B'), ('w', 'C')) if stream in streams}
    group_kinds = None
    if kinds is not None:
        of_each = {stream: tuple((kinds.get(name, 'continuous'), series[name].shape[1]) for name in names)
                   for stream, names in signals.items()}
        group_kinds = {stream: group if len(group) > 1 else group[0][0] for stream, group in of_each.items()}
    plan = RowPlan(streams, row_geometry=spec_geometry(spec, stride, reach), phases=phases, kinds=group_kinds,
                   signals=signals)
    if drop is not None:
        plan.record_drops(*drop)
    return plan


def grid_rows(specs):
    """Put every stream on one grid and hand back its rows, with the rows that have no sample of their own.

    Offsets index rows and read a fixed interval into each step, which holds
    only while the rows are uniformly spaced and mean the same instant in every
    stream. A raw ``(T, C)`` array satisfies that by being a grid already. Any
    other modality does not: spike times are a point process until they are
    binned, and two streams on different clocks share no row. The streams are
    built onto one shared grid by their processors and handed back as
    ``(N, C, w)`` rows.

    The grid keeps every row. Dropping windows compacts the row axis and so
    destroys the uniform spacing offsets depend on: a 40 s gap in a 1 s grid
    turns the steps into ``{1.0, 41.0}``, and an offset of five rows then means
    five seconds in one place and forty-five in another. A row of a continuous
    stream holds the sample nearest to its time. A row without a sample of its
    own is missing instead: its values are NaN, and the marks travel to the
    builder of the rows by offset, which drops every row that reads one.

    Parameters
    ----------
    specs : mapping
        ``{name: Stream}``, the records of the call (:class:`neural_mi.data.plan.Stream`)
        in the order the streams should be built. Their settings are resolved
        already. Streams whose data is None are skipped.

    Returns
    -------
    tuple
        ``(rows, geometry, missing, reach)``: the rows by stream name, the
        geometry of the grid's windows (:mod:`neural_mi.data.rows`) in the grid's
        own unit, the rows without a sample of their own (:class:`MissingRows`)
        or ``None`` when every row has its sample, and how far an interpolation
        reads beyond a window, in the grid's unit (``RowPlan.reach``).
    """
    specs = OrderedDict((n, s) for n, s in specs.items() if s.data is not None)
    # The series keep the precision of the caller. Preprocessing and the check of the signals read them before the
    # rows by offset are built as floats of 32 bits (build_offset_arrays).
    built = prepared_rows(specs, keep_every_window=True, in_single_precision=False, over_time=True)
    rows = OrderedDict((name, built.signal(name).data) for name in built.signal_names)
    plan_rows = built.plan.rows()
    marks, created = plan_rows.get('missing') or {}, plan_rows.get('created') or {}
    missing = None
    if marks or created:
        missing = MissingRows(OrderedDict(marks), OrderedDict(plan_rows['periods']), float(built.plan.step),
                              outside=OrderedDict(plan_rows['outside']), pauses=OrderedDict(plan_rows['pauses']),
                              remedy=OrderedDict(plan_rows['remedy']), created=OrderedDict(created),
                              filled=OrderedDict(plan_rows['fills']),
                              gaps=OrderedDict(plan_rows['gaps']), methods=OrderedDict(plan_rows['methods']),
                              between=OrderedDict(plan_rows['between']), linear=OrderedDict(plan_rows['linear']))
    plan = built.plan
    geometry = RowGeometry(float(plan.step), float(plan.window)) if plan.window is not None else plan.geometry()
    return rows, geometry, missing, plan.reach()


def one_step_series(specs) -> Tuple['OrderedDict[str, Any]', Optional[MissingRows], int]:
    """Every stream on one grid of rows one step wide that tile time, as ``(T, C)`` series, with the rows
    that have no sample of their own (:class:`MissingRows`) and the rows that an interpolation reads beyond a
    row (its reach, :func:`spec_geometry`): the one way the records of signals reach a quantity defined by time
    offsets.

    An offset counts rows, so a row has to be one time step. The engine reads every record at its time step: one
    bin of spikes and one sample of a continuous signal. A categorical signal spends the last axis of its rows on
    its categories, so a call refuses it before its rows are built.
    """
    rows, grid, missing, reach = grid_rows(specs)
    reach_rows = whole_at_least(reach / grid.step) if grid is not None and reach else 0
    return OrderedDict((n, r.squeeze(-1)) for n, r in rows.items()), missing, reach_rows
