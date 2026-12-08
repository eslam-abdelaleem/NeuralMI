# neural_mi/data/offsets.py
"""The one path from streams to the rows of every quantity defined by time offsets.

Every such quantity is :math:`I(A; B \\mid C)` for a choice of processes and
offsets in each group, a spec (:func:`build_offset_arrays`).
Its streams reach the builder as ``(T, C)`` series in one of two ways: as
given, when they are regularly sampled already, or through ``processing=``,
which puts every stream on one grid of rows one step wide that tile time
(:func:`one_step_series`). A row of that grid without a sample of its own is
missing (:class:`MissingRows`), and a row of a quantity that reads a missing row
is dropped. The rows a spec builds carry their geometry
(:func:`spec_geometry`), which :func:`neural_mi.run` records for everything
that depends on the rows' time order (:mod:`neural_mi.data.rows`).
"""
import dataclasses
import warnings
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from neural_mi.data.create import create_dataset
from neural_mi.data.plan import RowPlan, Stream
from neural_mi.data.rows import RowGeometry, offset_rows
from neural_mi.messages import logger, user_stacklevel


@dataclasses.dataclass(frozen=True)
class MissingRows:
    """The rows of a grid without a sample of their own (:func:`grid_rows`).

    ``rows`` marks them for each stream that has one. ``periods`` gives the
    period of each of these streams and ``step`` the step of the grid, so that a
    message can name the step at which every row of a stream has a sample.
    """
    rows: Dict[str, np.ndarray]
    periods: Dict[str, float]
    step: float

    def with_rows(self, rows: Dict[str, np.ndarray]) -> 'MissingRows':
        """The same grid with other marks, such as the marks after a preprocessing."""
        return dataclasses.replace(self, rows=rows)


def _named(names) -> str:
    names = [f"'{name}'" for name in names]
    return f"stream {names[0]}" if len(names) == 1 else f"streams {', '.join(names[:-1])} and {names[-1]}"


def _kept_positions(groups, marks: Dict[str, np.ndarray], missing: 'MissingRows', start: int, n_positions: int,
                    stride: int, phases: int) -> np.ndarray:
    """The reference positions whose row reads no missing row. With ``phases`` above one the rows are kept or
    dropped in groups of ``phases`` positions that follow each other, so that every phase of a kept row
    exists. The call logs how many rows it drops and stops when none is left."""
    read = OrderedDict()
    for entries in groups.values():
        for name, offset in entries:
            read.setdefault(name, set()).add(offset)
    touches = np.zeros(n_positions, dtype=bool)
    for name, offsets in read.items():
        if name in marks:
            rows = np.asarray(marks[name], dtype=bool)
            for offset in offsets:
                touches |= rows[start + offset:start + offset + n_positions]
    if phases > 1:
        n_groups = n_positions // phases
        whole = ~touches[:n_groups * phases].reshape(n_groups, phases).any(axis=1)
        positions = (np.flatnonzero(whole)[:, None] * phases + np.arange(phases)[None, :]).ravel()
        total, kept = n_groups, int(whole.sum())
    else:
        positions = np.arange(0, n_positions, stride)
        positions = positions[~touches[positions]]
        total, kept = len(range(0, n_positions, stride)), len(positions)
    streams = _named([name for name in read if name in marks])
    if kept == 0:
        span = max(o for entries in groups.values() for _, o in entries) \
            - min(o for entries in groups.values() for _, o in entries) + 1
        slower = {name: period for name, period in missing.periods.items()
                  if name in read and name in marks and period > missing.step * (1 + 1e-6)}
        if slower:
            name, period = max(slower.items(), key=lambda item: item[1])
            fix = (f"Stream '{name}' has one sample every {period:g}. The grid steps by {missing.step:g}, so only "
                   f"some of its rows have a sample of their own. A step of {period:g} gives every row of stream "
                   f"'{name}' a sample. It needs a window_size of {period:g} for every stream and a bin_size of "
                   f"{period:g} for a spike stream. interpolation_method='linear' in the settings of stream "
                   f"'{name}' reads a value for each row between its samples instead.")
        else:
            fix = (f"A row of the quantity spans {span} rows of the grid. No stretch of {streams} between two "
                   f"holes is that long.")
        raise ValueError(f"No row of the quantity is left, because every row reads a row of the grid that has "
                         f"no sample of its own in {streams}. {fix}")
    if kept < total:
        logger.info(f"{total - kept} of {total} rows of the quantity read a row of the grid that has no sample of "
                    f"its own in {streams}, so they are dropped.")
    return positions


def validate_stride(stride: Any, quantity: str = "this quantity") -> int:
    """Check a ``stride`` argument and return it as an int.

    ``stride`` is the offset family's analogue of a processor's ``step_size``:
    the distance in samples between the start of one row and the start of the
    next. These quantities have no single window length
    (``cross_predictive_information`` has its own ``k``, ``mi_rate`` has ``h``
    and ``half_width``), so a stride cannot be a fraction of a window as a
    processor's ``step_fraction`` is. It counts whole samples.
    """
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)):
        raise ValueError(
            f"stride must be a whole number of samples, got {stride!r}. A stride has "
            f"no fractional reading, because {quantity} has no single window length "
            f"that a fraction could refer to. For a step that is a fraction of a window "
            f"over a raw series, use block_mi with a step_fraction in the x_params of "
            f"its processing."
        )
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}.")
    return int(stride)


def validate_window(value: Any, name: str, quantity: str = "this quantity", minimum: int = 1) -> int:
    """Check a window parameter (``k``, ``h``, ``half_width``, ``history_window``...) and return it as
    an int, as :func:`validate_stride` checks ``stride``.

    A window counts steps of the series, so it is a whole number, at least
    ``minimum``: 1 for a window that has to hold something, 0 for one that
    may be empty, such as a conditioning history.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"{name} must be a whole number of steps, got {value!r}. {quantity} counts its "
            f"windows in steps of the series."
        )
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum} for {quantity}, got {value}.")
    return int(value)


def build_offset_arrays(data: Dict[str, Any], spec: Dict[str, Any],
                        dtype: torch.dtype = torch.float32,
                        stride: int = 1, missing: Optional[MissingRows] = None,
                        phases: int = 1) -> Tuple[Any, Any, Any, int]:
    """Turn an offset specification into aligned, trainable arrays.

    Every quantity in the temporal taxonomy is ``I(A; B | C)`` under a
    different choice of which processes and time offsets go into each group.
    This turns such a choice into the three arrays :func:`neural_mi.run`
    consumes. Every named quantity defined by time offsets builds its rows
    here, and :func:`neural_mi.offset_quantity` runs any other spec the same
    way, with the rows' geometry, which arrays passed to :func:`neural_mi.run`
    by hand do not carry.

    Offsets are in time bins relative to a common reference: negative is past,
    zero is present, positive is future. All three groups are cut to the same
    valid range, the widest window over which every requested offset
    exists.

    ``stride`` thins that range, keeping every ``stride``-th reference position
    instead of all of them. It applies to the shared reference, never to the
    offsets themselves, so every group stays aligned on the same time points.

    ``missing`` marks the rows of each process that have no sample of their own
    (:class:`MissingRows`). A reference position whose row reads such a row at
    any of its offsets is dropped. With ``phases`` above one the positions are
    kept or dropped in groups of ``phases`` that follow each other, so that each
    phase of a kept row exists (:class:`~neural_mi.data.shifters.RowPhaseShifter`).

    Parameters
    ----------
    data : dict of str to array-like
        One entry per process, each of shape ``(n_timepoints, n_channels)``,
        the timepoints-first convention used throughout the library. All
        processes must share the same number of timepoints.
    spec : dict
        Keys ``'A'`` and ``'B'`` are required, ``'C'`` is optional. Each maps
        to a sequence of ``(process_name, offset)`` pairs.
    dtype : torch.dtype, optional
        Element type of the returned tensors. Defaults to ``torch.float32``.

    Returns
    -------
    tuple of (Tensor, Tensor, Tensor or None, int)
        Arrays for A, B and C, each of shape
        ``(n_valid, n_channels, n_offsets)``, plus ``n_valid``. C is ``None``
        when the group is empty or absent.

    Raises
    ------
    ValueError
        If a group mixes processes whose offset counts differ, since the
        result would have no single window length. Give each process in that
        group the same number of offsets. Groups may differ from one another:
        the joint term reads A and C as a pair, each part with its own window
        length.

    Examples
    --------
    Active information storage, ``I(X_past; X_0)``:

    >>> from neural_mi.data.offsets import build_offset_arrays
    >>> spec = {'A': [('x', s) for s in range(-10, 0)], 'B': [('x', 0)]}
    >>> a, b, c, n = build_offset_arrays({'x': signal}, spec)   # doctest: +SKIP

    Transfer entropy from x to y, ``I(X_past; Y_0 | Y_past)``:

    >>> spec = {'A': [('x', s) for s in range(-10, 0)],
    ...         'B': [('y', 0)],
    ...         'C': [('y', s) for s in range(-10, 0)]}

    With ``C`` empty the pair goes to ``run(mode='estimate')``. With ``C``
    populated it goes to ``run(mode='conditional', conditional=Conditional(
    w_data=c))``, whose joint term reads the pair (A, C): the groups generally
    have different window lengths, and each part keeps its own.
    """
    if 'A' not in spec or 'B' not in spec:
        raise ValueError(f"spec needs both 'A' and 'B' keys, got {sorted(spec)}.")

    groups = {g: list(spec.get(g) or []) for g in ('A', 'B', 'C')}
    if not groups['A'] or not groups['B']:
        raise ValueError("Groups 'A' and 'B' must each list at least one (process, offset) pair.")

    tensors = {}
    lengths = set()
    for name, arr in data.items():
        t = arr if torch.is_tensor(arr) else torch.as_tensor(np.asarray(arr))
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        if t.ndim != 2:
            raise ValueError(
                f"Process {name!r} has shape {tuple(t.shape)}. Expected "
                f"(n_timepoints, n_channels)."
            )
        tensors[name] = t.to(dtype)
        lengths.add(t.shape[0])
    if len(lengths) > 1:
        raise ValueError(
            f"All processes must share a timepoint count and have {sorted(lengths)}. "
            f"Truncate them to a common length before building offsets."
        )

    requested = {v for g in groups.values() for (v, _) in g}
    unknown = requested - set(tensors)
    if unknown:
        raise ValueError(
            f"spec references {sorted(unknown)}. data provides only "
            f"{sorted(tensors)}."
        )

    stride = validate_stride(stride, 'build_offset_arrays')
    offsets = [o for g in groups.values() for (_, o) in g]
    lo, hi = min(offsets), max(offsets)
    total = lengths.pop()
    start = -lo
    n_positions = total - hi - start
    if n_positions <= 0:
        raise ValueError(
            f"Offsets span {lo} to {hi} and leave no valid samples in a series "
            f"of {total} timepoints. Shorten the offset range or use a longer recording."
        )
    # Reference positions are start, start+stride, ... within n_positions, so
    # the count is the number of strided steps that still fit.
    n_valid = (n_positions - 1) // stride + 1
    marks = {} if missing is None else {name: rows for name, rows in missing.rows.items() if name in requested}
    positions = None
    if marks:
        positions = torch.as_tensor(_kept_positions(groups, marks, missing, start, n_positions, stride, phases))
        n_valid = len(positions)

    out = {}
    for group_name, entries in groups.items():
        if not entries:
            out[group_name] = None
            continue
        by_process = OrderedDict()
        for (v, o) in entries:
            by_process.setdefault(v, []).append(o)
        blocks = []
        for v, offs in by_process.items():
            # Stride the shared reference, not each offset: every column is
            # the same n_valid reference positions, read at its own offset.
            cols = ([tensors[v][start + o::stride][:n_valid] for o in offs] if positions is None
                    else [tensors[v][start + o + positions] for o in offs])
            blocks.append(torch.stack(cols, dim=-1))
        widths = {b.shape[-1] for b in blocks}
        if len(widths) > 1:
            counts = {v: len(o) for v, o in by_process.items()}
            raise ValueError(
                f"Group {group_name!r} gives different offset counts per process "
                f"({counts}) and has no single window length. Give each process in the "
                f"group the same number of offsets. Groups may differ from one another: "
                f"the joint term reads A and C as a pair, each part with its own window length."
            )
        out[group_name] = torch.cat(blocks, dim=1)

    return out['A'], out['B'], out['C'], n_valid


def spec_geometry(spec: Dict[str, Any], stride: int = 1, reach: int = 0) -> RowGeometry:
    """The geometry of the rows a spec builds: each row covers the steps from the earliest offset of any
    group to the latest, and consecutive rows start ``stride`` steps apart. ``reach`` adds the steps that
    an interpolation reads beyond them (:func:`one_step_series`)."""
    offsets = [o for group in ('A', 'B', 'C') for (_, o) in (spec.get(group) or [])]
    return offset_rows(max(offsets) - min(offsets) + 1 + int(reach), stride)


def plan_by_offsets(series: Dict[str, Any], spec: Dict[str, Any], stride: int = 1, shift: bool = False,
                    kinds: Optional[Dict[str, str]] = None, missing: Optional[MissingRows] = None,
                    reach: int = 0) -> RowPlan:
    """The row plan of a quantity at chosen times: the rows of the groups A, B and C of ``spec``
    (:func:`build_rows`) as the streams ``x``, ``y`` and ``w`` of one plan.

    The plan carries the geometry of the rows. Rows that a stride thins and that shift are built at
    every step, and a term keeps one in every ``stride`` (the plan's ``phases``). ``kinds`` gives the
    kind of the rows of each series. A group of series of one kind has that kind, and a group that
    mixes kinds is ``'mixed'``. ``missing`` marks the rows of the series without a sample of their own, and
    a row that reads one of them is dropped (:func:`build_offset_arrays`). ``reach`` adds the steps that an
    interpolation reads beyond a row to its geometry.
    """
    phases = stride if stride > 1 and shift else 1
    a, b, c, _ = build_rows(series, spec, stride=1 if phases > 1 else stride, missing=missing, phases=phases)
    streams = OrderedDict(x=Stream(a), y=Stream(b))
    if c is not None:
        streams['w'] = Stream(c)
    group_kinds = None
    if kinds is not None:
        def kind_of(group):
            found = {kinds.get(name, 'continuous') for name, _ in (spec.get(group) or [])}
            return found.pop() if len(found) == 1 else 'mixed'
        group_kinds = {name: kind_of(group) for name, group in (('x', 'A'), ('y', 'B'), ('w', 'C'))
                       if name in streams}
    return RowPlan(streams, row_geometry=spec_geometry(spec, stride, reach), phases=phases, kinds=group_kinds)


def build_rows(series: Dict[str, Any], spec: Dict[str, Any], stride: int = 1,
               missing: Optional[MissingRows] = None,
               phases: int = 1) -> Tuple[Any, Any, Optional[Any], RowGeometry]:
    """The rows a spec defines on ``series``, and their geometry: the one builder of rows by offset.

    Returns ``(a, b, c, geometry)``, with ``c`` None when the spec has no C
    group (:func:`build_offset_arrays`, :func:`spec_geometry`).
    """
    a, b, c, _ = build_offset_arrays(series, spec, stride=stride, missing=missing, phases=phases)
    return a, b, c, spec_geometry(spec, stride)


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
        ``{name: dict(data=..., time=..., processor_type=..., processor_params=...)}``,
        in the order the streams should be built. Streams whose data is None
        are skipped.

    Returns
    -------
    tuple
        ``(rows, geometry, missing, reach)``: the rows by stream name, the
        geometry of the grid's windows (:mod:`neural_mi.data.rows`) in the grid's
        own unit, the rows without a sample of their own (:class:`MissingRows`)
        or ``None`` when every row has its sample, and how far an interpolation
        reads beyond a window, in the grid's unit (``RowPlan.reach``).
    """
    specs = OrderedDict((n, s) for n, s in specs.items() if s.get('data') is not None)
    for name, spec in specs.items():
        if (spec.get('processor_type') == 'spike'
                and (spec.get('processor_params') or {}).get('drop_empty_windows') is True):
            warnings.warn(
                f"drop_empty_windows=True has no effect on stream {name!r} here. The rows a "
                f"quantity defined by time offsets builds keep every window, since dropping one "
                f"would put two distant windows next to each other and change what an offset means.",
                UserWarning, stacklevel=user_stacklevel(),
            )
    built = create_dataset(specs, validate_windows=False)
    rows = OrderedDict((name, built.stream(name).data) for name in built.stream_names)
    plan_rows = built.plan.rows()
    marks = plan_rows.get('missing') or {}
    missing = MissingRows(OrderedDict(marks), OrderedDict(plan_rows['periods']), float(built.plan.step)) \
        if marks else None
    plan = built.plan
    geometry = RowGeometry(float(plan.step), float(plan.window)) if plan.window is not None else plan.geometry()
    return rows, geometry, missing, plan.reach()


def one_step_series(specs, caller: str) -> Tuple['OrderedDict[str, Any]', Optional[MissingRows], int]:
    """Every stream on one grid of rows one step wide that tile time, as ``(T, C)`` series, with the rows
    that have no sample of their own (:class:`MissingRows`) and the rows that an interpolation reads beyond a
    row (its reach, :func:`spec_geometry`): the one way ``processing=`` reaches a quantity defined by time
    offsets.

    An offset counts rows, so a row has to be one time step, and the rows have
    to tile time. With rows wider than one step an offset of one row would skip
    the steps inside a row, and with rows that overlap it would reach back into
    the row before, so a present would share samples with its own past. A
    resolution-1 grid gives one bin per row for spikes and one sample per row
    for continuous data. A categorical stream spends its trailing axis on
    categories, which cannot be flattened without changing what a lag means, so
    it is refused.
    """
    rows, grid, missing, reach = grid_rows(specs)
    wide = {n: r.shape[-1] for n, r in rows.items() if r.shape[-1] != 1}
    if wide:
        raise ValueError(
            f"{caller} needs a grid whose rows are one time step wide. "
            f"{sorted(wide)} came back wider than that ({wide}). Set each stream's "
            f"window_size to one step (bin_size for spikes, 1/sample_rate for "
            f"continuous). A categorical stream cannot satisfy this because its "
            f"encoder uses that axis for categories."
        )
    if grid is not None and grid.overlapping:
        raise ValueError(
            f"{caller} needs a grid whose rows tile time. Its windows of {grid.span:g} start "
            f"every {grid.step:g}, so neighbouring rows share samples and an offset of one row "
            f"reaches back into the row before. Leave step_size and step_fraction unset, so that the "
            f"rows step by one window."
        )
    reach_rows = int(np.ceil(reach / grid.step - 1e-9)) if grid is not None and reach else 0
    return OrderedDict((n, r.squeeze(-1)) for n, r in rows.items()), missing, reach_rows
