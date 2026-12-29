# neural_mi/analysis/assemble.py
"""Turn per-repeat records into the one result shape every analysis returns.

Every analysis runs the same pipeline: expand the configurations, axis values and
repeats; train each network; combine the networks of a repeat into one value;
aggregate the repeats. This module holds the two ends of that pipeline that do
not depend on the analysis: collecting the values that each network reports about itself,
and assembling repeat rows into a :class:`~neural_mi.results.Results`. ``analysis/grid.py`` expands a
``sweep_grid`` into its configurations.

A repeat row is a plain dict carrying ``config_id``, the grid keys of its
configuration, the axis keys of the analysis (such as ``corruption_level`` of ``coding_precision()``), a
repeat index (``repeat_id``), the repeat's value of the quantity
under ``estimate`` and the diagnostics of the repeat that the analysis reports.
"""
import math
import warnings
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from neural_mi.analysis.quantity import QUANTITIES
from neural_mi.analysis.grid import (GRID_VALUES_KEY, config_lookup, config_place, hashable, split_grid,
                                      value_places)
from neural_mi.messages import user_stacklevel
from neural_mi.units import MI_HISTORY_KEYS, MI_KEYS, NATS_TO_BITS
from neural_mi.results import Results, estimate_of

# Values one trained network reports about itself. A repeat of one network carries these as columns of
# ``repeats``. A repeat of several networks keeps them per network under ``details[config_id]['trainings']``.
NETWORK_KEYS: Tuple[str, ...] = (
    'train_mi', 'test_mi', 'train_mi_raw', 'best_epoch', 'peak_epoch', 'curve_diagnosis',
    'band_first_epoch', 'band_last_epoch', 'band_train_mi_low', 'band_train_mi_high', 'conservative_epoch', 'train_mi_at_peak', 'is_all_negative',
    'test_eval_rows', 'n_test_eval_blocks', 'train_eval_rows', 'n_train_eval_blocks', 'test_mi_ceiling', 'train_mi_ceiling',
    'test_ceiling_fraction', 'train_ceiling_fraction', 'saturated_epoch_fraction',
    'participation_ratio_eig', 'participation_ratio_singular', 'embedding_spectrum', 'decoder_recon_loss',
    'retained_window_fraction', 'n_windows_built', 'n_windows_retained',
    'row_step', 'row_span', 'row_lags', 'model_path', 'device', 'training_error',
    'test_mi_history', 'train_mi_history', 'embedding_spectrum_history',
)

# Per-network outputs too large or too structured for a table column: every
# key starting with one of these prefixes. They are kept per repeat under
# ``details[config_id]['embeddings'][repeat_id]``. The prefixes are specific enough
# to leave out model settings such as ``embedding_dim``.
EMBEDDING_PREFIXES: Tuple[str, ...] = ('embeddings_', 'embedding_history')

REPEAT_KEYS: Tuple[str, ...] = ('repeat_id', 'noise_draw_id')

# The key of every term of every quantity. The value of a term arrives in nats, as the fields of MI_KEYS do.
TERM_KEYS: Tuple[str, ...] = tuple(dict.fromkeys(term.key for kind in QUANTITIES.values() for term in kind.terms))


def convert_record(record: Dict[str, Any], to_bits: bool) -> Dict[str, Any]:
    """A copy of `record` with its MI-valued entries in the requested units."""
    if not to_bits:
        return dict(record)
    out = dict(record)
    for key in {*MI_KEYS, *TERM_KEYS}:
        value = out.get(key)
        if isinstance(value, (int, float, np.floating)) and not isinstance(value, bool):
            out[key] = float(value) * NATS_TO_BITS
    for key in MI_HISTORY_KEYS:
        seq = out.get(key)
        if isinstance(seq, (list, tuple, np.ndarray)):
            out[key] = [v if v is None or (isinstance(v, float) and math.isnan(v)) else v * NATS_TO_BITS
                        for v in seq]
    return out


def single_network_rows(task_results: List[Dict[str, Any]], sweep_grid: Optional[Dict[str, Sequence]],
                        to_bits: bool):
    """Repeat rows for analyses whose repeat is one trained network.

    Returns ``(rows, details)``. Each row carries the network's
    measurements, with ``estimate`` its training-side estimate (0 when its held-out MI
    never rose above zero). The column of a swept key has the value that the caller wrote, also where a measurement
    has the same name, such as ``test_eval_rows``. Embeddings, when requested, go to
    ``details[config_id]['embeddings'][repeat_id]``.
    """
    config_keys, configs, find = config_lookup(sweep_grid)
    has_run_id = 'repeat_id' in (sweep_grid or {})
    rows, details = [], {i: {} for i in range(len(configs))}
    for result in task_results:
        cid = find(result)
        rid = result.get('repeat_id', 0) if has_run_id else 0
        values = convert_record(network_values(result), to_bits)
        written = {**result, **(result.get(GRID_VALUES_KEY) or {})}
        row = {'config_id': cid, **{k: written.get(k) for k in config_keys}, 'repeat_id': rid,
               'estimate': values.get('train_mi'),
               **{k: value for k, value in values.items() if k not in config_keys}}
        rows.append(row)
        embeddings = embedding_values(result)
        if embeddings:
            details[cid].setdefault('embeddings', {})[rid] = embeddings
    return rows, details


def network_values(task_result: Dict[str, Any]) -> Dict[str, Any]:
    """The per-network measurements out of one training task's result dict."""
    return {k: task_result[k] for k in NETWORK_KEYS if k in task_result}


def embedding_values(task_result: Dict[str, Any]) -> Dict[str, Any]:
    """The embedding arrays out of one training task's result dict, if any."""
    return {k: v for k, v in task_result.items() if k.startswith(EMBEDDING_PREFIXES)}


def _keep_none(table: pd.DataFrame, written: Mapping[str, List[Any]]) -> pd.DataFrame:
    """``table`` with the columns of the swept keys as the caller wrote their values. ``written`` gives for each key the
    value of every row. pandas writes NaN in place of a None that stands among numbers or among texts, so a column
    with a None becomes a column of objects. Every other column keeps the type that pandas gave it."""
    for key, values in written.items():
        if key in table.columns and any(value is None for value in values):
            table[key] = pd.Series(values, index=table.index, dtype=object)
    return table


def aggregate(runs: pd.DataFrame, group_cols: Sequence[str],
              mean_cols: Iterable[str] = (), first_cols: Iterable[str] = (),
              counted: Optional[Mapping[str, str]] = None, signed: bool = False, warn: bool = True) -> pd.DataFrame:
    """One row per group: ``estimate_mean``, ``estimate_std``, ``n_repeats``, ``n_zero_repeats``, ``n_failed_repeats`` and column means.

    A repeat that carries its measured value in ``estimate_raw`` (a difference of
    networks, a rigorous fit, a plain estimate of an estimator that trains no
    network) is a measurement whatever its sign. A group is measured when its
    repeats carry such a value, and a repeat of a trained network in the same
    result carries none. In a measured group a
    negative one is part of the spread of a small value: ``estimate_mean`` is the
    mean of every repeat's measured value, reported as 0 when it is negative
    and kept in ``estimate_raw_mean``, and ``estimate_std`` is their spread. Any column in
    ``mean_cols`` with a ``_raw`` companion is averaged the same way, with its measured mean in ``<col>_raw_mean`` and
    its spread in ``<col>_std``. A single
    network's repeat reported as 0 produced nothing (it learned nothing that
    generalises): the means and spreads use the repeats that produced a value,
    ``n_zero_repeats`` counts the others, and a group whose repeats all produced
    nothing reports 0 without a spread. ``estimate_std`` is the sample standard deviation across the
    repeats used and is NaN below two, never 0. ``mean_cols`` are averaged into
    ``<col>_mean`` the same way;
    ``first_cols`` are constant within a group and copied. ``n_repeats`` counts
    every repeat, and ``n_failed_repeats`` those that could not produce a number (NaN),
    such as a repeat of a difference in which a term failed
    (:func:`neural_mi.analysis.quantity.combine_terms`). They are left out of
    every mean and spread.
    ``counted`` maps a column of ``mean_cols`` to the key under which the
    repeats without a value in it (NaN) are counted, as ``n_failed_repeats`` counts
    those of the value: ``n_failed_repeats_reverse`` for the reverse direction
    of transfer entropy (``estimate_reverse``).
    ``signed`` says that the quantity can be negative, such as interaction information. Every value of such a
    quantity is a measurement and none is reported as 0. ``warn`` asks for the warning about the repeats that
    produced nothing.
    Grid values that pandas cannot group on (dicts) are grouped by a hashable
    stand-in and restored afterwards.
    """
    mean_cols = [c for c in mean_cols if c in runs.columns]
    first_cols = [c for c in first_cols if c in runs.columns and c not in group_cols]

    work = runs.copy()
    keyed = {}
    for col in group_cols:
        key = f'__key_{col}'
        work[key] = work[col].map(hashable)
        keyed[col] = key
    key_cols = [keyed[c] for c in group_cols]

    with_raw = 'estimate_raw' in work.columns
    rows, zero_groups = [], []
    grouper = key_cols[0] if len(key_cols) == 1 else key_cols
    for _, group in work.groupby(grouper, sort=False, dropna=False):
        n_rows = len(group)
        # A group is measured when its repeats carry their measured value. A repeat of a trained network in the
        # same result carries none: it has a value and no estimate_raw.
        measured = signed or (with_raw and not (group['estimate_raw'].isna() & group['estimate'].notna()).any())
        # The repeats without a value in a counted column, read before any repeat is left out of the means.
        counts = {key: int(pd.to_numeric(group[f'{col}_raw' if f'{col}_raw' in group.columns else col],
                                          errors='coerce').isna().sum())
                  for col, key in (counted or {}).items() if col in group.columns}
        if measured:
            values, n_zero_repeats = pd.to_numeric(group['estimate' if signed else 'estimate_raw'], errors='coerce'), 0
            nothing = False
            n_failed_repeats = int(values.isna().sum())
        else:
            values = pd.to_numeric(group['estimate'], errors='coerce')
            n = int(values.notna().sum())
            n_failed_repeats = n_rows - n
            n_zero_repeats = int((values == 0).sum())
            nothing = n_zero_repeats == n
            if not nothing:
                used = values.notna() & (values != 0)
                group, values = group[used.values], values[used.values]
            if n >= 2 and n_zero_repeats:
                zero_groups.append((n_zero_repeats, n))
        row = {col: group[col].iloc[0] for col in group_cols}
        n_used = int(values.notna().sum())
        mean = float(values.mean()) if n_used else math.nan
        row['estimate_mean'] = max(mean, 0.0) if measured and not signed and n_used else mean
        if measured and not signed:
            row['estimate_raw_mean'] = mean
        row['estimate_std'] = float(values.std(ddof=1)) if n_used >= 2 and not nothing else math.nan
        row['n_repeats'] = n_rows
        row['n_zero_repeats'] = n_zero_repeats
        row['n_failed_repeats'] = n_failed_repeats
        row.update(counts)
        for col in mean_cols:
            raw = f'{col}_raw' in group.columns
            col_values = pd.to_numeric(group[f'{col}_raw' if raw else col], errors='coerce')
            col_mean = float(col_values.mean()) if col_values.notna().any() else math.nan
            row[f'{col}_mean'] = max(col_mean, 0.0) if raw and not math.isnan(col_mean) else col_mean
            if raw:
                row[f'{col}_raw_mean'] = col_mean
                row[f'{col}_std'] = float(col_values.std(ddof=1)) if col_values.notna().sum() >= 2 else math.nan
        for col in first_cols:
            row[col] = group[col].iloc[0]
        rows.append(row)
    if warn:
        _warn_zero_repeats(zero_groups)
    return _keep_none(pd.DataFrame(rows), {col: [row[col] for row in rows] for col in group_cols})


def _warn_zero_repeats(zero_groups: List[Tuple[int, int]]) -> None:
    """Say once per result which repeats produced nothing and were left out."""
    if not zero_groups:
        return
    n_zero_repeats = sum(z for z, _ in zero_groups)
    n_all = sum(n for _, n in zero_groups)
    all_zero = sum(1 for z, n in zero_groups if z == n)
    reading = (f"{all_zero} row(s) had no repeat that produced a value and report 0. "
               if all_zero else "")
    advice = ("A repeat that produced nothing among clearly positive ones is most likely a failed run. When every "
              "repeat is near zero, the quantity itself may be near zero. result.repeats keeps every repeat.")
    if len(zero_groups) == 1:
        warnings.warn(
            f"{n_zero_repeats} of {n_all} repeats produced nothing (reported as 0) and are left out of "
            f"estimate_mean and estimate_std. {reading}{advice}",
            UserWarning, stacklevel=user_stacklevel(),
        )
    else:
        warnings.warn(
            f"{len(zero_groups)} rows of dataframe hold {n_zero_repeats} of their {n_all} repeats that "
            f"produced nothing (reported as 0). Those repeats are left out of estimate_mean and "
            f"estimate_std. n_zero_repeats counts them in each row. {reading}{advice}",
            UserWarning, stacklevel=user_stacklevel(),
        )


def shown_as(view: Dict[str, Any], dataframe: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """The view of a result as its shape asks. In ``compare()`` a result of one configuration overlays its
    training curve, or its extrapolation with the rigorous correction. A result of several configurations
    overlays its MI over the swept key instead (``'curves'``)."""
    view = dict(view)
    if view.get('overlay') in ('training', 'extrapolations') and dataframe is not None and len(dataframe) > 1:
        view['overlay'] = None
    return view


def build_results(params: Dict[str, Any], runs_rows: List[Dict[str, Any]], *,
                  config_keys: Sequence[str] = (), axis_keys: Sequence[str] = (),
                  mean_cols: Iterable[str] = (), first_cols: Iterable[str] = (),
                  details: Optional[Dict[int, Dict[str, Any]]] = None,
                  row_scalars: Optional[Dict[Any, Dict[str, Any]]] = None,
                  view: Optional[Dict[str, Any]] = None,
                  counted: Optional[Mapping[str, str]] = None, signed: bool = False):
    """Assemble repeat rows into a :class:`Results`.

    Parameters
    ----------
    params : dict
        The full resolved configuration of the call.
    runs_rows : list of dict
        One dict per repeat, each with ``config_id``, the configuration's grid
        keys, the axis keys, a repeat index and ``estimate``.
    config_keys, axis_keys : sequence of str
        The grid keys that vary and the axis keys of the analysis. Together with
        ``config_id`` they define one ``dataframe`` row.
    mean_cols : iterable of str
        Per-repeat columns averaged into ``<col>_mean`` (term values,
        ``test_mi``, participation ratios).
    first_cols : iterable of str
        Per-configuration columns that are constant within a row.
    details : dict, optional
        ``{config_id: {...}}`` structured diagnostics per configuration.
    row_scalars : dict, optional
        ``{config_id: {column: value}}`` scalars that belong on every
        ``dataframe`` row of a configuration (``error_amplification``,
        ``estimate_error``). They are computed by the analysis,
        not averaged here, because they are functions of the aggregate.
        A key ``(*axis values, config_id)`` puts them on the row of one
        value of the axis, such as the fit of one lag.
    view : dict, optional
        How the result draws and summarises itself
        (:func:`neural_mi.analysis.analyses.view_of`).
    counted, signed : optional
        The columns whose repeats without a value are counted, and whether the quantity can be negative
        (:func:`aggregate`).
    """

    # A grid value given as a list (a per-layer hidden_dim) is recorded as a
    # tuple, so the column can be grouped and filtered on.
    runs_rows = [{**row, **{key: tuple(row[key]) for key in config_keys if isinstance(row.get(key), list)}}
                 for row in runs_rows]
    runs = _keep_none(pd.DataFrame(runs_rows), {key: [row.get(key) for row in runs_rows] for key in config_keys})
    ordered = ['config_id', *config_keys, *axis_keys]
    repeat = [k for k in REPEAT_KEYS if k in runs.columns]
    lead = [c for c in ordered + repeat + ['estimate'] if c in runs.columns]
    if not runs.empty:
        runs = runs[lead + [c for c in runs.columns if c not in lead]]
        runs = runs.sort_values(['config_id'], kind='stable').reset_index(drop=True)

    params = dict(params)
    params['config_keys'] = list(config_keys)
    params['axis_keys'] = list(axis_keys)

    group_cols = [c for c in ordered if c in runs.columns]
    dataframe = aggregate(runs, group_cols, mean_cols=mean_cols, first_cols=first_cols, counted=counted, signed=signed)
    for key, scalars in (row_scalars or {}).items():
        *axis_values, cid = key if isinstance(key, tuple) else (key,)
        mask = dataframe['config_id'] == cid
        for col, value in zip(axis_keys, axis_values):
            mask &= dataframe[col] == value
        for col, value in scalars.items():
            if col not in dataframe.columns:
                dataframe[col] = math.nan if not isinstance(value, (bool, np.bool_)) else None
                dataframe[col] = dataframe[col].astype(object)
            dataframe.loc[mask, col] = value
    # The column of a swept key keeps the values that the caller wrote.
    for col in dataframe.columns:
        if col not in config_keys and dataframe[col].dtype == object:
            try:
                dataframe[col] = pd.to_numeric(dataframe[col])
            except (TypeError, ValueError):
                pass

    return Results(settings=params, estimate=estimate_of(dataframe),
                   dataframe=dataframe, repeats=runs.reset_index(drop=True),
                   details={int(k): v for k, v in (details or {}).items()}, view=shown_as(view or {}, dataframe))


def merge_results(parts, sweep_grid: Dict[str, Sequence], params: Dict[str, Any],
                  view: Optional[Dict[str, Any]] = None):
    """Combine calls that each ran part of one ``sweep_grid`` into one Results.

    Used when a grid varies a value that the preparation of the data reads, such
    as a setting of a signal, the window, the lag or a window of the quantity.
    The data are prepared once for each combination of these values, and each
    preparation runs the rest of the grid.

    Parameters
    ----------
    parts : list of (dict, Results)
        The grid values a call held fixed, and that call's result. Each call ran
        the grid without those keys. The parts come in the order of the configurations of the keys that they fix
        (:func:`neural_mi.analysis.grid.split_grid`), so the place of a part gives the place of each of its values,
        also for two equal values.
    sweep_grid : dict
        The full grid the caller passed.
    params : dict
        The call's parameters, recorded on the merged result.
    view : dict, optional
        The view of the quantity that the call named (:func:`neural_mi.analysis.analyses.view_of`). A part whose
        windows leave the conditioning group of the quantity empty estimated plain MI and has the view of that
        estimate. Where the views of the parts differ, the result as a whole takes ``view``, and each configuration
        whose part has another view keeps the view of its part in ``details[config_id]['view']``.
    """

    config_keys, _, _ = config_lookup(sweep_grid)
    runs_parts, frames, details, part_of = [], [], {}, {}
    axis_keys: List[str] = []
    fixed_keys = list(parts[0][0]) if parts else []
    fixed_grid = {k: (sweep_grid or {})[k] for k in fixed_keys}
    for at, (fixed, part) in enumerate(parts):
        inner_grid = {k: v for k, v in (sweep_grid or {}).items() if k not in fixed}
        inner_configs, _ = split_grid(inner_grid)
        # The place of each value of the part and of each value of its inner configuration gives the place of the
        # configuration in the whole grid.
        remap = {cid: config_place(sweep_grid, {**value_places(fixed_grid, at), **value_places(inner_grid, cid)})
                 for cid in range(len(inner_configs))}
        axis_keys = list(part.settings.get('axis_keys') or [])
        for table, out in ((part.repeats, runs_parts), (part.dataframe, frames)):
            table = table.copy()
            for key, value in fixed.items():
                table[key] = [value] * len(table)
            table['config_id'] = table['config_id'].map(remap)
            out.append(table)
        for cid, entry in part.details.items():
            details[remap[int(cid)]] = entry
        part_of.update({remap[cid]: at for cid in remap})

    lead = ['config_id', *config_keys, *axis_keys]

    def _ordered(frames_list):
        frame = _keep_none(pd.concat(frames_list, ignore_index=True),
                           {key: [value for part in frames_list for value in part[key]] for key in config_keys})
        cols = [c for c in lead if c in frame.columns]
        frame = frame[cols + [c for c in frame.columns if c not in cols]]
        return frame.sort_values('config_id', kind='stable').reset_index(drop=True)

    runs = _ordered(runs_parts)
    dataframe = _ordered(frames)
    merged_params = dict(params)
    merged_params['config_keys'] = list(config_keys)
    merged_params['axis_keys'] = axis_keys
    # Where every part has the same view, the first part's view describes the whole.
    views = [part.view for _, part in parts]
    whole = shown_as(dict(views[0]) if views else {}, dataframe)
    if view is not None and any(other != views[0] for other in views[1:]):
        whole = shown_as(view, dataframe)
        for cid, at in part_of.items():
            if views[at] != whole:
                details[cid] = {**details.get(cid, {}), 'view': views[at]}
    return Results(settings=merged_params, estimate=estimate_of(dataframe),
                   dataframe=dataframe, repeats=runs, details=details, view=whole)
