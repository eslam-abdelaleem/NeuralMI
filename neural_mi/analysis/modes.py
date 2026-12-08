# neural_mi/analysis/modes.py
"""One producer per mode: prepared data in, repeat rows out.

A producer runs a mode's networks for every configuration and repeat of a
``sweep_grid`` and combines each repeat into one row (see
:mod:`neural_mi.analysis.assemble`). The observed call and every permutation
trial go through the same producer, so a null distribution is built from
exactly the rows the observed value was built from.

Producers are module-level functions so a permutation trial can be sent to a
worker process.
"""
import math
from collections import OrderedDict
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

from neural_mi.data.processors import stream_kind_of, stream_scaling
from neural_mi.defaults import RIGOROUS_SETTINGS, default_of, rigorous_settings, setting, resolved
from neural_mi.analysis.assemble import convert_record, embedding_values, network_values, single_network_rows
from neural_mi.analysis.grid import config_lookup, merge_grid_values, split_grid
from neural_mi.units import NATS_TO_BITS
from neural_mi.data import check as data_check
from neural_mi.data.arrays import _as_tensor
from neural_mi.models.factory import _encoders_scale, encoders_scale
from neural_mi.data.offsets import one_step_series
from neural_mi.preprocessing import RATE_QUANTITIES
from neural_mi.data.streams import prepare
from neural_mi.analysis.quantity import QUANTITIES, QuantityKind, amplification_factor, directionality_index
from neural_mi.analysis.runner import run_tasks
from neural_mi.messages import logger, user_stacklevel
from neural_mi.analysis.dimensionality import mode_defaults as dimensionality_defaults
from neural_mi.config import (Conditional, Dimensionality, Interaction, Lag, Pairwise, Precision,
                              Rigorous, Transfer)
from neural_mi.analysis.estimate import (combine_results, offsets_of, offsets_plan, pair_plan, report_combination,
                                         results_by_term, term_tasks)
from neural_mi.analysis.dimensionality import check_dimensionality_settings
from neural_mi.analysis.lag import check_lag_settings
from neural_mi.analysis.precision import check_precision_settings
from neural_mi.analysis.ladder import (check_rigorous_settings, fit_ladders, ladder_tables, ladder_tasks,
                                       refuse_valueless, rungs_left_out)
from neural_mi.analysis.dimensionality import _best, _curve, run_dimensionality_analysis
from neural_mi.analysis.lag import lag_plans
from neural_mi.analysis.pairwise import pair_plans
from neural_mi.models.io import with_model_labels
from neural_mi.analysis.precision import run_precision_analysis
from neural_mi.data.plan import RowPlan
from neural_mi.data.rows import kept_rows

# Repeat-level fit values a rigorous extrapolation reports.
_FIT_KEYS = (
    'mi_error', 'mi_error_pred', 'slope', 'is_reliable', 'linear_region_found',
    'enough_gamma_points', 'curvature_coefficient', 'curvature_se', 'curvature_t',
    'curvature_slope', 'fit_quality_warning', 'leverage_warning', 'r_squared',
    'max_abs_residual', 'loo_intercept_shift', 'gammas_used', 'chunking_mode',
    'n_tasks_created', 'saturated_gammas', 'zero_rungs', 'unresolved_rungs',
)



def _floor_at_zero(row: Dict[str, Any], key: str) -> bool:
    """Report a negative ``row[key]`` as 0 and keep the measured value as
    ``row[key + '_raw']``. Returns whether the value was negative."""
    value = row.get(key)
    negative = value is not None and not (isinstance(value, float) and math.isnan(value)) and value < 0
    row[f'{key}_raw'] = value
    if negative:
        row[key] = 0.0
    return negative


def _produced(rows, details, config_keys, *, mean_cols=('test_mi',),
              first_cols=(), row_scalars=None) -> Dict[str, Any]:
    """A producer's rows and how to aggregate them. The axis they run along within each configuration is
    the mode's own, declared in MODES, which produce() adds."""
    return dict(rows=rows, details=details, config_keys=list(config_keys),
                mean_cols=list(mean_cols), first_cols=list(first_cols),
                row_scalars=row_scalars or {})


# ---------------------------------------------------------------------------
# The estimates of a quantity, plain or with the rigorous correction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Part:
    """One estimate that an analysis asks for: the plan of its rows, the parameters of its tasks and the values
    of the axis of the analysis that its rows carry, such as ``{'lag': 2}`` (none for a plain estimate).
    ``reverse`` is the plan of the reverse direction of transfer entropy, with the roles of X and Y swapped."""
    plan: Any
    params: Dict[str, Any]
    axis: Dict[str, Any] = field(default_factory=dict)
    reverse: Any = None


def estimates(parts: List[Part], kind: QuantityKind, grid, ctx, *, to_bits, n_workers) -> Dict[str, Any]:
    """The rows of the estimates of ``kind`` that an analysis asks for, one :class:`Part` each, for every
    configuration and repeat of ``grid``.

    Without ``ctx['rigorous']`` each part is a plain estimate (:func:`neural_mi.analysis.estimate.term_tasks`).
    With it each part is the fit of its gamma ladder (:func:`neural_mi.analysis.ladder.ladder_tasks`), and
    ``ctx['rigorous']`` holds the resolved settings of the correction. ``ctx['bidirectional']`` adds the reverse
    direction of transfer entropy, which has its own estimates or its own ladder. All the trainings of the call
    go to the runner in one list.
    """
    settings = ctx.get('rigorous')
    directions = [(kind, 'plan')]
    if ctx.get('bidirectional'):
        directions.append((QUANTITIES[kind.reverse], 'reverse'))
    jobs, tasks = [], []
    for part in parts:
        for direction, attribute in directions:
            plan = getattr(part, attribute)
            found, layout = (term_tasks(plan, direction, part.params, grid) if settings is None
                             else ladder_tasks(plan, direction, part.params, grid, settings))
            jobs.append((direction, len(tasks), len(found), layout))
            tasks.extend(found)
    if settings is not None:
        logger.info(f"{kind.label}: the gamma ladder trains {len(tasks)} networks.")
    for direction, _ in directions:
        if settings is None and len(direction.terms) > 1:
            logger.info(f"{direction.label}: estimating " + ", ".join(f"I({term.label})" for term in direction.terms)
                        + "...")
    results = run_tasks(tasks, n_workers=n_workers, desc=kind.label,
                        show_progress=setting(parts[0].params, 'show_progress'))
    read = [(direction, results[start:start + size], layout) for direction, start, size, layout in jobs]
    by_part = [read[i * len(directions):(i + 1) * len(directions)] for i in range(len(parts))]
    if settings is None:
        return _plain_estimates(parts, by_part, kind, grid, to_bits)
    return _ladder_estimates(parts, by_part, kind, grid, settings, to_bits)


def _keyed(part: Part, key):
    """A key of ``details`` or of the scalars of a configuration, with the values of the part's axis before it."""
    return (*part.axis.values(), key) if part.axis else key


def _plain_estimates(parts, by_part, kind, grid, to_bits) -> Dict[str, Any]:
    """The rows of plain estimates: one network per repeat for a quantity of one term, and the combination of
    the terms of each repeat for a quantity of several terms."""
    config_keys, configs, find = config_lookup(grid)
    _, run_ids = split_grid(grid)
    both = len(by_part[0]) > 1
    rows, details, scalars = [], {cid: {} for cid in range(len(configs))}, {}
    for part, read in zip(parts, by_part):
        raw = {}
        for direction, results, sizes in read:
            by_term = results_by_term(direction, results, sizes)
            raw.update({term.raw: by_term[term.key] for term in direction.terms})
        if len(kind.terms) == 1:
            found, entries, _ = single_network_rows(raw[kind.terms[0].raw], grid, to_bits)
            rows.extend({**row, **part.axis} for row in found)
            for cid, entry in entries.items():
                for rid, values in (entry.get('embeddings') or {}).items():
                    details[cid].setdefault('embeddings', {})[_keyed(part, rid)] = values
            continue
        for cid, cfg in enumerate(configs):
            in_config = {key: [r for r in results if find(r) == cid] for key, results in raw.items()}
            found, trainings = _difference_rows(kind, in_config, cid, cfg, config_keys, run_ids, to_bits,
                                                bidirectional=both, report=merge_grid_values(part.params, cfg))
            rows.extend({**row, **part.axis} for row in found)
            details[cid].setdefault('trainings', []).extend({**part.axis, **record} for record in trainings)
            scalars[_keyed(part, cid)] = _difference_scalars(kind, found, bidirectional=both)
    for entry in details.values():
        if 'trainings' in entry:
            entry['trainings'] = pd.DataFrame(entry['trainings'])
    if len(kind.terms) == 1:
        return _produced(rows, details, config_keys)
    mean_cols = [term.key for term in kind.terms]
    if both:
        mean_cols += [term.key for term in QUANTITIES[kind.reverse].terms] + ['te_yx', 'directionality_index']
    return _produced(rows, details, config_keys, mean_cols=mean_cols, row_scalars=scalars)


def _ladder_estimates(parts, by_part, kind, grid, settings, to_bits) -> Dict[str, Any]:
    """The rows of the fits of the gamma ladders: one fit per configuration and repeat of each part and
    direction. ``details[config_id]['trainings']`` holds one row for each rung. For plain MI it is the network of
    the rung with all its values. For a quantity of several terms it is the combined value of the rung with the
    diagnosis of its joint term, under the component ``'combined'``, and ``'combined_yx'`` for the reverse
    direction of transfer entropy."""
    config_keys, configs, find = config_lookup(grid)
    tables = [[ladder_tables(direction, results, ladders) for direction, results, ladders in read] for read in by_part]
    refuse_valueless([table for found in tables for direction in found for table in direction])
    several = len(kind.terms) > 1
    rows, details = [], {cid: {} for cid in range(len(configs))}
    trainings = {cid: [] for cid in range(len(configs))}
    for part, read, found in zip(parts, by_part, tables):
        fits = [fit_ladders(ladders, direction_tables, settings, direction=' (Y to X)' if at else '', axis=part.axis)
                for at, ((_, _, ladders), direction_tables) in enumerate(zip(read, found))]
        for i, fit in enumerate(fits[0]):
            cid, rid = find(fit), fit.get('run_id', 0)
            row = {'config_id': cid, **{k: fit.get(k) for k in config_keys}, **part.axis, 'run_id': rid,
                   **_fit_row(fit, to_bits, kind)}
            directions = [(fit, '', {'component': 'combined'} if several else {})]
            if len(fits) > 1:
                back = fits[1][i]
                row.update(_reverse_fit_row(back, to_bits, QUANTITIES[kind.reverse]))
                row['directionality_index'] = directionality_index(row['mi'], row['te_yx'])
                directions.append((back, '_yx', {'component': 'combined_yx'}))
            rows.append(row)
            for direction, suffix, component in directions:
                for key, values in _per_gamma(direction, to_bits).items():
                    details[cid].setdefault(key + suffix, {})[_keyed(part, rid)] = values
                # A rung that produced nothing or did not resolve is left out of every fit (left_out).
                zero, unresolved = rungs_left_out(direction['rungs'])
                for rung, left_out in zip(direction['rungs'].to_dict(orient='records'), zero | unresolved):
                    trainings[cid].append({**part.axis, 'run_id': rid, 'gamma': rung['gamma'], 'chunk': rung['chunk'],
                                           **component, **convert_record(network_values(rung), to_bits),
                                           'left_out': bool(left_out)})
    for cid, records in trainings.items():
        details[cid]['trainings'] = pd.DataFrame(records)
    produced = _rigorous_produced(rows, details, config_keys, axis_keys=tuple(parts[0].axis))
    if len(by_part[0]) > 1:
        produced['mean_cols'] = ['te_yx', 'directionality_index']
    return produced


# The diagnostics of each value of gamma that a fit gives (rigorous.fit_ladder), which details[config_id] keeps
# for each repeat: the spread of the chunks and the mean ceiling, in the reported units, and the mean saturation.
_PER_GAMMA_KEYS = ('per_gamma_train_mi_spread', 'per_gamma_ceiling_mi', 'per_gamma_saturation')


def _per_gamma(fit: Dict[str, Any], to_bits: bool) -> Dict[str, Dict[int, float]]:
    """The diagnostics of each value of gamma of one fit, by key and value of gamma."""
    scale = NATS_TO_BITS if to_bits else 1.0
    return {key: {int(g): float(v) * (1.0 if key == 'per_gamma_saturation' else scale)
                  for g, v in (fit.get(key) or {}).items()}
            for key in _PER_GAMMA_KEYS}


def _fit_row(fit: Dict[str, Any], to_bits: bool, kind: QuantityKind) -> Dict[str, Any]:
    """One fit as a row. An extrapolated value of a quantity that cannot be negative is reported as 0 when it
    comes out below zero, with the extrapolated value kept as ``mi_raw``."""
    row = {'mi': fit.get('mi_corrected')}
    row.update({k: fit[k] for k in _FIT_KEYS if k in fit})
    row = convert_record(row, to_bits)
    if not kind.signed:
        _floor_fit(row, 'mi', 'mi_error', kind, to_bits)
    return row


def _reverse_fit_row(fit: Dict[str, Any], to_bits: bool, kind: QuantityKind) -> Dict[str, Any]:
    """The columns of the reverse direction of transfer entropy from the fit of its own ladder: its value
    ``te_yx``, the half-width ``te_yx_error`` and ``te_yx_is_reliable``."""
    row = convert_record({'te_yx': fit.get('mi_corrected'), 'te_yx_error': fit.get('mi_error')}, to_bits)
    row['te_yx_is_reliable'] = fit.get('is_reliable')
    if not kind.signed:
        _floor_fit(row, 'te_yx', 'te_yx_error', kind, to_bits)
    return row


def _floor_fit(row: Dict[str, Any], key: str, error_key: str, kind: QuantityKind, to_bits: bool) -> None:
    """Report a negative extrapolated ``row[key]`` of a quantity that cannot be negative as 0, and say so."""
    if not _floor_at_zero(row, key):
        return
    units = 'bits' if to_bits else 'nats'
    error = row.get(error_key)
    spread = f" ± {error:.4f}" if isinstance(error, (int, float)) and math.isfinite(error) else ""
    warnings.warn(
        f"The extrapolated {kind.label} is negative ({row[key + '_raw']:.4f}{spread} {units}). It cannot be "
        f"negative. It is reported as 0 {units} and the extrapolated value is kept as {key}_raw in result.runs. A "
        f"value this close to zero is not resolved at this sample size.",
        UserWarning, stacklevel=user_stacklevel(),
    )


def _rigorous_produced(rows, details, config_keys, axis_keys=()):
    """Per-configuration scalars of a rigorous result: the fit's half-width when there is one repeat, and how
    many repeats' fits are reliable. With an axis, each value of the axis of a configuration has its own."""
    by_group: Dict[Any, List[Dict[str, Any]]] = {}
    for row in rows:
        key = (*(row[k] for k in axis_keys), row['config_id']) if axis_keys else row['config_id']
        by_group.setdefault(key, []).append(row)
    scalars = {}
    for key, reps in by_group.items():
        scalars[key] = {
            'mi_error': reps[0].get('mi_error') if len(reps) == 1 else math.nan,
            'n_reliable': int(sum(bool(r.get('is_reliable')) for r in reps)),
        }
    return _produced(rows, details, config_keys, mean_cols=(), row_scalars=scalars)


def _combined(kind, raw, n_repeats, scale, report=None, raw_key='mi_raw'):
    """One direction of a difference quantity, combined by the rule every combined quantity follows
    (:func:`neural_mi.analysis.estimate.combine_results`), padded to ``n_repeats`` and in the reported units.
    ``raw`` holds the task results of each term under its ``raw`` key. ``report``, the parameters of the
    configuration, asks for the log line and the warnings of the combination (``report_combination``).
    ``raw_key`` is where the row keeps the measured value."""
    combined = combine_results(kind, {term.key: raw.get(term.raw) for term in kind.terms}, warn=report is not None)
    if report is not None:
        report_combination(kind, combined, report, raw_key=raw_key)

    def padded(values):
        return [v * scale for v in values] + [math.nan] * (n_repeats - len(values))

    failed = combined['failed'] + [[term.key for term in kind.terms]] * (n_repeats - len(combined['failed']))
    return (padded(combined['per_repeat']),
            {term.key: padded(combined['components'][term.key]) for term in kind.terms}, failed)


def _difference_rows(kind, raw, cid, cfg, config_keys, run_ids, to_bits, bidirectional=default_of('bidirectional'),
                     report=None):
    """Pair the components' repeats by position and combine each pair.

    A repeat in which a term failed has no value: its combination and its terms
    are NaN, and ``failed_term`` names the terms that failed. ``report``, the
    parameters of the configuration, asks for the log line and the warnings of
    the combination.
    """
    scale = NATS_TO_BITS if to_bits else 1.0
    n = len(run_ids)
    values, components, failed = _combined(kind, raw, n, scale, report=report)
    if bidirectional:
        back_values, back_components, back_failed = _combined(QUANTITIES[kind.reverse], raw, n, scale,
                                                              report=report, raw_key='te_yx_raw')
    rows, trainings = [], []
    for i, rid in enumerate(run_ids):
        comp = {col: vals[i] for col, vals in components.items()}
        row = {'config_id': cid, **{k: cfg.get(k) for k in config_keys}, 'run_id': rid,
               'mi': values[i], **comp}
        if not kind.signed:
            _floor_at_zero(row, 'mi')
        failed_terms = list(failed[i])
        if bidirectional:
            row.update({col: vals[i] for col, vals in back_components.items()})
            row['te_yx'] = back_values[i]
            _floor_at_zero(row, 'te_yx')
            failed_terms += back_failed[i]
            row['directionality_index'] = directionality_index(row['mi'], row['te_yx'])
        row['failed_term'] = ', '.join(failed_terms) if failed_terms else None
        rows.append(row)
    for term in kind.terms + (QUANTITIES[kind.reverse].terms if bidirectional else ()):
        for i, result in enumerate(raw.get(term.raw) or []):
            rid = run_ids[i] if i < len(run_ids) else i
            trainings.append({'run_id': rid, 'component': term.key,
                              **convert_record(network_values(result), to_bits)})
    return rows, trainings


def _mean_with_value(values) -> float:
    """The mean of the values that are not NaN, or NaN when there are none."""
    kept = [v for v in values if v is not None and not math.isnan(v)]
    return float(np.mean(kept)) if kept else math.nan


def _difference_scalars(kind, rows, bidirectional=default_of('bidirectional')) -> Dict[str, Any]:
    """Amplification of the configuration's aggregate, from the component means.

    It uses the measured combination, since a value reported as 0 would make
    the factor infinite. Repeats without a value are left out of every mean."""
    means = [_mean_with_value([r[term.key] for r in rows]) for term in kind.terms]
    result = _mean_with_value([r.get('mi_raw', r['mi']) for r in rows])
    scalars = {'amplification_factor': amplification_factor(means, result)}
    if bidirectional:
        back = [_mean_with_value([r[term.key] for r in rows]) for term in QUANTITIES[kind.reverse].terms]
        te_yx = _mean_with_value([r.get('te_yx_raw', r['te_yx']) for r in rows])
        scalars['amplification_factor_yx'] = amplification_factor(back, te_yx)
    return scalars


def _part(x, y, params, ctx, axis=None) -> Part:
    """The part of an estimate of the streams of a call: the plan of the call, and for transfer entropy with
    ``bidirectional`` the plan of the reverse direction (:func:`prepare_offsets`)."""
    return Part(pair_plan(x, y, params), params, axis or {}, ctx.get('reverse'))


def produce_estimates(mode, x, y, w, base_params, grid, *, ctx, to_bits, n_workers):
    """estimate, sweep, rigorous, conditional, interaction and transfer: the estimates of the mode's quantity for
    every configuration and repeat, plain or with the rigorous correction (:func:`estimates`)."""
    part = _part(x, y, base_params, ctx)
    produced = estimates([part], ctx['quantity'], grid, ctx, to_bits=to_bits, n_workers=n_workers)
    if ctx['quantity'] is QUANTITIES['transfer_entropy'] and ctx.get('rigorous') is None:
        # The histories that every term of transfer entropy trains on.
        for entry in produced['details'].values():
            entry['n_samples'] = kept_rows(len(part.plan), part.params)
    return produced


def quantity_of(call) -> QuantityKind:
    """The quantity of a call: the kind that it names, the quantity of its mode, or plain MI."""
    return call.quantity


def correction_of(call) -> Optional[Dict[str, Any]]:
    """The resolved settings of the rigorous correction when the call asks for it, or None. A call asks for it
    with a mode that extrapolates or with ``rigorous=True`` on the config of its quantity. The record of the
    call notes that it did."""
    if not (MODES[call.mode].extrapolates or call.rigorous):
        return None
    call.record['rigorous'] = True
    return _correction_settings(call)


# ---------------------------------------------------------------------------
# Lag: one estimate per lag
# ---------------------------------------------------------------------------

def _streams_of(x, y):
    """The data of the streams X and Y of a plan: the rows of a plan of rows built already, or the raw
    streams of a plan that its tasks window. ``x`` and ``y`` that are no plan come as they are."""
    if not isinstance(x, RowPlan):
        return x, y
    if x.route == 'rows':
        windows = x.rows()['windows']
        return windows['x'], windows.get('y')
    return x.streams['x'].data, (x.streams['y'].data if 'y' in x.streams else None)


def _plan_of(x, y, params) -> RowPlan:
    """The plan of the streams of a call: ``x`` itself when it is a plan, or the plan of the pair."""
    return x if isinstance(x, RowPlan) else pair_plan(x, y, params)


def produce_lag(mode, x, y, w, base_params, grid, *, ctx, to_bits, n_workers):
    """mode='lag': the estimate of the call's quantity at every lag of ``lag_range``, plain or with the rigorous
    correction, for every configuration and repeat (:func:`estimates`). X moves against the other streams
    (:func:`neural_mi.analysis.lag.lag_plans`)."""
    kind = ctx['quantity']
    parts = [Part(plan, with_model_labels({**base_params, 'lag': lag}, lag=lag), {'lag': lag})
             for lag, plan in lag_plans(_plan_of(x, y, base_params), base_params, ctx['lag_range'],
                                        bool(ctx.get('equalize_n')))]
    produced = estimates(parts, kind, grid, ctx, to_bits=to_bits, n_workers=n_workers)
    if ctx.get('rigorous') is None and len(kind.terms) == 1:
        produced['first_cols'] = ['n_windows_built']
    return produced


# ---------------------------------------------------------------------------
# Pairwise, dimensionality, precision
# ---------------------------------------------------------------------------

def produce_pairwise(mode, x, y, w, base_params, grid, *, ctx, to_bits, n_workers):
    """mode='pairwise': the estimate of the call's quantity for every channel pair, plain or with the rigorous
    correction, for every configuration and repeat (:func:`estimates`). A stream W stays whole in every pair.

    ``details[config_id]['mi_matrix']`` holds the mean over the repeats of each pair. Without Y the matrix of a
    quantity that does not depend on the order of its two signals is mirrored. A quantity that does, such as
    transfer entropy, is estimated from the channel with the smaller index to the other one and is not mirrored.
    """
    kind = ctx['quantity']
    x_data, y_data = _streams_of(x, y)
    plans, shape, cross = pair_plans(x_data, y_data, base_params, ctx.get('pairs'),
                                     w=x.streams.get('w') if isinstance(x, RowPlan) else None)
    parts = [Part(plan, with_model_labels(base_params, ch_x=i, ch_y=j), {'ch_x': i, 'ch_y': j})
             for i, j, plan in plans]
    produced = estimates(parts, kind, grid, ctx, to_bits=to_bits, n_workers=n_workers)
    names_x, names_y = ctx.get('channel_names_x'), ctx.get('channel_names_y')
    for cid, entry in produced['details'].items():
        matrix = np.zeros(shape)
        for i, j, _ in plans:
            values = [row['mi'] for row in produced['rows']
                      if row['config_id'] == cid and row['ch_x'] == i and row['ch_y'] == j and row['mi'] is not None]
            matrix[i, j] = float(np.mean(values)) if values else float('nan')
            if not cross and kind.reverse is None:
                matrix[j, i] = matrix[i, j]
        entry.update(mi_matrix=matrix, n_channels=shape if cross else shape[0])
        if cross:
            if names_x is not None:
                entry['variable_names_y'] = list(names_x)[:shape[0]]
            if names_y is not None:
                entry['variable_names_x'] = list(names_y)[:shape[1]]
        elif names_x is not None:
            entry['variable_names_x'] = list(names_x)[:shape[0]]
            entry['variable_names_y'] = list(names_x)[:shape[0]]
    if ctx.get('rigorous') is None and len(kind.terms) == 1:
        produced['first_cols'] = ['eval_size']
    return produced


def produce_dimensionality(x, y, base_params, grid, *, to_bits, n_workers, dim_kwargs, user_set_keys=None):
    """One curve of MI against embedding dimension per configuration.

    A repeat is one network: a restart at one embedding dimension of one split.
    Each ``dataframe`` row is one split and one embedding dimension, carrying
    the best restart (``mi_best``) and the curve (``mi_curve``), the running
    maximum of the best restarts over increasing dimension.
    """
    x, y = _streams_of(x, y)
    configs, _ = split_grid(grid)
    config_keys = [k for k in (grid or {}) if k != 'run_id']
    user_set = set(user_set_keys) if user_set_keys is not None else set(base_params)
    scale = NATS_TO_BITS if to_bits else 1.0
    rows, details = [], {}
    for cid, cfg in enumerate(configs):
        params = merge_grid_values(base_params, cfg)
        fits, info = run_dimensionality_analysis(x, params, y_data=y, n_workers=n_workers,
                                                 user_set_keys=user_set | set(cfg), **dim_kwargs)
        best = {s: _best(fits, s) for s in {f['split_id'] for f in fits}}
        curves = {s: _curve(b) for s, b in best.items()}
        entry = dict(info, plateau={s: v * scale for s, v in info['plateau'].items()})
        embeddings = {}
        for f in fits:
            s, k, r = f['split_id'], int(f['embedding_dim']), f['run_id']
            values = convert_record(network_values(f), to_bits)
            rows.append({'config_id': cid, **{c: cfg.get(c) for c in config_keys},
                         'split_id': s, 'embedding_dim': k, 'run_id': r,
                         'mi': 0.0 if f.get('all_mi_negative') else values.get('train_mi'), **values,
                         'mi_best': best[s][k] * scale, 'mi_curve': curves[s][k] * scale})
            found = embedding_values(f)
            if found:
                embeddings[(s, k, r)] = found
        if embeddings:
            entry['embeddings'] = embeddings
            at_bound = {}
            for s, k in info['dimension_at_most_per_split'].items():
                fits_at = [f for f in fits if f['split_id'] == s and int(f['embedding_dim']) == k]
                if fits_at:
                    top = max(fits_at, key=lambda f: f.get('train_mi') or -math.inf)
                    at_bound[s] = embeddings.get((s, k, top['run_id']))
            entry['embeddings_at_bound'] = at_bound
        details[cid] = entry
    rows.sort(key=lambda row: (row['config_id'], row['split_id'], row['embedding_dim'], row['run_id']))
    return _produced(rows, details, config_keys,
                     mean_cols=('test_mi', 'pr_eig', 'pr_singular'),
                     first_cols=('mi_best', 'mi_curve'))


def produce_precision(mode, x, y, w, base_params, grid, *, ctx, to_bits, n_workers):
    """One baseline network for each configuration of the grid, evaluated at every tau."""
    configs, _ = split_grid(grid)
    config_keys = [k for k in (grid or {}) if k != 'run_id']
    rows, details = [], {}
    for cid, cfg in enumerate(configs):
        params = with_model_labels(merge_grid_values(base_params, cfg), **cfg)
        out = run_precision_analysis(x, y, params, **(ctx.get('precision_kwargs') or {}))
        rows.extend(_precision_rows(out, cid, {k: cfg.get(k) for k in config_keys}, to_bits))
        details[cid] = _precision_details(out, to_bits)
    return _produced(rows, details, config_keys, mean_cols=())


def _precision_rows(out, cid, values, to_bits) -> List[Dict[str, Any]]:
    """The rows of one baseline network: its MI at every tau and noise sample."""
    rows = []
    for record in out['samples']:
        value = convert_record({'mi': record['mi']}, to_bits)['mi']
        row = {'config_id': cid, **values, 'tau': record['tau'], 'mi': value}
        # Past the point where the curve crosses zero the frozen critic's bound
        # has broken. Those values are reported as 0, measured ones kept, and
        # precision.py's warning says so. The threshold is read off the
        # measured curve, and a crossing of a positive threshold is the same
        # either way.
        _floor_at_zero(row, 'mi')
        if 'noise_sample' in record:
            row['noise_sample'] = record['noise_sample']
        rows.append(row)
    return rows


def _precision_details(out, to_bits) -> Dict[str, Any]:
    """The details of one baseline network: its MI and its thresholds, in the reported units."""
    info = dict(out['details'])
    scale = NATS_TO_BITS if to_bits else 1.0
    for key in ('baseline_mi', 'threshold_value'):
        if info.get(key) is not None:
            info[key] = info[key] * scale
    for entry in (info.get('precision_thresholds') or {}).values():
        if entry.get('threshold_value') is not None:
            entry['threshold_value'] = entry['threshold_value'] * scale
    return info


# ---------------------------------------------------------------------------
# Each mode's own settings for its producer (its ctx), prepared from the call
# (run._run_flat builds ``call``). A mode that builds its own rows from the
# series puts them in call.x_run, call.y_run and call.w_run.
# ---------------------------------------------------------------------------

# The settings a mode's config gives run(), each with its type, bounds and default.
_WORKERS = {'n_workers': {'type': int, 'default': 1}}
# The fit of a rigorous ladder, in mode='rigorous' and in a difference quantity run with rigorous=True.
_FIT = {name: schema for name, schema in RIGOROUS_SETTINGS.items() if name not in ('gamma_range', 'temporal_chunking')}
_DIFFERENCE_SETTINGS = {**_WORKERS, 'rigorous': {'type': bool, 'default': False},
                        'gamma_range': RIGOROUS_SETTINGS['gamma_range'], **_FIT}


def _correction_settings(call) -> Dict[str, Any]:
    """The resolved settings of the rigorous correction of a call (defaults.rigorous_settings)."""
    return rigorous_settings({**call.analysis_kwargs, 'curvature_t_threshold': call.curvature_t_threshold,
                              'min_gamma_points': call.min_gamma_points, 'confidence_level': call.confidence_level})


def _prepare_lag(call) -> Dict[str, Any]:
    # `lag_range` reaches here already unpacked from Lag(...) by run(); the
    # analysis_kwargs fallback covers direct _run_flat callers.
    lag_range = call.lag_range if call.lag_range is not None else call.analysis_kwargs.get('lag_range')
    if lag_range is None:
        raise ValueError(
            "`lag_range` must be provided for mode='lag'. Pass it in the per-mode "
            "config: nmi.run(..., mode='lag', lag=Lag(lag_range=range(-10, 11)))."
        )
    call.record['lag_range'] = list(lag_range)
    return {'lag_range': lag_range, 'equalize_n': call.analysis_kwargs.get('equalize_n', False)}


def _prepare_precision(call) -> Dict[str, Any]:
    if call.tau_grid is None:
        raise ValueError("`tau_grid` must be provided for mode='precision'.")
    call.record['tau_grid'] = list(call.tau_grid)
    return {'precision_kwargs': mode_settings('precision', dict(
        tau_grid=call.tau_grid, corrupt_target=call.corrupt_target, corruption_method=call.corruption_method,
        n_noise_samples=call.n_noise_samples, threshold_ratio=call.threshold_ratio))}


def _prepare_dimensionality(call) -> Dict[str, Any]:
    return {'dim_kwargs': mode_settings('dimensionality', call.analysis_kwargs), 'user_set_keys': call.user_set_keys}


def _prepare_pairwise(call) -> Dict[str, Any]:
    call.y_run = call.y_run if call.y_data is not None else None
    return {'pairs': call.analysis_kwargs.get('pairs'), 'channel_names_x': call.channel_names_x,
            'channel_names_y': call.channel_names_y}


def _series_of(data, name: str, where: str):
    """One stream as a ``(T, C)`` series, or a one-dimensional one: the form that rows by offset are built
    from. A ``(T, C, 1)`` array counts as ``(T, C)``."""
    tensor = _as_tensor(data)
    if tensor.ndim == 3 and tensor.shape[-1] == 1:
        tensor = tensor.reshape(tensor.shape[0], tensor.shape[1])
    if tensor.ndim not in (1, 2):
        raise ValueError(
            f"{where} builds its rows from (T, n_channels) series, and {name}_data has "
            f"shape {tuple(tensor.shape)}. Pass the series unwindowed, or put spike times and "
            f"streams on separate clocks onto one grid with processing=. Rows built elsewhere "
            f"go to nmi.run()."
        )
    return tensor


def prepare_offsets(call) -> Dict[str, Any]:
    """The second case of the plan of a call: a quantity defined by time offsets builds its rows by offset from
    the series of its streams (:func:`neural_mi.analysis.estimate.offsets_plan`).

    With a processor, every stream goes onto one grid of rows one step wide that tile time
    (:func:`neural_mi.data.offsets.one_step_series`). Each stream is read with its own processor, and Y and W
    read with X's when they have none. Without one, each stream is a regularly sampled series already,
    ``(T, n_channels)`` or one-dimensional. ``Preprocessing(...)`` and the check of the streams act on the series
    (:func:`neural_mi.data.streams.prepare`). A rate quantity (``preprocessing.RATE_QUANTITIES``) takes no time
    transform. The plan of the rows becomes ``call.x_run``, and the data check counts its rows. With
    ``bidirectional`` the plan of the reverse direction of transfer entropy is ``ctx['reverse']``. A kind of
    several terms whose offsets have no conditioning group at these windows is one MI estimate, and its
    declaration says what it computes then.
    """
    kind, parameters = call.quantity, call.quantity_parameters
    where = f"mode='{call.mode}'" if MODES[call.mode].quantity is kind else f"{kind.name}()"
    streams = call.streams
    processors = {name: call.processor_of.get(name) for name in streams}
    if any(processor is not None for processor in processors.values()):
        series = one_step_series(OrderedDict(
            (name, dict(data=data, time=call.times.get(name), processor_type=processors[name],
                        processor_params=call.processor_params.get(name))) for name, data in streams.items()), where)
    else:
        series = OrderedDict((name, _series_of(data, name, where)) for name, data in streams.items())
    kinds = {name: stream_kind_of(processors[name], call.processor_params.get(name)) for name in series}
    params = call.base_params
    reaches = encoders_scale(setting(params, 'input_scaling'), params.get('custom_critic'))
    series = prepare(series, processors, call.preprocessing, quantity=where, rate=kind.name in RATE_QUANTITIES,
                     encoder_scales={name: reaches and stream_scaling(setting(params, 'input_scaling'), kinds[name])
                                     is not None for name in series})
    # The rows are built here, so the training tasks read them as given.
    params['processor_type_x'] = None
    params['processor_type_y'] = None
    ctx = {'bidirectional': bool(parameters.get('bidirectional'))}
    spec = offsets_of(kind, parameters, 'w' in series)
    if len(kind.terms) > 1 and not spec.get('C'):
        # Nothing to condition on: one MI estimate of the two groups.
        if kind.unconditioned is not None:
            name, computes = kind.unconditioned
            warnings.warn(f"At {name}=0, {kind.name}() has nothing to condition on and computes {computes}, with "
                          f"one network instead of a difference of two.", UserWarning, stacklevel=user_stacklevel())
        ctx['quantity'] = QUANTITIES['mi']
    plan, built = offsets_plan(series, kind, parameters, params, kinds)
    params.update(built)
    if ctx['bidirectional']:
        ctx['reverse'] = offsets_plan(series, QUANTITIES[kind.reverse], parameters, params, kinds)[0]
    rows = plan.rows()
    n_rows = kept_rows(len(plan), params)
    logger.info(f"{kind.label}: {n_rows} valid samples.")
    data_check._warn_small_sample(n_rows, 'samples', params, call.mode, rows=dict(rows['windows']),
                                  processors=processors, sweep_grid=call.sweep_grid,
                                  encoder_scales=_encoders_scale(params, processors))
    call.x_run, call.y_run, call.w_run = plan, None, None
    return ctx


# ---------------------------------------------------------------------------
# The modes, each declared once
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Mode:
    """Everything the library knows about a mode, declared once.

    run(), the grid and data checks, the results and the reference pages read
    these fields. What a mode accepts is the row of its analysis in
    :data:`ANALYSES`. Adding a mode takes a config class, a producer and one
    entry in :data:`MODES`.
    """
    # Runs the mode: (mode, x, y, w, base_params, grid, *, ctx, to_bits, n_workers).
    produce: Callable[..., Dict[str, Any]]
    # Its config class, or None for a mode that takes no config of its own.
    config: Optional[type] = None
    # The settings its config gives run(), each with its type, bounds and default.
    settings: Mapping[str, Dict[str, Any]] = field(default_factory=lambda: dict(_WORKERS))
    # The axis its producer adds within each configuration (result.params['axis_keys']).
    axis: Tuple[str, ...] = ()
    # Its analysis, whose row of ANALYSES says what it accepts.
    analysis: str = 'estimate'
    # The grid keys it sets itself, and the setting it takes each from.
    sets_itself: Mapping[str, str] = field(default_factory=dict)
    # It reads a third stream, W.
    reads_w: bool = False
    # The quantity it estimates when that is not plain MI: its terms, its names and the title of its
    # figure (neural_mi/analysis/quantity.py).
    quantity: Optional[QuantityKind] = None
    # It windows inside each training task.
    windows_in_task: bool = False
    # It reads a trained critic, which a nonparametric estimator does not train.
    reads_critic: bool = False
    # It reads the critic's embedding of each side.
    reads_embeddings: bool = False
    # Its critic when the caller names none.
    critic: Optional[str] = None
    # The settings it sets itself when the caller left them unset: (params, user_set, has_y) -> settings.
    overrides: Optional[Callable[[Dict[str, Any], set, bool], Dict[str, Any]]] = None
    # Prepares its own settings for its producer (its ctx) from the call, which run._run_flat builds.
    prepare: Optional[Callable[[Any], Dict[str, Any]]] = None
    # Checks its own settings (validation.ParameterValidator).
    check: Optional[Callable[[Any], None]] = None
    # Its result is an extrapolation.
    extrapolates: bool = False
    # Its configurations are ranked by their held-out MI (Results.best).
    ranks: bool = False
    # The names of its figure of one configuration and of the figure in which compare() overlays results
    # (visualize/figures.py, FIGURES and OVERLAYS), and of the lines that summary() adds (results.py, SUMMARIES).
    # Every result carries them in its view (view_of).
    figure: Optional[str] = None
    summary: Optional[str] = None
    overlay: Optional[str] = None
    # It draws a figure of its own rather than into given axes.
    own_figure: bool = False
    # Its figure is per configuration, never a curve over the swept keys.
    draws_per_config: bool = False
    # Its axis is drawn like a swept key.
    groups_by_axis: bool = False
    # Each value of its axis is a network of its own. Precision's tau is one network evaluated many times.
    axis_is_networks: bool = False


def _dimensionality(mode, x, y, w, base_params, grid, *, ctx, to_bits, n_workers):
    return produce_dimensionality(x, y, base_params, grid, to_bits=to_bits, n_workers=n_workers,
                                  dim_kwargs=ctx.get('dim_kwargs'), user_set_keys=ctx.get('user_set_keys'))


_TERMS_HOLD_NO_EMBEDDINGS = ("every repeat trains one network per term of the quantity, and no one "
                             "network's embeddings describe it")

MODES: Dict[str, Mode] = {
    'estimate': Mode(produce_estimates, figure='training', overlay='training'),
    'sweep': Mode(produce_estimates, ranks=True, figure='training', summary='sweep'),
    'rigorous': Mode(produce_estimates, config=Rigorous,
                     settings={**_WORKERS, **RIGOROUS_SETTINGS},
                     check=check_rigorous_settings, extrapolates=True, figure='extrapolation',
                     overlay='extrapolations'),
    'lag': Mode(produce_lag, config=Lag, analysis='lag', axis=('lag',),
                settings={**_WORKERS, 'lag_range': {'type': (range, list, np.ndarray), 'required': True},
                          'equalize_n': {'type': bool, 'default': False}}, sets_itself={'lag': "Lag(lag_range=...)"},
                windows_in_task=True,
                prepare=_prepare_lag, check=check_lag_settings, figure='axis_curve', groups_by_axis=True,
                axis_is_networks=True),
    'precision': Mode(produce_precision, config=Precision, analysis='precision', axis=('tau',),
                      settings={**_WORKERS, 'tau_grid': {'type': list, 'required': True},
                                # corrupt_target: 'x' corrupts only X, 'y' only Y, 'both' corrupts both
                                # simultaneously (useful for measuring shared spike-timing precision).
                                'corrupt_target': {'type': str, 'default': 'x'},
                                'corruption_method': {'type': str, 'default': 'rounding'},
                                'n_noise_samples': {'type': int, 'default': 50},
                                'threshold_ratio': {'type': (float, list, tuple), 'default': 0.9}},
                      reads_critic=True, prepare=_prepare_precision, check=check_precision_settings,
                      figure='precision', summary='precision', draws_per_config=True),
    'conditional': Mode(produce_estimates, config=Conditional, settings=_DIFFERENCE_SETTINGS, reads_w=True, quantity=QUANTITIES['conditional'],
                        figure='components'),
    'interaction': Mode(produce_estimates, config=Interaction, settings=_DIFFERENCE_SETTINGS, reads_w=True, quantity=QUANTITIES['interaction'],
                        figure='components'),
    'transfer': Mode(produce_estimates, config=Transfer, settings=_DIFFERENCE_SETTINGS,
                     reads_w=True, quantity=QUANTITIES['transfer_entropy'],
                     figure='directions', summary='directions'),
    'pairwise': Mode(produce_pairwise, config=Pairwise, analysis='pairwise', axis=('ch_x', 'ch_y'),
                     settings={**_WORKERS, 'pairs': {'type': (list, type(None)), 'default': None}}, prepare=_prepare_pairwise,
                     figure='matrix', summary='matrix', own_figure=True, draws_per_config=True,
                     axis_is_networks=True),
    'dimensionality': Mode(_dimensionality, config=Dimensionality, analysis='dimensionality',
                           axis=('split_id', 'embedding_dim'),
                           settings={
                               **_WORKERS,
                               # The embedding dimensions to fit. None chooses them from the reference fit.
                               'embedding_dims': {'type': (list, tuple, range, type(None)), 'default': None},
                               'n_restarts': {'type': int, 'min': 1, 'default': 4},
                               'saturation_ratio': {'type': float, 'min': 0.0, 'default': 0.95},
                               # None is 64, refitted larger when its participation ratio comes close to that.
                               'reference_dim': {'type': (int, type(None)), 'min': 2, 'default': None},
                               # 'random', 'spatial', 'temporal', 'index', 'horizontal', 'vertical',
                               # 'row_interleaved', 'col_interleaved', 'diagonal' or 'antidiagonal'.
                               'split_method': {'type': str, 'default': 'random'},
                               # Random channel splits of X, no two alike; the other split methods give one.
                               'n_splits': {'type': (int, type(None)), 'min': 1, 'default': None},
                               # With split_method='temporal'.
                               'lag': {'type': int, 'default': 1},
                               # With split_method='index': the channels of X. Y is the rest.
                               'channel_indices_x': {'type': (list, type(None)), 'default': None},
                               # Warn when the reference fit's MI is this close to its evaluation ceiling.
                               'ceiling_mi_fraction': {'type': float, 'default': 0.85},
                               # The default grid reaches grid_reach times the reference fit's
                               # participation ratio: every value up to grid_small or grid_medium,
                               # or grid_points values on a log scale beyond.
                               'grid_reach': {'type': float, 'min': 1.0, 'default': 2.0},
                               'grid_small': {'type': int, 'min': 1, 'default': 10},
                               'grid_medium': {'type': int, 'min': 1, 'default': 20},
                               'grid_points': {'type': int, 'min': 2, 'default': 10},
                               # The reference is refitted at refit_reach times the ratio when
                               # grid_reach times it reaches reference_fill of its dimension. The
                               # product of refit_reach and reference_fill must exceed grid_reach.
                               'reference_fill': {'type': float, 'min': 0.0, 'default': 0.75},
                               'refit_reach': {'type': float, 'min': 1.0, 'default': 4.0},
                               # Each split's default grid stops after this many consecutive values at
                               # the threshold, and fewer values that confirm a dimension warn.
                               'confirm_steps': {'type': int, 'min': 1, 'default': 3},
                               # Warn when restarts below the reported dimension differ by more than
                               # this share of the plateau, and when the reference networks' held-out
                               # MI lies this share below their training MI.
                               'restart_spread': {'type': float, 'min': 0.0, 'default': 0.1},
                               'held_out_gap': {'type': float, 'min': 0.0, 'default': 0.1},
                           },
                           sets_itself={'embedding_dim': "Dimensionality(embedding_dims=...)"},
                           reads_critic=True, reads_embeddings=True, critic='hybrid',
                           overrides=dimensionality_defaults, prepare=_prepare_dimensionality,
                           check=check_dimensionality_settings, figure='dimensionality',
                           summary='dimensionality', own_figure=True, draws_per_config=True,
                           axis_is_networks=True),
}




def mode_settings(mode: str, given: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Every setting of ``mode`` (``Mode.settings``) but the number of workers: the value in ``given`` that is
    not None, or else its default (:func:`neural_mi.defaults.resolved`). The analysis function of the mode
    receives them all."""
    return {name: value for name, value in resolved(MODES[mode].settings, given).items() if name != 'n_workers'}


def view_of(mode: str, kind: Optional[QuantityKind] = None, rigorous: Optional[bool] = None) -> Dict[str, Any]:
    """How a result of ``mode`` shows itself. :func:`neural_mi.analysis.assemble.build_results` writes it on the
    result as ``Results.view``.

    The view names the figure of one configuration, the summary and the overlay (``Mode``). It gives the name,
    the symbol and the title of the quantity, the keys and labels of the terms that the figure and the summary
    show beside it, the keys of the axis and the flags of the figure. ``kind`` is the quantity that the call
    estimated (the quantity of the mode, or plain MI, when it is None). A call with ``rigorous`` extrapolates
    every value. The figure of a single estimate is then its ladder. A result needs nothing else to draw and
    summarise itself, so a result loaded from a file draws without this registry.
    """
    spec = MODES[mode]
    kind = kind or spec.quantity or QUANTITIES['mi']
    extrapolates = spec.extrapolates or bool(rigorous)
    return {
        'figure': 'extrapolation' if extrapolates and not spec.axis else spec.figure,
        'summary': spec.summary,
        'overlay': spec.overlay,
        'quantity': {'name': kind.name, 'symbol': kind.symbol, 'title': kind.title},
        'terms': [[key, label] for key, label in kind.components],
        'axis': list(spec.axis),
        'signed': kind.signed,
        'extrapolates': extrapolates,
        'ranks': spec.ranks,
        'own_figure': spec.own_figure,
        'draws_per_config': spec.draws_per_config,
        'groups_by_axis': spec.groups_by_axis,
        'axis_is_networks': spec.axis_is_networks,
    }


# ---------------------------------------------------------------------------
# What each analysis accepts
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Accepts:
    """What an analysis accepts. A field is True when the analysis accepts the request. Otherwise it holds the
    reason why the analysis cannot give it, which the refusal quotes (:func:`refuse`)."""
    # A quantity of several terms, such as conditional MI.
    several_terms: Union[bool, str] = True
    # A grid of configurations.
    grid: Union[bool, str] = True
    # Repeats, the values of run_id in the grid.
    repeats: Union[bool, str] = True
    # The rigorous correction.
    rigorous: Union[bool, str] = True
    # The permutation test.
    permutation: Union[bool, str] = True
    # Returned embeddings.
    embeddings: Union[bool, str] = True
    # A call without Y.
    without_y: Union[bool, str] = 'it estimates the dependence between X and Y'
    # Custom split indices, which address the rows that the call passed.
    custom_split: Union[bool, str] = True


_NO_LADDER = 'no ladder is defined for its curve'
_NO_NULL = 'its curve has no null distribution'

# What each analysis accepts. USING.md shows the table, and tests/test_mode_registry.py checks it.
ANALYSES: Dict[str, Accepts] = {
    'estimate': Accepts(),
    'lag': Accepts(custom_split='it trains on copies of the data shifted by each lag'),
    'pairwise': Accepts(without_y=True),
    'dimensionality': Accepts(several_terms='it reads the embeddings of one critic', rigorous=_NO_LADDER,
                              permutation=_NO_NULL, without_y=True,
                              repeats='its restarts are its repeats (Dimensionality(n_restarts=...))'),
    'precision': Accepts(several_terms='it evaluates one frozen critic', rigorous=_NO_LADDER, permutation=_NO_NULL,
                         repeats=('it trains one baseline network for each configuration, and its noise samples '
                                  '(Precision(n_noise_samples=...)) give the spread of its curve'),
                         embeddings=('it trains one baseline network and reports how its MI degrades, so there is '
                                     'no repeat whose embeddings the result could hold')),
}


def refusal(mode: str, request: str, *, several_terms: bool = False, rigorous: Optional[bool] = None,
            by_offsets: Optional[bool] = None) -> Optional[str]:
    """The reason why ``mode`` cannot give ``request``, a field of :class:`Accepts`, or None when it can.

    The row of the mode's analysis in :data:`ANALYSES` decides first. A quantity of several terms and the rigorous
    correction then refuse returned embeddings in every analysis, because no one network describes the result. The
    rigorous correction and rows that the quantity builds by time offsets (``by_offsets``) also refuse custom split
    indices, because the networks train on rows other than the ones passed.
    """
    reason = getattr(ANALYSES[MODES[mode].analysis], request)
    if reason is not True:
        return reason
    if request == 'embeddings' and several_terms:
        return _TERMS_HOLD_NO_EMBEDDINGS
    if request == 'embeddings' and rigorous:
        return 'every repeat trains a network on each chunk of the gamma ladder'
    if request == 'custom_split' and rigorous:
        return 'it trains on chunks of the data with the rigorous correction'
    if request == 'custom_split' and by_offsets:
        return 'it trains on rows built by time offsets from the data'
    return None


def networks_of(mode: str, grid, settings: Mapping[str, Any], *, n_pairs: int = 1,
                n_permutations: int = 0) -> Tuple[int, bool]:
    """How many networks a call trains, and whether that number is exact.

    The number multiplies the configurations and repeats of ``grid``, the lags or pairs of the analysis, the terms
    of the quantity, the two directions of transfer entropy (``bidirectional``), the rungs of the gamma ladder
    (``rigorous``) and the runs of a permutation test. ``settings`` holds the settings of the call's analysis
    and of its correction. The dimensionality analysis trains ``n_restarts`` networks at its reference dimension
    and at every value of ``embedding_dims`` of every split. Without ``embedding_dims`` it chooses its grid from
    the reference fit, so the number is then a lower bound.
    """
    spec = MODES[mode]
    kind = spec.quantity or QUANTITIES['mi']
    configs, run_ids = split_grid(grid)
    exact = True
    if spec.analysis == 'dimensionality':
        dims = settings.get('embedding_dims')
        restarts = settings.get('n_restarts') or spec.settings['n_restarts']['default']
        per_estimate = restarts * (1 + (len(dims) if dims is not None else 0)) * (settings.get('n_splits') or 1)
        exact, estimates_of_a_repeat = dims is not None, 1
    else:
        per_estimate = len(kind.terms) * (2 if settings.get('bidirectional') else 1)
        if settings.get('rigorous') or spec.extrapolates:
            per_estimate *= sum(rigorous_settings({k: v for k, v in settings.items() if k in RIGOROUS_SETTINGS})
                                ['gamma_range'])
        lags = settings.get('lag_range')
        estimates_of_a_repeat = {'lag': len(lags) if lags is not None else 0, 'pairwise': n_pairs}.get(spec.analysis, 1)
    return len(configs) * len(run_ids) * estimates_of_a_repeat * per_estimate * (1 + n_permutations), exact


def refuse(mode: str, request: str, asked: str, advice: str = '', **context) -> None:
    """Raise when ``mode`` cannot give ``request`` (:func:`refusal`). ``asked`` names what the call asked for, and
    ``advice`` says what to do instead."""
    reason = refusal(mode, request, **context)
    if reason is not None:
        raise ValueError(f"{asked} is not available for mode='{mode}', because {reason}." + (f" {advice}" if advice else ''))


def produce(mode, x, y, w, base_params, grid, *, ctx, to_bits, n_workers):
    """Run `mode`'s producer. The observed call and every permutation trial come
    through here with the same arguments, except that a trial's `x` is moved in
    time (see :mod:`neural_mi.analysis.permutation`).

    `ctx` carries the mode's own settings (``lag_range``, the rigorous fit
    settings, ``history_window``, ...), prepared once by :func:`neural_mi.run`.
    """
    spec = MODES[mode]
    produced = spec.produce(mode, x, y, w, base_params, grid, ctx=ctx, to_bits=to_bits, n_workers=n_workers)
    return {**produced, 'axis_keys': list(spec.axis)}
