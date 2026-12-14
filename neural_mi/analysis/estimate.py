# neural_mi/analysis/estimate.py
"""The estimates of a quantity: its tasks, its rows and its producer.

A quantity is estimated from the terms of its kind (neural_mi/analysis/quantity.py). :func:`estimate_terms`
trains every term on the rows of one row plan, once for every point of a grid, and returns the task results of
each term. All the tasks go to the runner in one list, so the workers serve the terms and the points together.
Every term of a repeat shares the role and the seed of its repeat (neural_mi/seeds.py), so the order in which the
tasks train changes no number.

:func:`estimates` makes the estimates that an analysis asks for, plain or as the fits of gamma ladders
(neural_mi/analysis/ladder.py), and :func:`produce_estimates` is the producer of a single estimate.
:func:`prepare_offsets` builds the rows of a quantity defined by time offsets. :func:`report_combination` gives the
log line and the warnings of a combined quantity.
"""
import inspect
import math
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from neural_mi.analysis.assemble import convert_record, network_values, single_network_rows
from neural_mi.analysis.grid import _product, config_lookup, grid_settings, merge_grid_values, split_grid
from neural_mi.analysis.ladder import fit_ladders, ladder_tables, ladder_tasks, refuse_valueless, rungs_left_out
from neural_mi.analysis.quantity import (QUANTITIES, QuantityKind, error_amplification, combine_results,
                                         directionality_index, rung, warn_combination)
from neural_mi.analysis.runner import run_tasks
from neural_mi.data.check import _spike_population_extent
from neural_mi.data.arrays import _as_tensor, _ensure_cpu
from neural_mi.data.plan import RowPlan, Stream, TermRows, drop_note, report_dropped, resolve_stream
from neural_mi.data.offsets import one_step_series, plan_by_offsets, spec_geometry
from neural_mi.data.grid import samples_in
from neural_mi.data.grid import resolve_step_size
from neural_mi.data.shifters import safe_n_windows
from neural_mi.data.processors import stream_kind_of, stream_scaling
from neural_mi.data.rows import PHASES_KEY, Roles, kept_rows, record_rows, row_geometry
from neural_mi.data.streams import missing_after, prepare
from neural_mi.defaults import norm_layer_of, setting
from neural_mi.estimators import trains_network
from neural_mi.messages import logger, user_stacklevel
from neural_mi.models.factory import _encoders_scale, encoders_scale
from neural_mi.transforms import RATE_QUANTITIES
from neural_mi.models.io import with_model_labels
from neural_mi.analysis.task import Task, make_task
from neural_mi.training.split import held_out_rows, too_few_held_out
from neural_mi.units import NATS_TO_BITS, mi_report_units


def pair_plan(x, y, params: Dict[str, Any]) -> RowPlan:
    """The plan of the pair that a producer receives: a plan as it is, raw streams that each task windows
    with the processors in ``params``, or rows built already, of which a task keeps one in every phase
    when a stride thins them and they shift (``_row_phases``)."""
    if isinstance(x, RowPlan):
        return x
    if params.get('processor_type_x') is not None and getattr(x, 'ndim', None) != 3:
        # The settings of a call carry Y's processor and settings as the call resolved them
        # (data.plan.resolve_streams).
        streams = OrderedDict(x=resolve_stream(x, params.get('x_time'), params['processor_type_x'],
                                               params.get('processor_params_x')))
        if y is not None:
            streams['y'] = resolve_stream(y, params.get('y_time'), params.get('processor_type_y'),
                                          params.get('processor_params_y'))
        return RowPlan(streams, shift=setting(params, 'use_random_window_offset'))
    streams = OrderedDict(x=Stream(x))
    if y is not None:
        streams['y'] = Stream(y)
    return RowPlan(streams, phases=int(params.get(PHASES_KEY) or 1), row_geometry=row_geometry(params))


def offsets_of(kind: QuantityKind, parameters: Dict[str, Any], with_w: bool = False) -> Dict[str, Any]:
    """The offsets of ``kind`` at the windows of ``parameters``, as a spec for
    :func:`neural_mi.data.offsets.plan_by_offsets`. A kind whose offsets take a conditioning stream (transfer
    entropy) conditions on W when ``with_w`` says that the call gives one."""
    windows = {name: value for name, value in parameters.items() if name not in ('stride', 'both_directions')}
    if 'conditioned_on_w' in inspect.signature(kind.offsets).parameters:
        windows['conditioned_on_w'] = with_w
    return kind.offsets(**windows)


def offsets_plan(series: Dict[str, Any], kind: QuantityKind, parameters: Dict[str, Any], params: Dict[str, Any],
                 kinds: Optional[Dict[str, str]] = None, missing=None,
                 reach: int = 0) -> Tuple[RowPlan, Dict[str, Any]]:
    """The plan of the rows that ``kind`` defines by time offsets on the ``series`` of its streams, and the
    parameters that its tasks read: the second case of the plan of a call, beside :func:`pair_plan`.

    The rows come from the one builder of rows by offset (:func:`neural_mi.data.offsets.plan_by_offsets`) with
    the offsets of the kind (:func:`offsets_of`) and the stride of ``parameters``. ``kinds`` gives the kind of the
    rows of each series. The parameters record the geometry of the rows. Rows that a stride thins and that shift
    under ``use_random_window_offset`` are built at every step. Each task keeps one of them in every ``stride`` at a phase
    drawn each epoch, and the parameters then record these phases as well. ``missing`` marks the rows of
    the series without a sample of their own (:class:`neural_mi.data.offsets.MissingRows`), and a row of the
    quantity that reads one of them is dropped. ``reach`` is the number of rows that an interpolation reads beyond
    a row, and the geometry of the rows counts them.
    """
    stride = int(parameters.get('stride') or 1)
    params = dict(params)
    shift = bool(params.get('use_random_window_offset'))
    spec = offsets_of(kind, parameters, 'w' in series)
    plan = plan_by_offsets(series, spec, stride, shift, kinds, missing=missing, reach=reach)
    record_rows(params, spec_geometry(spec, stride, reach))
    if stride > 1 and shift:
        params[PHASES_KEY] = stride
    return plan, params


def grid_tasks(rows, params: Dict[str, Any], grid: Optional[Dict[str, List]] = None, *,
               term: bool = False) -> List[Task]:
    """One training task (:class:`neural_mi.analysis.task.Task`) on ``rows`` for each point of ``grid``, with the
    point's settings. ``term`` marks the term of a quantity of several terms.

    The seeds of a task come from its repeat (``repeat_id``) and its role (neural_mi/seeds.py). Its place in the
    grid plays no part.
    """
    tasks = []
    for point in _product(grid or {}):
        # Each network saved from a grid is named by its grid values.
        task_params = with_model_labels(merge_grid_values(params, point), **point)
        # Tensors must be on CPU before crossing the process boundary.
        tasks.append(make_task(_ensure_cpu(rows), task_params, term=term))
    logger.debug(f"Created {len(tasks)} tasks for the sweep.")
    return tasks


def term_tasks(plan: RowPlan, kind: QuantityKind, params: Dict[str, Any],
               grid: Optional[Dict[str, List]] = None) -> Tuple[List[tuple], List[int]]:
    """The tasks of every term of ``kind`` on the rows of ``plan``, for every point of ``grid``, and the number of
    tasks of each term.

    Each term reads its streams of the plan (``TermRows``). The network of a term of a quantity of several terms
    is labelled with the term (``component``) and marked as such a term, so that a pair on its X side gets one
    encoder for each part.
    """
    several = len(kind.terms) > 1
    tasks, sizes = [], []
    for term in kind.terms:
        term_params = with_model_labels(params, term=term.key) if several else dict(params)
        found = grid_tasks(TermRows(plan, Roles(x=term.x, y=term.y)), term_params, grid, term=several)
        tasks.extend(found)
        sizes.append(len(found))
    return tasks, sizes


def results_by_term(kind: QuantityKind, results: List[Dict[str, Any]],
                    sizes: List[int]) -> Dict[str, List[Dict[str, Any]]]:
    """The task results of :func:`term_tasks` by term key, in the order of the grid. A term of a quantity of
    several terms that failed in every repeat is refused, because the quantity then has no value."""
    by_term, start = {}, 0
    for term, size in zip(kind.terms, sizes):
        by_term[term.key] = results[start:start + size]
        start += size
        if len(kind.terms) > 1 and not any('train_mi' in r for r in by_term[term.key]):
            raise RuntimeError(f"{kind.label}: all I({term.label}) runs failed, no valid train_mi values.")
    return by_term


def estimate_terms(plan: RowPlan, quantity, params: Dict[str, Any], grid: Optional[Dict[str, List]] = None,
                   n_workers: Optional[int] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Train every term of ``quantity`` on the rows of ``plan``, for every point of ``grid``.
    Return the task results by term key, in the order of the grid (:func:`term_tasks`, :func:`results_by_term`).

    ``quantity`` is a kind of ``QUANTITIES`` or its name.
    """
    kind = quantity if isinstance(quantity, QuantityKind) else QUANTITIES[quantity]
    tasks, sizes = term_tasks(plan, kind, params, grid)
    if len(kind.terms) > 1:
        logger.info(f"{kind.label}: estimating " + ", ".join(f"I({term.label})" for term in kind.terms) + "...")
    results = run_tasks(tasks, n_workers=n_workers, desc=kind.label, show_progress=setting(params, 'show_progress'))
    return results_by_term(kind, results, sizes)


def report_combination(kind: QuantityKind, combined: Dict[str, Any], params: Dict[str, Any],
                       raw_key: str = 'estimate_raw') -> None:
    """Log the terms of a combined quantity (:func:`combine_terms`) and warn when the combination cannot be read
    as it stands (:func:`warn_combination`). ``raw_key`` is where the caller keeps the measured value."""
    means, value = combined['means'], combined['value']
    amp = error_amplification([means[term.key] for term in kind.terms], value)
    # The values are nats internally and the frame is converted downstream, so the message quotes them in the
    # units that the caller reads.
    scale, units = mi_report_units(params)
    logger.info(f"{kind.label}: " + ", ".join(f"I({term.label})={means[term.key] * scale:.4f}" for term in kind.terms)
                + f", {kind.symbol or 'difference'}={value * scale:.4f} {units}, amplification factor={amp:.1f}x.")
    if not math.isnan(value):
        joint = kind.joint_term
        warn_combination(kind.label, value, (joint.label, means[joint.key], joint.key),
                         [(term.label, means[term.key], term.key) for term in kind.terms if term is not joint],
                         params, signed=kind.signed, raw_key=raw_key)


# ---------------------------------------------------------------------------
# The estimates of a quantity, plain or with the rigorous correction, and the rows of a quantity defined by time offsets
# ---------------------------------------------------------------------------

# Repeat-level fit values a rigorous extrapolation reports.
_FIT_KEYS = (
    'estimate_error', 'estimate_prediction_error', 'slope', 'is_reliable', 'is_linear',
    'has_enough_fit_points', 'curvature_coefficient', 'curvature_se', 'curvature_t',
    'curvature_slope', 'has_large_residual', 'has_high_leverage', 'r_squared',
    'max_residual', 'leverage', 'n_chunks_used', 'chunk_method',
    'n_tasks', 'saturated_gammas', 'n_zero_chunks', 'n_unresolved_chunks',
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
              first_cols=(), row_scalars=None, counted=None) -> Dict[str, Any]:
    """A producer's rows and how to aggregate them. The axis they run along within each configuration is
    the mode's own, declared in MODES, which produce() adds. ``counted`` names the columns whose repeats
    without a value are counted under a key of their own (:func:`neural_mi.analysis.assemble.aggregate`)."""
    return dict(rows=rows, details=details, config_keys=list(config_keys),
                mean_cols=list(mean_cols), first_cols=list(first_cols),
                row_scalars=row_scalars or {}, counted=dict(counted or {}))


# The count of the repeats whose reverse direction of transfer entropy has no value. The name of a count names the
# things that it counts. `reverse` marks the direction that both_directions=True adds.
_REVERSE_COUNT = {'estimate_reverse': 'n_failed_repeats_reverse'}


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
    ``ctx['rigorous']`` holds the resolved settings of the correction. ``ctx['both_directions']`` adds the reverse
    direction of transfer entropy, which has its own estimates or its own ladder. All the trainings of the call
    go to the runner in one list.
    """
    settings = ctx.get('rigorous')
    directions = [(kind, 'plan')]
    if ctx.get('both_directions'):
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


def _floor_plain_estimates(rows, part: Part, configs, kind, to_bits: bool) -> None:
    """Report a negative plain estimate of an estimator that trains no network as 0, keep the measured value as
    ``estimate_raw`` and say so for each value. Every row of such an estimator keeps ``estimate_raw``, as a row of a
    difference does, and its ``train_mi`` stays the measured value. A trained network reports its own floor
    (training.epochs), and a term of a difference and a rung of a ladder keep their measured value."""
    units = 'bits' if to_bits else 'nats'
    for row in rows:
        name = {**part.params, **configs[row['config_id']]}.get('estimator')
        name = getattr(name, 'name', name)
        if trains_network(name):
            continue
        if _floor_at_zero(row, 'estimate'):
            warnings.warn(
                f"{kind.label} estimate is negative ({row['estimate_raw']:.4f} {units}). The quantity cannot be "
                f"negative. It is reported as 0 {units} and the measured value is kept as estimate_raw in "
                f"result.repeats. With estimator='{name}' no network is trained. A negative estimate is a value "
                f"near zero that the estimator's bias and spread have moved below zero.",
                UserWarning, stacklevel=user_stacklevel())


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
            if not kind.signed:
                _floor_plain_estimates(found, part, configs, kind, to_bits)
            rows.extend({**row, **part.axis} for row in found)
            for cid, entry in entries.items():
                for rid, values in (entry.get('embeddings') or {}).items():
                    details[cid].setdefault('embeddings', {})[_keyed(part, rid)] = values
            continue
        for cid, cfg in enumerate(configs):
            in_config = {key: [r for r in results if find(r) == cid] for key, results in raw.items()}
            found, trainings = _difference_rows(kind, in_config, cid, cfg, config_keys, run_ids, to_bits,
                                                both_directions=both, report=merge_grid_values(part.params, cfg))
            rows.extend({**row, **part.axis} for row in found)
            details[cid].setdefault('trainings', []).extend({**part.axis, **record} for record in trainings)
            scalars[_keyed(part, cid)] = _difference_scalars(kind, found, both_directions=both)
    for entry in details.values():
        if 'trainings' in entry:
            entry['trainings'] = pd.DataFrame(entry['trainings'])
    if len(kind.terms) == 1:
        return _produced(rows, details, config_keys)
    mean_cols = [term.key for term in kind.terms]
    if both:
        mean_cols += [term.key for term in QUANTITIES[kind.reverse].terms] + ['estimate_reverse', 'directionality_index']
    return _produced(rows, details, config_keys, mean_cols=mean_cols, row_scalars=scalars,
                     counted=_REVERSE_COUNT if both else None)


def _retention_of(plan) -> Dict[str, Any]:
    """The share of the windows of the grid that the rows of ``plan`` keep, with the counts behind it, as the
    result of a task reports it (``analysis.task._retention``). A rigorous result reports the rows of the whole
    plan, which its chunks divide."""
    built, retained, share = plan.rows().get('retention') or (None, None, None)
    return {'retained_window_fraction': share or 1.0, 'n_windows_built': built, 'n_windows_retained': retained}


def _ladder_estimates(parts, by_part, kind, grid, settings, to_bits) -> Dict[str, Any]:
    """The rows of the fits of the gamma ladders: one fit per configuration and repeat of each part and
    direction. ``details[config_id]['trainings']`` holds one row for each rung. For plain MI it is the network of
    the rung with all its values. For a quantity of several terms it is the combined value of the rung with the
    diagnosis of its joint term, under the term ``'combined'``, and ``'combined_reverse'`` for the reverse
    direction of transfer entropy."""
    config_keys, configs, find = config_lookup(grid)
    tables = [[ladder_tables(direction, results, ladders) for direction, results, ladders in read] for read in by_part]
    refuse_valueless([table for found in tables for direction in found for table in direction])
    several = len(kind.terms) > 1
    rows, details = [], {cid: {} for cid in range(len(configs))}
    trainings = {cid: [] for cid in range(len(configs))}
    for part, read, found in zip(parts, by_part, tables):
        fits = [fit_ladders(ladders, direction_tables, settings, part.params, direction=' (Y to X)' if at else '',
                            axis=part.axis)
                for at, ((_, _, ladders), direction_tables) in enumerate(zip(read, found))]
        for i, fit in enumerate(fits[0]):
            cid, rid = find(fit), fit.get('repeat_id', 0)
            row = {'config_id': cid, **{k: fit.get(k) for k in config_keys}, **part.axis, 'repeat_id': rid,
                   **_fit_row(fit, to_bits, kind), **_retention_of(part.plan)}
            directions = [(fit, '', {'term': 'combined'} if several else {})]
            if len(fits) > 1:
                back = fits[1][i]
                row.update(_reverse_fit_row(back, to_bits, QUANTITIES[kind.reverse]))
                row['directionality_index'] = directionality_index(row['estimate'], row['estimate_reverse'])
                directions.append((back, '_reverse', {'term': 'combined_reverse'}))
            rows.append(row)
            for direction, suffix, component in directions:
                for key, values in _per_gamma(direction, to_bits).items():
                    details[cid].setdefault(key + suffix, {})[_keyed(part, rid)] = values
                # A rung that produced nothing or did not resolve is left out of every fit (left_out).
                zero, unresolved = rungs_left_out(direction['rungs'])
                for rung, left_out in zip(direction['rungs'].to_dict(orient='records'), zero | unresolved):
                    trainings[cid].append({**part.axis, 'repeat_id': rid, 'n_chunks': rung['gamma'], 'chunk_id': rung['chunk'],
                                           **component, **convert_record(network_values(rung), to_bits),
                                           'left_out': bool(left_out)})
    for cid, records in trainings.items():
        details[cid]['trainings'] = pd.DataFrame(records)
    produced = _rigorous_produced(rows, details, config_keys, axis_keys=tuple(parts[0].axis))
    if len(by_part[0]) > 1:
        produced['mean_cols'] = ['estimate_reverse', 'directionality_index']
        produced['counted'] = dict(_REVERSE_COUNT)
    return produced


# The diagnostics of each value of gamma that a fit gives (rigorous.fit_ladder), which details[config_id] keeps
# for each repeat: the spread of the chunks and the mean ceiling, in the reported units, and the mean saturation.
_PER_GAMMA_KEYS = ('per_gamma_train_mi_spread', 'per_gamma_ceiling_mi', 'per_gamma_saturation')


def _per_gamma(fit: Dict[str, Any], to_bits: bool) -> Dict[str, Dict[int, float]]:
    """The diagnostics of each value of gamma of one fit, by key and value of gamma. The spread of the training
    values arrives in nats and is converted. The ceiling arrives in the units of the call, as every ceiling of a
    network does, and the saturation has no unit."""
    scale = NATS_TO_BITS if to_bits else 1.0
    return {key: {int(g): float(v) * (scale if key == 'per_gamma_train_mi_spread' else 1.0)
                  for g, v in (fit.get(key) or {}).items()}
            for key in _PER_GAMMA_KEYS}


def _fit_row(fit: Dict[str, Any], to_bits: bool, kind: QuantityKind) -> Dict[str, Any]:
    """One fit as a row. An extrapolated value of a quantity that cannot be negative is reported as 0 when it
    comes out below zero, with the extrapolated value kept as ``estimate_raw``."""
    row = {'estimate': fit.get('mi_corrected')}
    row.update({k: fit[k] for k in _FIT_KEYS if k in fit})
    row = convert_record(row, to_bits)
    if not kind.signed:
        _floor_fit(row, 'estimate', 'estimate_error', kind, to_bits)
    return row


def _reverse_fit_row(fit: Dict[str, Any], to_bits: bool, kind: QuantityKind) -> Dict[str, Any]:
    """The columns of the reverse direction of transfer entropy from the fit of its own ladder: its value
    ``estimate_reverse``, the half-width ``estimate_reverse_error`` and ``is_reliable_reverse``."""
    row = convert_record({'estimate_reverse': fit.get('mi_corrected'), 'estimate_reverse_error': fit.get('estimate_error')}, to_bits)
    row['is_reliable_reverse'] = fit.get('is_reliable')
    if not kind.signed:
        _floor_fit(row, 'estimate_reverse', 'estimate_reverse_error', kind, to_bits)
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
        f"negative. It is reported as 0 {units} and the extrapolated value is kept as {key}_raw in result.repeats. A "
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
            'estimate_error': reps[0].get('estimate_error') if len(reps) == 1 else math.nan,
            'n_reliable_repeats': int(sum(bool(r.get('is_reliable')) for r in reps)),
        }
    return _produced(rows, details, config_keys, mean_cols=(), row_scalars=scalars)


def _combined(kind, raw, n_repeats, scale, report=None, raw_key='estimate_raw'):
    """One direction of a difference quantity, combined by the rule every combined quantity follows
    (:func:`neural_mi.analysis.quantity.combine_results`), padded to ``n_repeats`` and in the reported units.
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


def _difference_rows(kind, raw, cid, cfg, config_keys, run_ids, to_bits, both_directions,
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
    if both_directions:
        back_values, back_components, back_failed = _combined(QUANTITIES[kind.reverse], raw, n, scale,
                                                              report=report, raw_key='estimate_reverse_raw')
    rows, trainings = [], []
    for i, rid in enumerate(run_ids):
        comp = {col: vals[i] for col, vals in components.items()}
        row = {'config_id': cid, **{k: cfg.get(k) for k in config_keys}, 'repeat_id': rid,
               'estimate': values[i], **comp}
        if not kind.signed:
            _floor_at_zero(row, 'estimate')
        failed_terms = list(failed[i])
        if both_directions:
            row.update({col: vals[i] for col, vals in back_components.items()})
            row['estimate_reverse'] = back_values[i]
            _floor_at_zero(row, 'estimate_reverse')
            failed_terms += back_failed[i]
            row['directionality_index'] = directionality_index(row['estimate'], row['estimate_reverse'])
        row['failed_term'] = ', '.join(failed_terms) if failed_terms else None
        rows.append(row)
    for term in kind.terms + (QUANTITIES[kind.reverse].terms if both_directions else ()):
        for i, result in enumerate(raw.get(term.raw) or []):
            rid = run_ids[i] if i < len(run_ids) else i
            trainings.append({'repeat_id': rid, 'term': term.key,
                              **convert_record(network_values(result), to_bits)})
    return rows, trainings


def _mean_with_value(values) -> float:
    """The mean of the values that are not NaN, or NaN when there are none."""
    kept = [v for v in values if v is not None and not math.isnan(v)]
    return float(np.mean(kept)) if kept else math.nan


def _difference_scalars(kind, rows, both_directions) -> Dict[str, Any]:
    """Amplification of the configuration's aggregate, from the component means.

    It uses the measured combination, since a value reported as 0 would make
    the factor infinite. Repeats without a value are left out of every mean."""
    means = [_mean_with_value([r[term.key] for r in rows]) for term in kind.terms]
    result = _mean_with_value([r.get('estimate_raw', r['estimate']) for r in rows])
    scalars = {'error_amplification': error_amplification(means, result)}
    if both_directions:
        back = [_mean_with_value([r[term.key] for r in rows]) for term in QUANTITIES[kind.reverse].terms]
        estimate_reverse = _mean_with_value([r.get('estimate_reverse_raw', r['estimate_reverse']) for r in rows])
        scalars['error_amplification_reverse'] = error_amplification(back, estimate_reverse)
    return scalars


def _part(x, y, params, ctx, axis=None) -> Part:
    """The part of an estimate of the streams of a call: the plan of the call, and for transfer entropy with
    ``both_directions`` the plan of the reverse direction (:func:`prepare_offsets`)."""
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


def _series_of(data, name: str, where: str):
    """One stream as a ``(T, C)`` series, or a one-dimensional one: the form that rows by offset are built
    from. A ``(T, C, 1)`` array counts as ``(T, C)``."""
    tensor = _as_tensor(data)
    if tensor.ndim == 3 and tensor.shape[-1] == 1:
        tensor = tensor.reshape(tensor.shape[0], tensor.shape[1])
    if tensor.ndim not in (1, 2):
        raise ValueError(
            f"{where} builds its rows from (T, n_channels) series, and the signal `{name}` has "
            f"shape {tuple(tensor.shape)}. Pass the series unwindowed, or put spike times and "
            f"signals on separate clocks onto one grid with records of signals, as in "
            f"nmi.Spikes(spike_times, bin_size=...). Rows built elsewhere go to nmi.mi()."
        )
    return tensor


def prepare_offsets(call, where: str) -> Tuple[Any, Dict[str, Any]]:
    """The second case of the plan of a call: a quantity defined by time offsets builds its rows by offset from
    the series of its streams (:func:`neural_mi.analysis.estimate.offsets_plan`).

    With a processor, every stream goes onto one grid of rows one step wide that tile time
    (:func:`neural_mi.data.offsets.one_step_series`). Each stream is read with its own processor, and Y and W
    read with X's when they have none. Without one, each stream is a regularly sampled series already,
    ``(T, n_channels)`` or one-dimensional. ``Preprocessing(...)`` and the check of the streams act on the series
    (:func:`neural_mi.data.streams.prepare`). A rate quantity (``preprocessing.RATE_QUANTITIES``) takes no time
    transform. The data check counts the rows of the plan. The plan is returned with the settings of the producer
    (its ctx). With ``both_directions`` the plan of the reverse direction of transfer entropy is ``ctx['reverse']``.
    A kind of several terms whose offsets have no conditioning group at these windows is one MI estimate, and its
    declaration says what it computes then. ``where`` names the call in messages.
    """
    kind, parameters = call.quantity, call.quantity_parameters
    series, kinds, missing, reach, processors = _offset_series(call, where)
    params = call.settings
    # The rows are built here, so the training tasks read them as given.
    params['processor_type_x'] = None
    params['processor_type_y'] = None
    ctx = {'both_directions': bool(parameters.get('both_directions'))}
    if 'pairs' in call.mode_settings:
        # A call of the pairs of channels (the setting `pairs`) builds the rows of each pair by offset from the two
        # channels of the pair (analysis/pairwise.py). The plan holds the series, so that a permutation trial
        # moves the series of X.
        ctx['offsets'] = (parameters, kinds, missing, reach)
        logger.info(f"{kind.label}: the rows of each pair of channels are built from its own two channels.")
        return RowPlan(OrderedDict((name, Stream(values)) for name, values in series.items())), ctx
    spec = offsets_of(kind, parameters, 'w' in series)
    if len(kind.terms) > 1 and not spec.get('C'):
        # Nothing to condition on: one MI estimate of the two groups.
        if kind.unconditioned is not None:
            name, computes = kind.unconditioned
            warnings.warn(f"At {name}=0, {kind.name}() has nothing to condition on and computes {computes}, with "
                          f"one network instead of a difference of two.", UserWarning, stacklevel=user_stacklevel())
        ctx['quantity'] = QUANTITIES['mi']
    plan, built = offsets_plan(series, kind, parameters, params, kinds, missing=missing, reach=reach)
    params.update(built)
    if ctx['both_directions']:
        ctx['reverse'] = offsets_plan(series, QUANTITIES[kind.reverse], parameters, params, kinds,
                                      missing=missing, reach=reach)[0]
    rows = plan.rows()
    n_rows = kept_rows(len(plan), params)
    logger.info(f"{kind.label}: {n_rows} valid samples.")
    # The rows that read a row of the grid without a sample of its own are dropped, and the call says so once.
    report_dropped(rows, setting(params, 'warn_retained_window_fraction_below'), unit='rows', over_time=True)
    _warn_small_sample(n_rows, 'samples', params, call.mode, rows=dict(rows['windows']),
                                  processors=processors, sweep_grid=call.grid,
                                  encoder_scales=_encoders_scale(params, processors),
                                  dropped=drop_note(rows, unit='rows'))
    return plan, ctx


def _offset_series(call, where: str):
    """The series of the streams of a call whose quantity builds its rows by offset, prepared: each on one grid of
    rows one step wide when a processor reads it, transformed by ``Preprocessing`` and checked. Returns the
    series, the kind of each stream, the rows of the grid without a sample of their own, the reach of the
    encoders and the processor of each stream."""
    kind = call.quantity
    streams = call.streams
    processors = {name: stream.processor for name, stream in streams.items()}
    missing, reach = None, 0
    if any(processor is not None for processor in processors.values()):
        series, missing, reach = one_step_series(OrderedDict(
            (name, dict(data=stream.data, time=stream.time, processor_type=stream.processor,
                        processor_params=stream.params)) for name, stream in streams.items()), where)
    else:
        # A message names each stream with the word of the call (QuantityKind.signals).
        signal = dict(zip(('x', 'y', 'w'), kind.signals))
        series = OrderedDict((name, _series_of(stream.data, signal.get(name, name), where))
                             for name, stream in streams.items())
    kinds = {name: stream_kind_of(processors[name], streams[name].params) for name in series}
    params = call.settings
    reaches = encoders_scale(setting(params, 'use_input_scaling'), params.get('custom_critic'))
    # A row of the grid without a sample of its own is missing. The preprocessing fits on the other rows, and a
    # row that a time transform computes from a missing row is missing too (data.streams.missing_after).
    prepared = prepare(series, processors, call.preprocessing, quantity=where, rate=kind.name in RATE_QUANTITIES,
                       encoder_scales={name: reaches and stream_scaling(setting(params, 'use_input_scaling'),
                                                                        kinds[name]) is not None for name in series},
                       missing=None if missing is None else missing.rows)
    if missing is not None:
        missing = missing.after_preprocessing(missing_after(series, prepared, missing.rows))
    return prepared, kinds, missing, reach, processors


# ---------------------------------------------------------------------------
# The report on the rows of a call: how many reach the estimator, how many each configuration holds out, and the
# warnings when they are few. It reads the grid, the split and the estimator of the call.
# ---------------------------------------------------------------------------

def _listed(values) -> str:
    """The distinct values, in order, as a phrase: '64', '16 and 64', '16, 32 and 64'."""
    distinct = list(dict.fromkeys(str(v) for v in values))
    return distinct[0] if len(distinct) == 1 else f"{', '.join(distinct[:-1])} and {distinct[-1]}"

def _deferred_window_count(x_data, base_params: dict, largest_lag: float = 0.0):
    """``(count, unit)`` of the rows X yields once the tasks have windowed it,
    or None when X's shape does not say.

    A spike population is counted from its time span, a regular stream from its
    length, both in the stream's own units (seconds with a clock or a
    ``sample_rate``, samples otherwise). ``largest_lag`` is taken off the extent,
    since a lag shortens the stretch where X and Y overlap.
    """
    wp = base_params.get('processor_params_x') or {}
    window = wp.get('window_size')
    if isinstance(x_data, list):
        if window is None:
            return None
        t_start, t_end = _spike_population_extent(x_data, base_params, 'x')
        step = resolve_step_size(window, wp.get('step_size'), wp.get('step_fraction'))
        # A plan that shifts leaves one step at its end (neural_mi/data/plan.py).
        span = t_end - t_start - largest_lag - (step if base_params.get('use_random_window_offset') else 0.0)
        return max(0, int((span - window) // step) + 1), 'windows'
    if getattr(x_data, 'ndim', None) is None:
        return None
    if window is None:
        return max(0, x_data.shape[0] - int(round(largest_lag))), 'samples'
    if getattr(x_data, 'ndim', None) != 2:
        return None
    period = 1.0 / wp['sample_rate'] if wp.get('sample_rate') else 1.0
    step = samples_in(resolve_step_size(window, wp.get('step_size'), wp.get('step_fraction')), period)
    n_rows = x_data.shape[0] - int(round(largest_lag / period))
    return safe_n_windows(max(n_rows, 0), samples_in(window, period), step,
                          step - 1 if base_params.get('use_random_window_offset') else 0), 'windows'

def _held_out_count(n_rows: int, base_params: dict) -> int:
    """The held-out rows of ``n_rows``: the caller's own test indices when given, otherwise what
    ``train_fraction`` leaves (``split.held_out_rows``, the count the split itself takes)."""
    test_indices = base_params.get('test_indices')
    if test_indices is not None:
        return len(test_indices)
    return held_out_rows(n_rows, setting(base_params, 'train_fraction'))

def _report_rows(n_samples: int, unit: str, base_params: dict, rows: Optional[dict],
                 processors: Optional[dict], sweep_grid: Optional[dict] = None,
                 encoder_scales: Optional[Dict[str, bool]] = None) -> None:
    """The part of the data check that needs the rows: how many reach the estimator, how many are held out,
    and their scale. The held-out rows are counted for every configuration of `sweep_grid`. Rows a spike
    processor built far from unit scale warn when the encoders leave them as they are; a continuous
    stream's scale was checked before its rows were built (neural_mi/transforms.py). A categorical
    processor's rows are one-hot vectors, probabilities or the number of the labels of each category in each slot,
    with no unit to remove. `encoder_scales` says for each stream
    whether the encoders scale its input (:func:`neural_mi.models.factory._encoders_scale`)."""
    warn_scale_factor_above, check_first_rows = setting(base_params, 'warn_scale_factor_above'), setting(base_params, 'check_first_rows')
    trained = [p for p in grid_settings(base_params, sweep_grid, ('estimator', 'train_fraction',
                                                                   'batch_size'))
               if trains_network(p.get('estimator'))]
    counts = sorted({_held_out_count(n_samples, p) for p in trained})
    if not trained:
        held = "a nonparametric estimate holds none out"
    elif len(counts) == 1:
        held = f"{counts[0]} of them held out"
    else:
        held = f"{counts[0]} to {counts[-1]} of them held out, as train_fraction varies"
    short = sorted((_held_out_count(n_samples, p), setting(p, 'batch_size')) for p in trained
                   if too_few_held_out(_held_out_count(n_samples, p), setting(p, 'batch_size')))
    if short:
        # Not a warning: the curve warnings name the count when it matters.
        n_held_out, batch = short[0]
        held += (f", fewer than one training batch (batch_size={batch})"
                 + (" in some configurations of the grid" if len(short) < len(trained) else "")
                 + f", so the held-out curve's noise is large and its ceiling of log({n_held_out}) low")
    scales = []
    for name, data in (rows or {}).items():
        if not (torch.is_tensor(data) or isinstance(data, np.ndarray)) or len(data) == 0:
            continue
        # The first rows tell the scale; reading every row would copy a large dataset.
        sample = data[:check_first_rows]
        scale = float(np.std(sample.detach().cpu().numpy() if torch.is_tensor(sample) else sample))
        scales.append(f"{name} {scale:.3g}")
        kind = (processors or {}).get(name)
        if (kind == 'spike' and not 1.0 / warn_scale_factor_above <= scale <= warn_scale_factor_above
                and not (encoder_scales or {}).get(name, False)):
            side = base_params.get(f'processor_params_{name}') or {}
            if side.get('bin_size') is not None:
                held_in = ("They hold spike counts per bin, divided by the bin width when convert_counts_to_rates is "
                           "set, which makes them rates. convert_counts_to_rates=False keeps the counts.")
            else:
                held_in = "They hold spike times within each window, in the stream's time unit."
            warnings.warn(
                f"The rows of the spike signal {name} have a typical scale of {scale:.3g}, more than "
                f"a factor of Preprocessing(warn_scale_factor_above={warn_scale_factor_above:g}) from unit scale, where the networks start. "
                f"{held_in} Model(use_input_scaling=True), the default, divides them by one number for the whole "
                f"stream. That removes the unit and keeps the neurons' relative scales.",
                UserWarning, stacklevel=user_stacklevel(),
            )
    logger.info(f"Data check: {n_samples} {unit} reach the estimator, {held}"
                + (f"; their scale is {', '.join(scales)}" if scales else "") + ".")

def _warn_small_sample(n_samples: int, unit: str, base_params: dict,
                       mode: str = 'estimate', rows: Optional[dict] = None,
                       processors: Optional[dict] = None, sweep_grid: Optional[dict] = None,
                       encoder_scales: Optional[Dict[str, bool]] = None, dropped: Optional[str] = None) -> None:
    """The warning for a small dataset, whether the caller passed arrays or the
    library windowed the data (``unit`` is 'samples' or 'windows'): too few rows
    in all. The rows' part of the data check (:func:`_report_rows`) is reported
    here, where their count is known. It says when fewer rows are held out than
    one training batch, which is not a warning of its own: it costs the curve
    only where the curve then cannot be read, and every warning about the curve
    names the count (:func:`neural_mi.training.epochs.warn_about_curve`). The
    advice reads the settings of every configuration of `sweep_grid`. The warning
    adds ``dropped``, the sentence about the windows that the call dropped
    (:func:`neural_mi.data.plan.drop_note`)."""
    _report_rows(n_samples, unit, base_params, rows, processors, sweep_grid, encoder_scales)
    warn_rows_below = setting(base_params, 'warn_rows_below')
    if not 0 < n_samples < warn_rows_below:
        return
    configs = grid_settings(base_params, sweep_grid, ('dropout', 'norm_layer', 'hidden_dim', 'embedding_dim',
                                                       'optimizer', 'optimizer_params'))
    tips = []
    if any(setting(p, 'dropout') == 0.0 for p in configs):
        tips.append("a dropout above 0")
    if any(norm_layer_of(p) is None for p in configs):
        tips.append("norm_layer='layer'")
    hidden = _listed(setting(p, 'hidden_dim') for p in configs)
    embed = _listed(setting(p, 'embedding_dim') for p in configs)
    tips.append(f"a smaller hidden_dim (now {hidden}) and embedding_dim (now {embed})")
    if any(not (setting(p, 'optimizer_params') or {}).get('weight_decay') for p in configs):
        tips.append("optimizer='adamw' with a weight_decay in optimizer_params")
    warnings.warn(
        f"Only {n_samples} {unit} reach the estimator, which is fewer than Evaluation(warn_rows_below="
        f"{warn_rows_below}). "
        f"The samples an estimate needs grow "
        f"roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent "
        f"dimensions that carry the shared information and I is the information itself. "
        f"Neither is known before estimating. A few latent dimensions that carry several bits need "
        f"few samples. Many dimensions or little information need far more. "
        f"rigorous=True tests whether the estimate still moves with the sample size. At "
        f"this size regularisation also helps: {'; '.join(tips)}." + (f" {dropped}" if dropped else ""),
        UserWarning, stacklevel=user_stacklevel(),
    )

def _warn_if_shift_windows_dead(base_params: dict, mode: str, shifts: bool,
                                user_set_keys: Optional[set] = None, offsets: bool = False) -> None:
    """Warn when an explicit use_random_window_offset=True cannot take effect on this call.

    Rows a processor cuts from raw streams move in every mode but transfer
    entropy, and rows built by offset move when a stride above one thins them.
    ``shifts`` says whether this call's rows move. Only an explicit setting
    warns (a key in `user_set_keys`, the keys present before defaults were
    applied); the schema default stays silent.
    """
    if user_set_keys is not None and 'use_random_window_offset' not in user_set_keys:
        return
    if base_params.get('use_random_window_offset') is not True or shifts or base_params.get(PHASES_KEY):
        return
    if row_geometry(base_params) is not None or offsets:
        # Rows built by offset at every step of their series (stride=1).
        warnings.warn(
            "use_random_window_offset=True has no effect here: the rows start one step apart, so a shift "
            "would only relabel them. The rows of a quantity built by time offsets shift when a "
            "stride above one thins them. Set Training(use_random_window_offset=False) to silence this warning.",
            UserWarning, stacklevel=user_stacklevel(),
        )
        return
    warnings.warn(
        "use_random_window_offset=True has no effect here: no window cuts the signals, so "
        "there are no windows to move. "
        "Set Training(use_random_window_offset=False) to silence this warning.",
        UserWarning, stacklevel=user_stacklevel(),
    )
