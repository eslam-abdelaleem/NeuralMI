# neural_mi/analysis/estimate.py
"""The estimates of a quantity: its tasks, its rows and its producer.

A quantity is estimated from the terms of its kind (neural_mi/analysis/quantity.py). :func:`estimate_steps`
trains every term on the rows of one row plan, once for every point of a grid. All the tasks go to the runner in
one list, so the workers serve the terms and the points together.
Every term of a repeat shares the role and the seed of its repeat (neural_mi/seeds.py), so the order in which the
tasks train changes no number.

:func:`estimate_steps` makes the estimates that an analysis asks for, plain or as the fits of gamma ladders
(neural_mi/analysis/ladder.py), and :func:`produce_estimates` is the producer of a single estimate.
:func:`prepare_offsets` builds the rows of a quantity defined by time offsets. :func:`report_combination` gives the
log line and the warnings of a combined quantity.
"""
import math
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from neural_mi.analysis.assemble import convert_record, network_values, single_network_rows
from neural_mi.analysis.grid import (CONFIG_KEY, config_lookup, merge_grid_values, network_labels, placed_points,
                                     split_grid)
from neural_mi.analysis.ladder import (FIT_KEYS, PER_GAMMA_KEYS, fit_ladders, ladder_tables, ladder_tasks,
                                      refuse_valueless, rungs_left_out)
from neural_mi.analysis.quantity import (QUANTITIES, QuantityKind, error_amplification, combine_results,
                                         directionality_index, warn_combination, warn_negative)
from neural_mi.analysis import report
from neural_mi.analysis.report import covariance_reader, direct_reading, scaled_inputs
from neural_mi.analysis.runner import Batch
from neural_mi.data.arrays import as_tensor
from neural_mi.data.plan import (RowPlan, Stream, TermRows, drop_note, report_dropped, retention_record, warn_filled,
                                 warn_lengths_without_clock)
from neural_mi.data.offsets import one_step_series, plan_by_offsets, spec_geometry
from neural_mi.data.processors import scaled_streams, stream_kind_of
from neural_mi.data.rows import PHASES_KEY, ROWS_AT_MOST_KEY, Roles, kept_rows, record_rows, row_geometry
from neural_mi.data.streams import missing_after, prepare
from neural_mi.defaults import setting
from neural_mi.estimators import trains_network
from neural_mi.exceptions import DataShapeError
from neural_mi.messages import logger, signal_name, user_stacklevel
from neural_mi.places import listed_as
from neural_mi.models.io import with_model_labels
from neural_mi.transforms import describe
from neural_mi.analysis.task import Task, make_task
from neural_mi.units import mi_report_units, units_of


def stream_plan(streams: 'OrderedDict[str, Stream]', params: Dict[str, Any]) -> RowPlan:
    """The plan of the records ``streams`` (:class:`neural_mi.data.plan.Stream`): of streams that each task windows
    when X has a processor, or of rows built already, of which a task keeps one in every phase when a stride thins
    them and they shift (``_row_phases``)."""
    if streams['x'].processor is not None:
        return RowPlan(streams, shift=setting(params, 'use_random_window_offset'))
    return RowPlan(streams, phases=int(params.get(PHASES_KEY) or 1), row_geometry=row_geometry(params))


def pair_plan(x: Stream, y: Stream, params: Dict[str, Any]) -> RowPlan:
    """The plan of the records of two signals (:func:`stream_plan`)."""
    return stream_plan(OrderedDict(x=x, y=y), params)


def _offset_parameters(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """The parameters of a quantity that set the offsets of its rows: its windows, or its spec. ``stride`` thins the
    rows and ``both_directions`` adds the reverse direction, and neither moves an offset."""
    return {name: value for name, value in parameters.items() if name not in ('stride', 'both_directions')}


def offsets_of(kind: QuantityKind, parameters: Dict[str, Any]) -> Dict[str, Any]:
    """The offsets of ``kind`` at the windows of ``parameters``, as a spec for
    :func:`neural_mi.data.offsets.plan_by_offsets`."""
    return kind.offsets(**_offset_parameters(parameters))


def estimated_kind(kind: QuantityKind, parameters: Dict[str, Any]) -> QuantityKind:
    """The quantity that an estimate of ``kind`` computes at the windows of ``parameters``. A kind of several terms
    whose offsets leave the conditioning group empty at these windows is one MI estimate of its two groups, under the
    symbol of these groups. Every other kind is estimated as itself. A repeat of the estimate trains one network for
    each term of the quantity that it computes."""
    if len(kind.terms) > 1 and kind.offsets is not None and not offsets_of(kind, parameters).get('C'):
        return replace(QUANTITIES['mi'], symbol=kind.unconditioned_symbol)
    return kind


def lagged_spec(spec: Dict[str, Any], lags: Optional[Dict[str, float]]) -> Dict[str, Any]:
    """``spec`` with the offsets of each stream that has a lag moved by its lag, in steps of the grid. A lag pairs X at
    step t with every other stream at step t + lag."""
    if not lags:
        return spec
    return {group: [(name, offset + int(lags.get(name, 0))) for name, offset in entries] if entries else entries
            for group, entries in spec.items()}


def _what_set_the_offsets(parameters: Dict[str, Any], lags: Optional[Dict[str, float]], unlagged: Dict[str, Any],
                          n_steps: int) -> Tuple[str, str]:
    """For the refusal of offsets that leave no row in series of ``n_steps`` steps: the settings of the call that set
    the offsets, and what gives rows. ``unlagged`` is the spec of the offsets before the lag moves them. A spec is
    named without its value, because the value can be long."""
    named = ['spec=...' if name == 'spec' else f"{name}={value}"
             for name, value in _offset_parameters(parameters).items() if value is not None]
    closer = 'Offsets closer to each other' if 'spec' in parameters else 'Shorter windows'
    if not lags:
        return listed_as(named), f"{closer} or a longer recording give rows."
    # Every stream but X has the lag of the call.
    named.append(f"lag={next(iter(lags.values())):g}")
    offsets = [offset for entries in unlagged.values() for _, offset in entries or ()]
    if max(offsets) - min(offsets) < n_steps:
        return listed_as(named), "A lag closer to 0 or a longer recording gives rows."
    return listed_as(named), f"{closer} and a lag closer to 0, or a longer recording, give rows."


def offsets_plan(series: Dict[str, Any], kind: QuantityKind, parameters: Dict[str, Any], params: Dict[str, Any],
                 kinds: Optional[Dict[str, str]] = None, missing=None,
                 reach: int = 0, lags: Optional[Dict[str, float]] = None) -> Tuple[RowPlan, Dict[str, Any]]:
    """The plan of the rows that ``kind`` defines by time offsets on the ``series`` of its streams, and the
    parameters that its tasks read: the second case of the plan of a call, beside :func:`pair_plan`.

    The rows come from the one builder of rows by offset (:func:`neural_mi.data.offsets.plan_by_offsets`) with
    the offsets of the kind (:func:`offsets_of`) and the stride of ``parameters``. ``kinds`` gives the kind of the
    rows of each series. The parameters record the geometry of the rows. Rows that a stride thins and that shift
    under ``use_random_window_offset`` are built at every step. Each task keeps one of them in every ``stride`` at a phase
    drawn each epoch, and the parameters then record these phases as well. ``missing`` marks the rows of
    the series without a sample of their own (:class:`neural_mi.data.offsets.MissingRows`), and a row of the
    quantity that reads one of them is dropped. ``reach`` is the number of rows that an interpolation reads beyond
    a row, and the geometry of the rows counts them. ``lags`` moves the offsets of a stream by its lag in steps
    (:func:`lagged_spec`).
    """
    stride = int(parameters.get('stride') or 1)
    params = dict(params)
    shift = bool(params.get('use_random_window_offset'))
    unlagged = offsets_of(kind, parameters)
    spec = lagged_spec(unlagged, lags)
    set_by, remedy = _what_set_the_offsets(parameters, lags, unlagged, len(next(iter(series.values()))))
    plan = plan_by_offsets(series, spec, stride, shift, kinds, missing=missing, reach=reach,
                           set_by=set_by, remedy=remedy, unlagged=unlagged if lags else None)
    record_rows(params, spec_geometry(spec, stride, reach))
    if stride > 1 and shift:
        params[PHASES_KEY] = stride
    return plan, params


def grid_tasks(rows: TermRows, params: Dict[str, Any], grid: Optional[Dict[str, List]] = None, *,
               term: bool = False) -> List[Task]:
    """One training task (:class:`neural_mi.analysis.task.Task`) on ``rows`` for each point of ``grid``, with the
    point's settings. ``term`` marks the term of a quantity of several terms.

    The seeds of a task come from its repeat (``repeat_id``) and its role (neural_mi/seeds.py). Its place in the
    grid plays no part.
    """
    tasks = []
    for place, point in placed_points(grid or {}):
        # The task carries the place of its configuration, so that two equal values of a key stay two configurations.
        task_params = with_model_labels(merge_grid_values(params, point), **{**point, **network_labels(grid, place)})
        task_params[CONFIG_KEY] = place
        tasks.append(make_task(rows, task_params, term=term))
    logger.debug(f"Created {len(tasks)} tasks for the grid.")
    return tasks


def term_tasks(plan: RowPlan, kind: QuantityKind, params: Dict[str, Any],
               grid: Optional[Dict[str, List]] = None) -> Tuple[List[tuple], List[int]]:
    """The tasks of every term of ``kind`` on the rows of ``plan``, for every point of ``grid``, and the number of
    tasks of each term.

    Each term reads its streams of the plan (``TermRows``). The network of a term of a quantity of several terms
    is labelled with the term (``term``) and marked as such a term, so that a pair on its X side gets one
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
    """The task results of :func:`term_tasks` by term key, in the order of the grid."""
    by_term, start = {}, 0
    for term, size in zip(kind.terms, sizes):
        by_term[term.key] = results[start:start + size]
        start += size
    return by_term


def report_combination(kind: QuantityKind, combined: Dict[str, Any], params: Dict[str, Any],
                       value_key: str = 'estimate') -> None:
    """Log the terms of a combined quantity (:func:`neural_mi.analysis.quantity.combine_terms`) and warn when the
    combination cannot be read as it stands (:func:`warn_combination`). ``value_key`` is the column of the combination
    in ``repeats``."""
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
                         params, signed=kind.signed, value_key=value_key)


# ---------------------------------------------------------------------------
# The estimates of a quantity, plain or with the rigorous correction, and the rows of a quantity defined by time offsets
# ---------------------------------------------------------------------------


def floor_at_zero(row: Dict[str, Any], key: str) -> bool:
    """Report a negative ``row[key]`` as 0 and keep the measured value as
    ``row[key + '_raw']``. Returns whether the value was negative."""
    value = row.get(key)
    negative = value is not None and not (isinstance(value, float) and math.isnan(value)) and value < 0
    row[f'{key}_raw'] = value
    if negative:
        row[key] = 0.0
    return negative


def produced(rows, details, config_keys, *, mean_cols=('test_mi',),
              first_cols=(), row_scalars=None, counted=None, signed=False) -> Dict[str, Any]:
    """A producer's rows and how to aggregate them. The axis they run along within each configuration is the
    axis of the analysis. ANALYSES declares it, and produce() adds it. ``counted`` names the columns whose repeats
    without a value are counted under a key of their own, and ``signed`` says that the quantity can be negative
    (:func:`neural_mi.analysis.assemble.aggregate`)."""
    return dict(rows=rows, details=details, config_keys=list(config_keys),
                mean_cols=list(mean_cols), first_cols=list(first_cols),
                row_scalars=row_scalars or {}, counted=dict(counted or {}), signed=signed)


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


def estimate_steps(parts: List[Part], kind: QuantityKind, grid, ctx, *, to_bits):
    """The steps of the estimates of ``kind`` that an analysis asks for, one :class:`Part` each, for every
    configuration and repeat of ``grid``: one batch of trainings (:class:`neural_mi.analysis.runner.Batch`), and the
    rows built from their results.

    Without ``ctx['rigorous']`` each part is a plain estimate (:func:`neural_mi.analysis.estimate.term_tasks`).
    With it each part is the fit of its gamma ladder (:func:`neural_mi.analysis.ladder.ladder_tasks`), and
    ``ctx['rigorous']`` holds the resolved settings of the correction. ``ctx['both_directions']`` adds the reverse
    direction of transfer entropy, which has its own estimates or its own ladder. All the trainings of the parts
    are one batch, and the batches of every value of a list of the call go to the runner in one list
    (:func:`neural_mi.analysis.runner.drive`).
    """
    settings = ctx.get('rigorous')
    directions = [(kind, 'plan')]
    if ctx.get('both_directions'):
        directions.append((kind.opposite, 'reverse'))
    jobs, tasks = [], []
    for part in parts:
        for direction, attribute in directions:
            plan = getattr(part, attribute)
            found, layout = (term_tasks(plan, direction, part.params, grid) if settings is None
                             else ladder_tasks(plan, direction, part.params, grid, settings))
            jobs.append((direction, len(tasks), len(found), layout))
            tasks.extend(found)
    if settings is not None:
        logger.info(f"{kind.label}: the gamma ladder {_ladder_work(tasks)}.")
    for direction, _ in directions:
        if settings is None and len(direction.terms) > 1:
            logger.info(f"{direction.label}: estimating " + ", ".join(f"I({term.label})" for term in direction.terms)
                        + "...")
    results = yield Batch(tasks, None, kind.label, setting(parts[0].params, 'show_progress'))
    read = [(direction, results[start:start + size], layout) for direction, start, size, layout in jobs]
    by_part = [read[i * len(directions):(i + 1) * len(directions)] for i in range(len(parts))]
    if settings is None:
        return _plain_estimates(parts, by_part, kind, grid, to_bits)
    return _ladder_estimates(parts, by_part, kind, grid, settings, to_bits)


def _ladder_work(tasks) -> str:
    """What the gamma ladders of a call do, for the line of the log: how many networks ``tasks`` train, and how many
    estimates come from an estimator that trains none."""
    networks = sum(trains_network(task.settings.get('estimator')) for task in tasks)
    direct = len(tasks) - networks
    return ' and '.join(([f"trains {networks} networks"] if networks else [])
                        + ([f"makes {direct} estimates without a network"] if direct else []))


def _keyed(part: Part, key):
    """A key of ``details`` or of the scalars of a configuration, with the values of the part's axis before it."""
    return (*part.axis.values(), key) if part.axis else key


def _floor_plain_estimates(rows, part: Part, configs, kind, to_bits: bool) -> None:
    """Report a negative plain estimate of an estimator that trains no network as 0, keep the measured value as
    ``estimate_raw`` and say so for each value. Every row of such an estimator keeps ``estimate_raw``, as a row of a
    difference does, and its ``train_mi`` stays the measured value. A trained network reports its own floor
    (training.epochs), and a term of a difference and a rung of a ladder keep their measured value."""
    _, units = units_of(to_bits)
    for row in rows:
        name = {**part.params, **configs[row['config_id']]}.get('estimator')
        if trains_network(name):
            continue
        if floor_at_zero(row, 'estimate'):
            warn_negative(kind.label, row['estimate_raw'], units, name, UserWarning)


def _plain_estimates(parts, by_part, kind, grid, to_bits) -> Dict[str, Any]:
    """The rows of plain estimates: one network per repeat for a quantity of one term, and the combination of
    the terms of each repeat for a quantity of several terms."""
    config_keys, configs, find = config_lookup(grid)
    _, repeat_ids = split_grid(grid)
    both = len(by_part[0]) > 1
    rows, details, scalars = [], {cid: {} for cid in range(len(configs))}, {}
    for part, read in zip(parts, by_part):
        raw = {}
        for direction, results, sizes in read:
            by_term = results_by_term(direction, results, sizes)
            raw.update({term.raw: by_term[term.key] for term in direction.terms})
        if len(kind.terms) == 1:
            found, entries = single_network_rows(raw[kind.terms[0].raw], grid, to_bits)
            if not kind.signed:
                _floor_plain_estimates(found, part, configs, kind, to_bits)
            rows.extend({**row, **part.axis} for row in found)
            for cid, entry in entries.items():
                for rid, values in (entry.get('embeddings') or {}).items():
                    details[cid].setdefault('embeddings', {})[_keyed(part, rid)] = values
            continue
        for cid, cfg in enumerate(configs):
            in_config = {key: [r for r in results if find(r) == cid] for key, results in raw.items()}
            found, trainings = _difference_rows(kind, in_config, cid, cfg, config_keys, repeat_ids, to_bits,
                                                both_directions=both, report=merge_grid_values(part.params, cfg))
            rows.extend({**row, **part.axis} for row in found)
            details[cid].setdefault('trainings', []).extend({**part.axis, **record} for record in trainings)
            scalars[_keyed(part, cid)] = _difference_scalars(kind, found, both_directions=both)
    for entry in details.values():
        if 'trainings' in entry:
            entry['trainings'] = pd.DataFrame(entry['trainings'])
    if len(kind.terms) == 1:
        return produced(rows, details, config_keys)
    mean_cols = [term.key for term in kind.terms]
    if both:
        mean_cols += [term.key for term in kind.opposite.terms] + ['estimate_reverse', 'directionality_index']
    return produced(rows, details, config_keys, mean_cols=mean_cols, row_scalars=scalars,
                    counted=_REVERSE_COUNT if both else None, signed=kind.signed)


def _retention_of(plan) -> Dict[str, Any]:
    """The share of the windows of the grid that the rows of ``plan`` keep, with the counts behind it, as the
    result of a task reports it (``analysis.task._retention``). A rigorous result reports the rows of the whole
    plan, which its chunks divide."""
    return retention_record(plan.rows().get('retention'))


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
        fits = [fit_ladders(ladders, direction_tables, settings, part.params,
                            direction=' (the reverse direction)' if at else '')
                for at, ((_, _, ladders), direction_tables) in enumerate(zip(read, found))]
        for i, fit in enumerate(fits[0]):
            cid, rid = find(fit), fit.get('repeat_id', 0)
            row = {'config_id': cid, **{k: fit.get(k) for k in config_keys}, **part.axis, 'repeat_id': rid,
                   **_fit_row(fit, to_bits, kind), **_retention_of(part.plan)}
            directions = [(fit, '', {'term': 'combined'} if several else {})]
            if len(fits) > 1:
                back = fits[1][i]
                row.update(_reverse_fit_row(back, to_bits, kind.opposite))
                row['directionality_index'] = directionality_index(row['estimate'], row['estimate_reverse'])
                directions.append((back, '_reverse', {'term': 'combined_reverse'}))
            rows.append(row)
            for direction, suffix, label in directions:
                for key, values in _per_gamma(direction, to_bits).items():
                    details[cid].setdefault(key + suffix, {})[_keyed(part, rid)] = values
                # A rung that produced nothing or did not resolve is left out of every fit (left_out).
                zero, unresolved = rungs_left_out(direction['rungs'])
                for rung, left_out in zip(direction['rungs'].to_dict(orient='records'), zero | unresolved):
                    trainings[cid].append({**part.axis, 'repeat_id': rid, 'n_chunks': rung['gamma'], 'chunk_id': rung['chunk'],
                                           **label, **convert_record(network_values(rung), to_bits),
                                           'left_out': bool(left_out)})
    for cid, records in trainings.items():
        details[cid]['trainings'] = pd.DataFrame(records)
    out = _rigorous_produced(rows, details, config_keys, axis_keys=tuple(parts[0].axis))
    out['signed'] = kind.signed
    if len(by_part[0]) > 1:
        out['mean_cols'] = ['estimate_reverse', 'directionality_index']
        out['counted'] = dict(_REVERSE_COUNT)
    return out


def _per_gamma(fit: Dict[str, Any], to_bits: bool) -> Dict[str, Dict[int, float]]:
    """The diagnostics of each value of gamma of one fit, by key and value of gamma. The spread of the training
    values arrives in nats and is converted. The ceiling arrives in the units of the call, as every ceiling of a
    network does, and the saturation has no unit."""
    scale, _ = units_of(to_bits)
    return {key: {int(g): float(v) * (scale if key == 'per_n_chunks_train_mi_spread' else 1.0)
                  for g, v in (fit.get(key) or {}).items()}
            for key in PER_GAMMA_KEYS}


def _fit_row(fit: Dict[str, Any], to_bits: bool, kind: QuantityKind) -> Dict[str, Any]:
    """One fit as a row. An extrapolated value of a quantity that cannot be negative is reported as 0 when it
    comes out below zero, with the extrapolated value kept as ``estimate_raw``."""
    row = {'estimate': fit.get('estimate')}
    row.update({k: fit[k] for k in FIT_KEYS if k in fit})
    row = convert_record(row, to_bits)
    if not kind.signed:
        _floor_fit(row, 'estimate', 'estimate_prediction_error', kind, to_bits)
    return row


def _reverse_fit_row(fit: Dict[str, Any], to_bits: bool, kind: QuantityKind) -> Dict[str, Any]:
    """The columns of the reverse direction of transfer entropy from the fit of its own ladder: its value
    ``estimate_reverse``, the half-widths ``estimate_reverse_error`` and ``estimate_reverse_prediction_error`` and
    ``is_reliable_reverse``."""
    row = convert_record({'estimate_reverse': fit.get('estimate'), 'estimate_reverse_error': fit.get('estimate_error'),
                          'estimate_reverse_prediction_error': fit.get('estimate_prediction_error')}, to_bits)
    row['is_reliable_reverse'] = fit.get('is_reliable')
    if not kind.signed:
        _floor_fit(row, 'estimate_reverse', 'estimate_reverse_prediction_error', kind, to_bits)
    return row


def _floor_fit(row: Dict[str, Any], key: str, error_key: str, kind: QuantityKind, to_bits: bool) -> None:
    """Report a negative extrapolated ``row[key]`` of a quantity that cannot be negative as 0, and say so."""
    if not floor_at_zero(row, key):
        return
    _, units = units_of(to_bits)
    error = row.get(error_key)
    spread = f" ± {error:.4f}" if isinstance(error, (int, float)) and math.isfinite(error) else ""
    warnings.warn(
        f"The extrapolated {kind.label} is negative ({row[key + '_raw']:.4f}{spread} {units}). It cannot be "
        f"negative. It is reported as 0 {units} and the extrapolated value is kept as {key}_raw in result.repeats. A "
        f"value this close to zero is not resolved at this sample size.",
        UserWarning, stacklevel=user_stacklevel(),
    )


def _rigorous_produced(rows, details, config_keys, axis_keys=()):
    """Per-configuration scalars of a rigorous result: the half-widths of the two intervals of the fit when there is
    one repeat, and how many repeats' fits are reliable. A transfer entropy in both directions has those of the fit of
    its reverse direction as well. With an axis, each value of the axis of a configuration has its own."""
    by_group: Dict[Any, List[Dict[str, Any]]] = {}
    for row in rows:
        key = (*(row[k] for k in axis_keys), row['config_id']) if axis_keys else row['config_id']
        by_group.setdefault(key, []).append(row)
    scalars = {}
    for key, reps in by_group.items():
        fit = reps[0] if len(reps) == 1 else {}
        scalars[key] = {
            **{column: fit.get(column, math.nan) for column in ('estimate_error', 'estimate_prediction_error')},
            'n_reliable_repeats': int(sum(bool(r.get('is_reliable')) for r in reps)),
        }
        if any('is_reliable_reverse' in r for r in reps):
            scalars[key].update({
                **{column: fit.get(column, math.nan)
                   for column in ('estimate_reverse_error', 'estimate_reverse_prediction_error')},
                'n_reliable_repeats_reverse': int(sum(bool(r.get('is_reliable_reverse')) for r in reps))})
    return produced(rows, details, config_keys, mean_cols=(), row_scalars=scalars)


def _combined(kind, raw, n_repeats, scale, report=None, value_key='estimate'):
    """One direction of a difference quantity, combined by the rule every combined quantity follows
    (:func:`neural_mi.analysis.quantity.combine_results`), padded to ``n_repeats`` and in the reported units.
    ``raw`` holds the task results of each term under its ``raw`` key. ``report``, the parameters of the
    configuration, asks for the log line and the warnings of the combination (``report_combination``).
    ``value_key`` is the column of the combination in the row."""
    combined = combine_results(kind, {term.key: raw.get(term.raw) for term in kind.terms}, warn=report is not None,
                               value_key=value_key)
    if report is not None:
        report_combination(kind, combined, report, value_key=value_key)

    def padded(values):
        return [v * scale for v in values] + [math.nan] * (n_repeats - len(values))

    failed = combined['failed'] + [[term.key for term in kind.terms]] * (n_repeats - len(combined['failed']))
    return (padded(combined['per_repeat']),
            {term.key: padded(combined['term_values'][term.key]) for term in kind.terms}, failed)


def _difference_rows(kind, raw, cid, cfg, config_keys, repeat_ids, to_bits, both_directions,
                     report=None):
    """Pair the components' repeats by position and combine each pair.

    A repeat in which a term failed has no value: its combination and its terms
    are NaN, and ``failed_term`` names the terms that failed. ``report``, the
    parameters of the configuration, asks for the log line and the warnings of
    the combination.
    """
    scale, _ = units_of(to_bits)
    n = len(repeat_ids)
    values, components, failed = _combined(kind, raw, n, scale, report=report)
    if both_directions:
        back_values, back_components, back_failed = _combined(kind.opposite, raw, n, scale,
                                                              report=report, value_key='estimate_reverse')
    rows, trainings = [], []
    # Every term reads the same rows, so the windows behind them are those of any network.
    trained = next((result for term in kind.terms for result in raw.get(term.raw) or ()), {})
    windows = {key: trained[key] for key in retention_record(None) if key in trained}
    for i, rid in enumerate(repeat_ids):
        comp = {col: vals[i] for col, vals in components.items()}
        row = {'config_id': cid, **{k: cfg.get(k) for k in config_keys}, 'repeat_id': rid,
               'estimate': values[i], **comp, **windows}
        if not kind.signed:
            floor_at_zero(row, 'estimate')
        failed_terms = list(failed[i])
        if both_directions:
            row.update({col: vals[i] for col, vals in back_components.items()})
            row['estimate_reverse'] = back_values[i]
            if not kind.opposite.signed:
                floor_at_zero(row, 'estimate_reverse')
            failed_terms += back_failed[i]
            row['directionality_index'] = directionality_index(row['estimate'], row['estimate_reverse'])
        row['failed_term'] = ', '.join(failed_terms) if failed_terms else None
        rows.append(row)
    for term in kind.terms + (kind.opposite.terms if both_directions else ()):
        for i, result in enumerate(raw.get(term.raw) or []):
            rid = repeat_ids[i] if i < len(repeat_ids) else i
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
        back = [_mean_with_value([r[term.key] for r in rows]) for term in kind.opposite.terms]
        estimate_reverse = _mean_with_value([r.get('estimate_reverse_raw', r['estimate_reverse']) for r in rows])
        scalars['error_amplification_reverse'] = error_amplification(back, estimate_reverse)
    return scalars


def produce_estimates(plan, settings, grid, *, ctx, to_bits):
    """The producer of the analysis ``estimate``: the estimates of the call's quantity for
    every configuration and repeat, plain or with the rigorous correction (:func:`estimate_steps`). The part is the
    plan of the call, and for transfer entropy with ``both_directions`` the plan of the reverse direction
    (:func:`prepare_offsets`)."""
    part = Part(plan, settings, {}, ctx.get('reverse'))
    produced = yield from estimate_steps([part], ctx['quantity'], grid, ctx, to_bits=to_bits)
    record_n_rows(produced, part, ctx)
    return produced


def record_n_rows(produced: Dict[str, Any], part: Part, ctx: Dict[str, Any]) -> None:
    """Write the rows that every term of a transfer entropy reads into ``details`` as ``n_rows``. Every pair of channels
    builds its rows from the same series with the same offsets, so the rows of one ``part`` stand for each pair."""
    if ctx['quantity'].reports_n_rows and ctx.get('rigorous') is None:
        for entry in produced['details'].values():
            entry['n_rows'] = kept_rows(len(part.plan), part.params)


def _no_series(data, name: str, where: str) -> DataShapeError:
    """The refusal of the stream ``name``, whose ``data`` are rows built already and no series."""
    return DataShapeError(
        f"{where} builds its rows from (n_samples, n_channels) series, and the signal {signal_name(name)} has "
        f"shape {tuple(data.shape)}. Pass the series unwindowed, or put spike times and signals on separate clocks "
        f"onto one grid with records of signals, as in nmi.Spikes(spike_times, bin_size=...). Rows built elsewhere go "
        f"to nmi.mi().")


def _series_of(data, name: str, where: str):
    """The stream ``name`` as a ``(T, C)`` series, the form that rows by offset are built from. A ``(T, C, 1)`` array
    counts as ``(T, C)``."""
    tensor = as_tensor(data)
    if tensor.ndim == 3 and tensor.shape[-1] == 1:
        tensor = tensor.reshape(tensor.shape[0], tensor.shape[1])
    if tensor.ndim != 2:
        raise _no_series(tensor, name, where)
    return tensor


def prepare_offsets(call, where: str) -> Tuple[Any, Dict[str, Any]]:
    """The second case of the plan of a call: a quantity defined by time offsets builds its rows by offset from
    the series of its streams (:func:`neural_mi.analysis.estimate.offsets_plan`).

    With a processor, every stream goes onto one grid of rows one step wide that tile time
    (:func:`neural_mi.data.offsets.one_step_series`). Each stream is read with its own processor, and Y and W
    read with X's when they have none. Without one, each stream is a regularly sampled series already, of shape
    ``(n_samples, n_channels)``. ``Preprocessing(...)`` and the check of the streams act on the series
    (:func:`neural_mi.data.streams.prepare`). A rate quantity (``transforms.RATE_QUANTITIES``) takes no time
    transform. The data check counts the rows of the plan. The plan is returned with the settings of the producer
    (its ctx). With ``both_directions`` the plan of the reverse direction of transfer entropy is ``ctx['reverse']``.
    A kind of several terms whose offsets have no conditioning group at these windows is one MI estimate
    (:func:`estimated_kind`). Its declaration says what it computes then. ``where`` names the call in messages.
    """
    kind, parameters = call.quantity, call.quantity_parameters
    series, kinds, missing, reach = _offset_series(call, where)
    params = call.settings
    # A lag of a function over time counts the steps of its grid and moves the offsets of every stream but X.
    lags = {name: s.lag for name, s in call.streams.items() if s.lag}
    ctx = {'both_directions': bool(parameters.get('both_directions'))}
    if call.arguments.get('pairwise'):
        # A call of the pairs of channels builds the rows of each pair by offset from the two channels of the pair
        # (analysis/pairwise.py). The plan contains the series. A permutation trial moves the rows of X that each pair
        # builds (analysis/permutation.py, _trial).
        ctx['offsets'] = (parameters, kinds, missing, reach, lags)
        logger.info(f"{kind.label}: the rows of each pair of channels are built from its own two channels.")
        return RowPlan(OrderedDict((name, Stream(values)) for name, values in series.items())), ctx
    estimated = estimated_kind(kind, parameters)
    if estimated is not kind:
        # Nothing to condition on: one MI estimate of the two groups.
        if kind.unconditioned is not None:
            name, computes = kind.unconditioned
            warnings.warn(f"At {name}=0, {kind.name}() has nothing to condition on. It computes {computes}, as one "
                          f"estimate instead of a difference of two.", UserWarning, stacklevel=user_stacklevel())
        ctx['quantity'] = estimated
    plan, built = offsets_plan(series, kind, parameters, params, kinds, missing=missing, reach=reach, lags=lags)
    params.update(built)
    if ctx['both_directions']:
        ctx['reverse'] = offsets_plan(series, kind.opposite, parameters, params, kinds,
                                      missing=missing, reach=reach, lags=lags)[0]
    # Under equalize_rows each direction keeps its first rows, as many as engine._equalized found. The count, the data
    # check and the small-sample warning read the rows that are kept.
    cap = params.get(ROWS_AT_MOST_KEY)
    if cap is not None:
        plan = plan.first(cap)
        if ctx.get('reverse') is not None:
            ctx['reverse'] = ctx['reverse'].first(cap)
    report_offset_rows(plan, kind, params, call, series, kinds)
    return plan, ctx


def report_offset_rows(plan: RowPlan, kind: QuantityKind, params: Dict[str, Any], call, series: Dict[str, Any],
                       kinds: Dict[str, str], of_each_pair: bool = False) -> None:
    """Say once for a call how many rows its quantity builds by offset, which rows it dropped and whether few rows
    reach the estimator. ``plan`` is the plan of the rows that the estimator reads. ``series`` gives the series that
    these rows are built from and ``kinds`` the kind of each. The data check gives the scale of each series that the
    quantity reads, because one group of its rows can contain the values of several signals. With ``of_each_pair``
    the plan gives the rows of one pair of channels. The line of the count says so
    (:func:`neural_mi.analysis.pairwise.report_pair_rows`)."""
    rows = plan.rows()
    n_rows = kept_rows(len(plan), params)
    logger.info(f"{kind.label}: {n_rows} {'row' if n_rows == 1 else 'rows'} with every offset in the series"
                f"{' of each pair of channels' if of_each_pair else ''}.")
    # The rows that read a row of the grid without a sample of its own are dropped, and the call says so once.
    report_dropped(rows, setting(params, 'warn_retained_window_fraction_below'), unit='rows', over_time=True)
    warn_filled(plan, unit='rows')
    groups = offsets_of(kind, call.quantity_parameters).values()
    read = {name for pairs in groups for name, _ in pairs or ()}
    report.warn_small_sample(n_rows, 'rows', params, rows={name: series[name] for name in series if name in read},
                             streams=call.streams, sweep_grid=call.grid,
                             encoder_scales=scaled_inputs(params, scaled_streams(params, kinds)),
                             dropped=drop_note(rows, unit='rows'), advise_rigorous=call.can_add_rigorous())


def _offset_series(call, where: str):
    """The series of the streams of a call whose quantity builds its rows by offset, prepared: each on one grid of
    rows one step wide when a processor reads it, transformed by ``Preprocessing`` and checked. Returns the
    series, the kind of each stream, the rows of the grid without a sample of their own and the reach of the
    encoders."""
    kind = call.quantity
    streams = call.streams
    processors = {name: stream.processor for name, stream in streams.items()}
    missing, reach = None, 0
    if any(processor is not None for processor in processors.values()):
        # Beside a record the call reads an array of one or two axes as a signal, so an array without a processor has
        # more axes.
        for name, processor in processors.items():
            if processor is None:
                raise _no_series(streams[name].data, name, where)
        # The grid of one step reads every stream at its own time. The lag moves the offsets of the rows later.
        series, missing, reach = one_step_series(OrderedDict((name, replace(stream, lag=0.0))
                                                             for name, stream in streams.items()))
    else:
        series = OrderedDict((name, _series_of(stream.data, name, where)) for name, stream in streams.items())
        # Series of different length are read on one clock from their first samples, and the call says so.
        lengths = OrderedDict((name, len(values)) for name, values in series.items())
        if len(set(lengths.values())) > 1:
            warn_lengths_without_clock(lengths)
            shortest = min(lengths.values())
            series = OrderedDict((name, values[:shortest]) for name, values in series.items())
    kinds = {name: stream_kind_of(processors[name], streams[name].params) for name in series}
    params = call.settings
    # A row of the grid without a sample of its own is missing. The preprocessing fits on the other rows, and a
    # row that a time transform computes from a missing row is missing too (data.streams.missing_after).
    prepared = prepare(series, processors, call.preprocessing, quantity=where, rate=kind.rate,
                       encoder_scales=scaled_inputs(params, scaled_streams(params, kinds)),
                       direct=direct_reading(params, call.grid),
                       covariance_reader=covariance_reader(params, call.grid),
                       missing=None if missing is None else missing.rows)
    if missing is not None:
        missing = missing.after_preprocessing(missing_after(series, prepared, missing.rows),
                                              over_time='time_transform' in (describe(call.preprocessing) or {}))
    return prepared, kinds, missing, reach
