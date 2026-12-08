# neural_mi/analysis/estimate.py
"""The one function that trains the terms of a quantity.

A quantity is estimated from the terms of its kind (neural_mi/analysis/quantity.py). :func:`estimate_terms`
trains every term on the rows of one row plan, once for every point of a grid, and returns the task results of
each term. All the tasks go to the runner in one list, so the workers serve the terms and the points together.
Every term of a repeat shares the role and the seed of its repeat (neural_mi/seeds.py), so the order in which the
tasks train changes no number.

:func:`report_combination` gives the log line and the warnings of a combined quantity. :func:`rung_of` is one rung
of the ladder of a quantity of several terms (neural_mi/analysis/ladder.py).
"""
import inspect
import math
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from neural_mi.analysis.grid import _product, merge_grid_values
from neural_mi.analysis.quantity import (QUANTITIES, QuantityKind, amplification_factor, combine_terms, rung,
                                         warn_combination)
from neural_mi.analysis.runner import run_tasks
from neural_mi.data.arrays import _ensure_cpu
from neural_mi.data.plan import Roles, RowPlan, Stream, TermRows, resolve_stream
from neural_mi.data.offsets import plan_by_offsets, spec_geometry
from neural_mi.data.rows import PHASES_KEY, record_rows, row_geometry
from neural_mi.defaults import setting, stream_processing
from neural_mi.messages import logger
from neural_mi.models.io import with_model_labels
from neural_mi.analysis.task import Task, make_task
from neural_mi.units import mi_report_units


def pair_plan(x, y, params: Dict[str, Any]) -> RowPlan:
    """The plan of the pair that a producer receives: a plan as it is, raw streams that each task windows
    with the processors in ``params``, or rows built already, of which a task keeps one in every phase
    when a stride thins them and they shift (``_row_phases``)."""
    if isinstance(x, RowPlan):
        return x
    if params.get('processor_type_x') is not None and getattr(x, 'ndim', None) != 3:
        # Y without a processor or settings of its own reads with X's (defaults.stream_processing).
        kind_x, params_x = params.get('processor_type_x'), params.get('processor_params_x') or {}
        kind_y, params_y = stream_processing(params.get('processor_type_y'), params.get('processor_params_y'),
                                             kind_x, params_x, y)
        streams = OrderedDict(x=resolve_stream(x, params.get('x_time'), kind_x, params_x))
        if y is not None:
            streams['y'] = resolve_stream(y, params.get('y_time'), kind_y, params_y)
        return RowPlan(streams, shift=setting(params, 'shift_windows'))
    streams = OrderedDict(x=Stream(x))
    if y is not None:
        streams['y'] = Stream(y)
    return RowPlan(streams, phases=int(params.get(PHASES_KEY) or 1), row_geometry=row_geometry(params))


def offsets_of(kind: QuantityKind, parameters: Dict[str, Any], with_w: bool = False) -> Dict[str, Any]:
    """The offsets of ``kind`` at the windows of ``parameters``, as a spec for
    :func:`neural_mi.data.offsets.plan_by_offsets`. A kind whose offsets take a conditioning stream (transfer
    entropy) conditions on W when ``with_w`` says that the call gives one."""
    windows = {name: value for name, value in parameters.items() if name not in ('stride', 'bidirectional')}
    if 'conditioned_on_w' in inspect.signature(kind.offsets).parameters:
        windows['conditioned_on_w'] = with_w
    return kind.offsets(**windows)


def offsets_plan(series: Dict[str, Any], kind: QuantityKind, parameters: Dict[str, Any], params: Dict[str, Any],
                 kinds: Optional[Dict[str, str]] = None) -> Tuple[RowPlan, Dict[str, Any]]:
    """The plan of the rows that ``kind`` defines by time offsets on the ``series`` of its streams, and the
    parameters that its tasks read: the second case of the plan of a call, beside :func:`pair_plan`.

    The rows come from the one builder of rows by offset (:func:`neural_mi.data.offsets.plan_by_offsets`) with
    the offsets of the kind (:func:`offsets_of`) and the stride of ``parameters``. ``kinds`` gives the kind of the
    rows of each series. The parameters record the geometry of the rows. Rows that a stride thins and that shift
    under ``shift_windows`` are built at every step. Each task keeps one of them in every ``stride`` at a phase
    drawn each epoch, and the parameters then record these phases as well.
    """
    stride = int(parameters.get('stride') or 1)
    params = dict(params)
    shift = bool(params.get('shift_windows'))
    spec = offsets_of(kind, parameters, 'w' in series)
    plan = plan_by_offsets(series, spec, stride, shift, kinds)
    record_rows(params, spec_geometry(spec, stride))
    if stride > 1 and shift:
        params[PHASES_KEY] = stride
    return plan, params


def grid_tasks(rows, params: Dict[str, Any], grid: Optional[Dict[str, List]] = None, *,
               term: bool = False) -> List[Task]:
    """One training task (:class:`neural_mi.analysis.task.Task`) on ``rows`` for each point of ``grid``, with the
    point's settings. ``term`` marks the term of a quantity of several terms.

    The seeds of a task come from its repeat (``run_id``) and its role (neural_mi/seeds.py). Its place in the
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
        term_params = with_model_labels(params, component=term.key) if several else dict(params)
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


def combine_results(kind: QuantityKind, results: Dict[str, List[Dict[str, Any]]], *,
                    warn: bool = False) -> Dict[str, Any]:
    """The repeats of ``kind`` combined from the task results of its terms (:func:`estimate_terms`), by the
    rule of :func:`neural_mi.analysis.quantity.combine_terms`. With ``warn`` it warns about the terms that
    failed or learned nothing."""
    return combine_terms([(term.label, term.key, results.get(term.key) or [], term.sign) for term in kind.terms],
                         quantity_name=kind.label, warn=warn)


def report_combination(kind: QuantityKind, combined: Dict[str, Any], params: Dict[str, Any],
                       raw_key: str = 'mi_raw') -> None:
    """Log the terms of a combined quantity (:func:`combine_terms`) and warn when the combination cannot be read
    as it stands (:func:`warn_combination`). ``raw_key`` is where the caller keeps the measured value."""
    means, value = combined['means'], combined['value']
    amp = amplification_factor([means[term.key] for term in kind.terms], value)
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


def rung_of(kind: QuantityKind, results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """One rung of the ladder of ``kind`` from the task results of its terms: the terms combined
    (:func:`combine_results`) and read as a rung (:func:`neural_mi.analysis.quantity.rung`).

    A rung is one point of the ladder and never the reported result, so its combination gives no warning. A
    term that failed makes the rung NaN. The fit leaves such a rung out."""
    combined = combine_results(kind, results)
    raw = {**combined['means'], **{term.raw: results[term.key] for term in kind.terms}}
    return rung(raw, tuple((term.key, term.sign) for term in kind.terms), joint=kind.joint_term.raw)
