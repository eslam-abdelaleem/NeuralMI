# neural_mi/analysis/estimate.py
"""The one function that trains the terms of a quantity.

A quantity is estimated from the terms of its kind (neural_mi/analysis/quantity.py). :func:`estimate_terms`
trains every term on the rows of one row plan, once for every point of a grid, and returns the task results of
each term. All the tasks go to the runner in one list, so the workers serve the terms and the points together.
Every term of a repeat shares the role and the seed of its repeat (neural_mi/seeds.py), so the order in which the
tasks train changes no number.

:func:`report_combination` gives the log line and the warnings of a combined quantity, and :func:`terms_rung`
is one rung of the ladder of a quantity of several terms.
"""
import math
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from neural_mi.analysis.grid import _product, merge_grid_values
from neural_mi.analysis.quantity import (QUANTITIES, QuantityKind, amplification_factor, combine_terms, rung,
                                         warn_combination)
from neural_mi.analysis.runner import run_tasks
from neural_mi.data.arrays import _ensure_cpu
from neural_mi.data.plan import Roles, RowPlan, Stream, TermRows
from neural_mi.data.rows import PHASES_KEY, row_geometry
from neural_mi.defaults import setting
from neural_mi.messages import logger
from neural_mi.models.embeddings import ENCODERS
from neural_mi.models.io import with_model_labels
from neural_mi.units import mi_report_units


def pair_plan(x, y, params: Dict[str, Any]) -> RowPlan:
    """The plan of the pair that a producer receives: a plan as it is, raw streams that each task windows
    with the processors in ``params``, or rows built already, of which a task keeps one in every phase
    when a stride thins them and they shift (``_row_phases``)."""
    if isinstance(x, RowPlan):
        return x
    if params.get('processor_type_x') is not None and getattr(x, 'ndim', None) != 3:
        return RowPlan.of_pair(x, y, params)
    streams = OrderedDict(x=Stream(x))
    if y is not None:
        streams['y'] = Stream(y)
    return RowPlan(streams, phases=int(params.get(PHASES_KEY) or 1), row_geometry=row_geometry(params))


def grid_tasks(x, y, params: Dict[str, Any], grid: Optional[Dict[str, List]] = None) -> List[tuple]:
    """One training task for each point of ``grid``: the data, the point's parameters and the task's label.

    The seeds of a task come from its repeat (``run_id``) and its role (neural_mi/seeds.py). Its place in the
    grid plays no part. A grid that asks for an encoder with a time axis is refused for an X that has none.
    """
    tasks = []
    run_id_base = str(uuid.uuid4())
    # Rows of a plan carry their own time axis, as do rows that a processor built before the call.
    preprocessed = isinstance(x, TermRows) or bool(
        params.get('processor_params_x', {}) and params.get('processor_params_x', {}).get('preprocessed', False))
    for i_combo, point in enumerate(_product(grid or {})):
        model = point.get('embedding_model', setting(params, 'embedding_model'))
        processor = point.get('processor_type_x', params.get('processor_type_x', None))
        if (not preprocessed and processor is None
                and getattr(ENCODERS.get(str(model).lower()), 'needs_time_axis', False)):
            raise ValueError(
                f"sweep_grid contains embedding_model='{model}'. That encoder needs a time "
                f"axis. X has no processor and so no time axis. Remove '{model}' from the "
                f"sweep or set Processing(x=...) to a windowed processor."
            )
        # Each network saved from a grid is named by its grid values.
        task_params = with_model_labels(merge_grid_values(params, point), **point)
        # Tensors must be on CPU before crossing the process boundary.
        tasks.append((_ensure_cpu(x), _ensure_cpu(y), task_params.copy(), f"{run_id_base}_c{i_combo}"))
    logger.debug(f"Created {len(tasks)} tasks for the sweep.")
    return tasks


def estimate_terms(plan: RowPlan, quantity, params: Dict[str, Any], grid: Optional[Dict[str, List]] = None,
                   n_workers: Optional[int] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Train every term of ``quantity`` on the rows of ``plan``, for every point of ``grid``.
    Return the task results by term key, in the order of the grid.

    ``quantity`` is a kind of ``QUANTITIES`` or its name. Each term reads its streams of the plan
    (``TermRows``). The network of a term of a quantity of several terms is labelled with the term
    (``component``) and marked as such a term, so that a pair on its X side gets one encoder for each part.
    A term that failed in every repeat is refused, because the quantity then has no value.
    """
    kind = quantity if isinstance(quantity, QuantityKind) else QUANTITIES[quantity]
    several = len(kind.terms) > 1
    tasks, sizes = [], []
    for term in kind.terms:
        term_params = ({**with_model_labels(params, component=term.key), '_difference_term': True}
                       if several else dict(params))
        term_tasks = grid_tasks(TermRows(plan, Roles(x=term.x, y=term.y)), None, term_params, grid)
        tasks.extend(term_tasks)
        sizes.append(len(term_tasks))
    if several:
        logger.info(f"{kind.label}: estimating " + ", ".join(f"I({term.label})" for term in kind.terms) + "...")
    results = run_tasks(tasks, n_workers=n_workers, desc=kind.label, show_progress=setting(params, 'show_progress'))
    by_term, start = {}, 0
    for term, size in zip(kind.terms, sizes):
        by_term[term.key] = results[start:start + size]
        start += size
        if several and not any('train_mi' in r for r in by_term[term.key]):
            raise RuntimeError(f"{kind.label}: all I({term.label}) runs failed, no valid train_mi values.")
    return by_term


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


def terms_rung(plan: RowPlan, _y, params: Dict[str, Any], sweep_grid: Optional[Dict[str, List]] = None,
               quantity: str = 'conditional') -> Dict[str, Any]:
    """One rung of the ladder of ``quantity``: its terms trained on the rows of one chunk, ``plan``, and combined
    (:func:`neural_mi.analysis.quantity.rung`).

    The ladder runs its rungs as tasks of the runner, so the function is module-level. The terms of a rung
    train in sequence inside its task, because the ladder takes the workers (``workers_for``).
    """
    kind = QUANTITIES[quantity]
    return rung_of(kind, estimate_terms(plan, kind, params, sweep_grid))


def rung_of(kind: QuantityKind, results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """One rung of the ladder of ``kind`` from the task results of its terms: the terms combined
    (:func:`combine_results`) and read as a rung (:func:`neural_mi.analysis.quantity.rung`)."""
    combined = combine_results(kind, results, warn=True)
    raw = {**combined['means'], **{term.raw: results[term.key] for term in kind.terms}}
    return rung(raw, tuple((term.key, term.sign) for term in kind.terms), joint=kind.joint_term.raw)
