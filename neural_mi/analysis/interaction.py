# neural_mi/analysis/interaction.py
"""Implements interaction information (a three-population quantity).

Interaction information measures how much shared information between X and Y
changes once a third population W is also observed:

    II = I(X, W; Y) - I(X; Y) - I(W; Y)

Unlike every other quantity in this taxonomy, this is not a single
conditional-MI call. It's three separate MI estimates combined by a
formula. The three-way orchestration is new; the underlying estimation
machinery (``ParameterSweep``, the joint/marginal-difference pattern) is
reused verbatim from ``analysis/sweep.py``/``analysis/conditional.py``.
"""
import math
from typing import Dict, Any, Optional

from neural_mi.analysis.quantity import (QUANTITIES, amplification_factor, combine_terms, combined_spread,
                                         rung, warn_combination)
from neural_mi.analysis.sweep import ParameterSweep, _joint_marginal_difference
from neural_mi.data.plan import Roles, RowPlan, TermRows
from neural_mi.messages import logger
from neural_mi.models.io import with_model_labels
from neural_mi.units import mi_report_units


def _train_single_term(
    x, y, base_params: Dict[str, Any],
    sweep_grid: Optional[Dict[str, Any]], n_workers: int,
    *, quantity_name: str, label: str,
) -> list:
    """Train one term on its own with ``ParameterSweep`` and return its task results.

    The single-term counterpart to ``_joint_marginal_difference``'s
    joint/marginal pair, needed here for interaction information's
    standalone I(W;Y) term, which isn't itself a difference of two sweeps.
    The caller combines the terms (:func:`neural_mi.analysis.quantity.combine_terms`).
    """
    logger.info(f"{quantity_name}: estimating I({label})...")
    sweep = ParameterSweep(x_data=x, y_data=y, base_params=base_params.copy())
    results = sweep.run(sweep_grid=sweep_grid or {}, n_workers=n_workers)
    if not any('train_mi' in r for r in results):
        raise RuntimeError(f"{quantity_name}: all I({label}) runs failed, no valid train_mi values.")
    return results


def run_interaction_information(
    plan: RowPlan,
    base_params: Dict[str, Any],
    sweep_grid: Optional[Dict[str, Any]] = None,
    n_workers: int = 1,
) -> Dict[str, Any]:
    """Estimates interaction information II = I(X,W;Y) - I(X;Y) - I(W;Y).

    Reuses ``_joint_marginal_difference`` once for the (joint=XW, marginal=X)
    pair, which yields both I(X,W;Y) and I(X;Y) for free, plus one standalone
    ``_train_single_term`` call for I(W;Y), three sweeps total, not four,
    avoiding a redundant recomputation of I(X;Y). The three are combined repeat
    by repeat by :func:`neural_mi.analysis.quantity.combine_terms`. Every term
    selects its streams from ``plan``, so all three read the same rows.

    Parameters
    ----------
    plan : RowPlan
        The plan of the streams ``'x'``, ``'w'`` and ``'y'``. The joint term
        reads the pair (W, X): the rest of X beside the conditioning set of
        the difference I(X,W;Y) - I(X;Y), which is X.
    base_params : Dict[str, Any]
        Fixed parameters for the MI estimator. Passed to all three sweeps.
    sweep_grid : Dict[str, List], optional
        Optional hyperparameter grid, e.g. ``{'run_id': range(5)}``.
    n_workers : int, optional
        Number of parallel workers. Defaults to 1.

    Returns
    -------
    Dict[str, Any]
        ``'interaction_info'``, the point estimate of II. Under the key of each term
        (``QUANTITIES['interaction'].terms``) its mean estimate, and under its ``raw`` key its task results.
        ``'amplification_factor'``, ``(|I(X,W;Y)| + |I(X;Y)| + |I(W;Y)|) / |II|``. Interaction information
        combines three separately trained estimates, so it amplifies the error of a term more readily than a
        difference of two (:func:`neural_mi.analysis.quantity.amplification_factor`). ``'mi_estimate_std'``,
        the spread of II over the repeats.
    """
    kind = QUANTITIES['interaction']
    joint, pair, single = kind.terms
    _, _, _, raw_joint, raw_pair, _ = _joint_marginal_difference(
        TermRows(plan, Roles(x=joint.x)), None, TermRows(plan, Roles(x=pair.x)), None,
        base_params, sweep_grid, n_workers,
        quantity_name=kind.label, joint_label=joint.label, marginal_label=pair.label,
        joint_key=joint.key, marginal_key=pair.key,
        reported=False,
    )
    raw_single = _train_single_term(
        TermRows(plan, Roles(x=single.x)), None,
        {**with_model_labels(base_params, component=single.key), '_difference_term': True},
        sweep_grid, n_workers,
        quantity_name=kind.label, label=single.label,
    )
    raws = {joint.key: raw_joint, pair.key: raw_pair, single.key: raw_single}

    # The three terms are combined repeat by repeat, by the rule every combined
    # quantity follows: a repeat in which any of them failed has no value.
    combined = combine_terms([(term.label, term.key, raws[term.key], term.sign) for term in kind.terms],
                             quantity_name=kind.label, warn=True)
    ii = combined['value']
    means = combined['means']
    _scale, _units = mi_report_units(base_params)
    logger.info(f"{kind.label}: " + ", ".join(f"I({term.label})={means[term.key] * _scale:.4f}" for term in kind.terms)
                + f", {kind.symbol}={ii * _scale:.4f} {_units}.")
    if not math.isnan(ii):
        warn_combination(kind.label, ii, (joint.label, means[joint.key], joint.key),
                         [(term.label, means[term.key], term.key) for term in (pair, single)],
                         base_params, signed=kind.signed)

    return {
        'interaction_info': ii,
        **{term.key: means[term.key] for term in kind.terms},
        'amplification_factor': amplification_factor([means[term.key] for term in kind.terms], ii),
        'mi_estimate_std': combined_spread(combined['per_run'], tuple(term.sign for term in kind.terms)),
        **{term.raw: raws[term.key] for term in kind.terms},
    }


def _ii_rigorous_scalar(plan, _y, bp, sweep_grid=None) -> dict:
    """Top-level, picklable ``scalar_fn`` for rigorous bias correction of
    interaction information.

    ``run_rigorous_scalar_analysis`` dispatches many of these (one per
    gamma-chunk) to a multiprocessing pool when ``n_workers > 1``, must be
    a module-level function (not a closure) to be picklable, and always runs
    with ``n_workers=1`` internally to avoid nested pools, matching
    ``_cmi_rigorous_scalar``'s convention. ``plan`` is the chunk's plan.
    """
    raw = run_interaction_information(plan, bp, sweep_grid=sweep_grid, n_workers=1)
    kind = QUANTITIES['interaction']
    return rung(raw, tuple((term.key, term.sign) for term in kind.terms), joint=kind.joint_term.raw)
