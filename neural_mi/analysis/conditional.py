# neural_mi/analysis/conditional.py
"""Implements conditional mutual information (CMI) estimation.

CMI between X and Y given W is computed by the chain-rule difference:
    I(X; Y | W) = I(X, W; Y) - I(W; Y)

Both terms are estimated independently using ``ParameterSweep``, so the
existing MI machinery (estimators, critics, augmentation) is reused verbatim.
They read one plan of X, W and Y (:mod:`neural_mi.data.plan`), the joint term
the pair (X, W) and the conditioning term W, so both terms train and are
evaluated on the same rows.
"""
from typing import Any, Dict, Optional

from neural_mi.analysis.quantity import QUANTITIES, amplification_factor, combined_spread, rung
from neural_mi.analysis.sweep import _joint_marginal_difference
from neural_mi.data.plan import Roles, RowPlan, TermRows


def run_conditional_mi(
    plan: RowPlan,
    base_params: Dict[str, Any],
    sweep_grid: Optional[Dict[str, Any]] = None,
    n_workers: int = 1,
) -> Dict[str, Any]:
    """Estimates conditional mutual information I(X; Y | W).

    Uses the chain-rule identity:
        I(X; Y | W) = I(XW; Y) - I(W; Y)

    Both component MI values are estimated via ``ParameterSweep`` with the
    same ``base_params``, so all hyperparameters (estimator, critic, embedding,
    training schedule) are shared, and on the same rows: each term selects its
    streams from ``plan``.

    Parameters
    ----------
    plan : RowPlan
        The plan of the streams ``'x'``, ``'w'`` and ``'y'``.
    base_params : Dict[str, Any]
        Fixed parameters for the MI estimator. Passed to both sweep runs.
    sweep_grid : Dict[str, List], optional
        Optional hyperparameter grid, e.g. ``{'run_id': range(5)}``.
    n_workers : int, optional
        Number of parallel workers. Defaults to 1. The joint term's X is the
        pair (X, W), each part on a branch of its own.

    Returns
    -------
    Dict[str, Any]
        ``'cmi_estimate'``, the point estimate of I(X;Y|W). Under the key of each term
        (``QUANTITIES['conditional'].terms``) its mean estimate, and under its ``raw`` key its task results.
        ``'amplification_factor'``, ``(|I(X,W;Y)| + |I(W;Y)|) / |CMI|``
        (:func:`neural_mi.analysis.quantity.amplification_factor`). ``'mi_estimate_std'``, the spread of the
        difference over the repeats.
    """
    kind = QUANTITIES['conditional']
    joint, marginal = kind.terms
    cmi, mi_joint, mi_marginal, results_joint, results_marginal, per_run = _joint_marginal_difference(
        TermRows(plan, Roles(x=joint.x)), None, TermRows(plan, Roles(x=marginal.x)), None,
        base_params, sweep_grid, n_workers,
        quantity_name=kind.label, joint_label=joint.label, marginal_label=marginal.label,
        joint_key=joint.key, marginal_key=marginal.key,
    )
    return {
        'cmi_estimate': cmi,
        joint.key: mi_joint,
        marginal.key: mi_marginal,
        'amplification_factor': amplification_factor([mi_joint, mi_marginal], cmi),
        'mi_estimate_std': combined_spread(per_run, (joint.sign, marginal.sign)),
        joint.raw: results_joint,
        marginal.raw: results_marginal,
    }


def _cmi_rigorous_scalar(plan, _y, bp, sweep_grid=None) -> dict:
    """Top-level, picklable ``scalar_fn`` for rigorous bias correction of CMI.

    ``run_rigorous_scalar_analysis`` dispatches many of these (one per
    gamma-chunk) to a multiprocessing pool when ``n_workers > 1``, must be
    a module-level function (not a closure) to be picklable, and always runs
    with ``n_workers=1`` internally to avoid nested pools, matching the
    outer-loop-gets-workers / inner-loop-sequential convention used for
    dimensionality-mode splits. ``plan`` is the chunk's plan
    (:meth:`neural_mi.data.plan.RowPlan.cut`), whose rows both terms read.
    """
    raw = run_conditional_mi(plan, bp, sweep_grid=sweep_grid, n_workers=1)
    kind = QUANTITIES['conditional']
    return rung(raw, tuple((term.key, term.sign) for term in kind.terms), joint=kind.joint_term.raw)
