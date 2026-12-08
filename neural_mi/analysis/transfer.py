# neural_mi/analysis/transfer.py
"""Implements transfer entropy (TE) estimation.

Transfer entropy from X to Y is the conditional MI of Y's future given its
joint past with X, over Y's past alone:

    TE(X→Y) = I(y_future ; x_past | y_past)
             = I(x_past, y_past ; y_future) - I(y_past ; y_future)

The histories come from the raw series through the one builder of rows by
offset (:func:`neural_mi.data.offsets.plan_by_offsets`), with the offsets of
:func:`neural_mi.analysis.quantity.te_spec`, set by ``history_window`` and ``prediction_horizon``.
Both terms train with :func:`neural_mi.analysis.estimate.estimate_terms`.
"""
import torch
from typing import Dict, Any, Optional

from neural_mi.defaults import default_of
from neural_mi.analysis.estimate import estimate_terms, rung_of
from neural_mi.analysis.quantity import QUANTITIES, te_spec
from neural_mi.data.offsets import plan_by_offsets, spec_geometry, validate_stride
from neural_mi.data.rows import PHASES_KEY, kept_rows, record_rows
from neural_mi.messages import logger


def run_transfer_entropy(
    x_data: torch.Tensor,
    y_data: torch.Tensor,
    base_params: Dict[str, Any],
    history_window: int,
    prediction_horizon: int = 1,
    sweep_grid: Optional[Dict[str, Any]] = None,
    n_workers: Optional[int] = None,
    bidirectional: bool = default_of('bidirectional'),
    w_data: Optional[torch.Tensor] = None,
    stride: int = 1,
    kinds: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Train the terms of transfer entropy TE(X→Y), and with ``bidirectional`` those of TE(Y→X).

    TE(X→Y) = I(x_past, y_past ; y_future) - I(y_past ; y_future). The histories come from the raw series
    through the one builder of rows by offset, as one row plan of the three groups of
    :func:`neural_mi.analysis.quantity.te_spec` (:func:`neural_mi.data.offsets.plan_by_offsets`). The other
    direction reads a second plan with the roles of X and Y swapped. Every term trains through
    :func:`neural_mi.analysis.estimate.estimate_terms`, and the caller combines the terms.

    Parameters
    ----------
    x_data, y_data : torch.Tensor
        The raw series of X and Y, of shape ``(T, n_channels)``.
    base_params : Dict[str, Any]
        Fixed parameters for the MI estimator. ``embedding_model`` should be
        compatible with temporal data, such as ``'tcn'``.
    history_window : int
        Number of past samples to use as the history context.
    prediction_horizon : int, optional
        Number of future samples to predict. Defaults to 1.
    sweep_grid : Dict[str, List], optional
        Optional hyperparameter grid passed to every term.
    n_workers : int, optional
        Number of parallel workers.
    bidirectional : bool, optional
        If True, also train the terms of TE(Y→X).
    w_data : torch.Tensor, optional
        The raw series of a third signal W. Its history joins the conditioning
        set of both terms, which gives conditional transfer entropy
        TE(X→Y|W) = I(y_future; x_past | y_past, w_past).
    stride : int, optional
        One history in every ``stride`` steps.
    kinds : Dict[str, str], optional
        The kind of the rows of each series, from which each group of histories
        takes the kind that decides how its encoder scales it.

    Returns
    -------
    Dict[str, Any]
        The task results of each term under its ``raw`` key (``QUANTITIES['transfer_entropy']`` and, with
        ``bidirectional``, ``QUANTITIES['transfer_entropy_reverse']``), and ``'n_samples'``, the number of
        histories that every term trains on.
    """
    stride = validate_stride(stride, 'transfer entropy')
    series = {'x': x_data, 'y': y_data, **({'w': w_data} if w_data is not None else {})}
    with_w = w_data is not None
    base_params = dict(base_params)
    # Rows a stride thins shift under shift_windows: built at every step, of
    # which each task keeps one in every stride at a phase drawn each epoch.
    shift = bool(base_params.get('shift_windows'))
    phases = stride if stride > 1 and shift else 1
    spec = te_spec(history_window, prediction_horizon, conditioned_on_w=with_w)
    plan = plan_by_offsets(series, spec, stride, shift, kinds)
    record_rows(base_params, spec_geometry(spec, stride))
    if phases > 1:
        base_params[PHASES_KEY] = phases
    n_samples = kept_rows(len(plan), base_params)
    logger.info(f"Transfer Entropy: {n_samples} valid samples.")

    forward = QUANTITIES['transfer_entropy']
    results = estimate_terms(plan, forward, base_params, sweep_grid, n_workers)
    raw = {term.raw: results[term.key] for term in forward.terms}
    if bidirectional:
        reverse = QUANTITIES[forward.reverse]
        logger.info(f"Transfer Entropy (bidirectional): estimating {reverse.label}...")
        # The same offsets with the roles of X and Y swapped, on the same rows.
        back = plan_by_offsets(series, te_spec(history_window, prediction_horizon, source='y', target='x',
                                               conditioned_on_w=with_w), stride, shift, kinds)
        back_results = estimate_terms(back, reverse, base_params, sweep_grid, n_workers)
        raw.update({term.raw: back_results[term.key] for term in reverse.terms})
    return {**raw, 'n_samples': n_samples}


def _te_rigorous_scalar(x_s, y_s, bp, sweep_grid=None, history_window=None,
                        prediction_horizon=1, w_data=None, stride=1, kinds=None) -> dict:
    """Top-level, picklable ``scalar_fn`` for rigorous bias correction of TE.

    ``run_rigorous_scalar_analysis`` dispatches many of these (one per
    gamma-chunk) to a multiprocessing pool when ``n_workers > 1``, must be
    a module-level function (not a closure) to be picklable, and always runs
    with ``n_workers=1`` internally to avoid nested pools, matching the
    outer-loop-gets-workers / inner-loop-sequential convention used for
    dimensionality-mode splits.

    ``w_data`` arrives here already sliced to this gamma-chunk's samples (via
    ``run_rigorous_scalar_analysis``'s ``extra_data`` mechanism), not the full
    signal, forwarded straight through to ``run_transfer_entropy``.

    A rung estimates the direction from X to Y only. The ladder extrapolates
    that direction, so the networks of the reverse direction are not trained.
    """
    raw = run_transfer_entropy(
        x_s, y_s, bp,
        history_window=history_window,
        prediction_horizon=prediction_horizon,
        sweep_grid=sweep_grid,
        bidirectional=False,
        w_data=w_data,
        stride=stride,
        kinds=kinds,
    )
    kind = QUANTITIES['transfer_entropy']
    return rung_of(kind, {term.key: raw[term.raw] for term in kind.terms})
