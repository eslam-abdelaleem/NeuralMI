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
from neural_mi.analysis.estimate import estimate_terms
from neural_mi.analysis.quantity import QUANTITIES, te_spec
from neural_mi.data.offsets import plan_by_offsets, spec_geometry, validate_stride
from neural_mi.data.rows import PHASES_KEY, kept_rows, record_rows
from neural_mi.messages import logger


def transfer_plan(series: Dict[str, Any], params: Dict[str, Any], history_window: int, prediction_horizon: int = 1,
                  stride: int = 1, kinds: Optional[Dict[str, str]] = None, reverse: bool = False):
    """The plan of the histories of transfer entropy on the raw ``series``, and the parameters that its tasks read.

    The histories come from the one builder of rows by offset (:func:`neural_mi.data.offsets.plan_by_offsets`)
    with the offsets of :func:`neural_mi.analysis.quantity.te_spec`. A series ``'w'`` joins the conditioning
    set. ``reverse`` swaps the roles of X and Y. The parameters record the geometry of the rows. Rows that a
    stride thins and that shift under ``shift_windows`` are built at every step. Each task keeps one of them in
    every ``stride`` at a phase drawn each epoch. The parameters then record these phases as well.
    """
    stride = validate_stride(stride, 'transfer entropy')
    params = dict(params)
    shift = bool(params.get('shift_windows'))
    source, target = ('y', 'x') if reverse else ('x', 'y')
    spec = te_spec(history_window, prediction_horizon, source=source, target=target, conditioned_on_w='w' in series)
    plan = plan_by_offsets(series, spec, stride, shift, kinds)
    record_rows(params, spec_geometry(spec, stride))
    if stride > 1 and shift:
        params[PHASES_KEY] = stride
    return plan, params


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
    series = {'x': x_data, 'y': y_data, **({'w': w_data} if w_data is not None else {})}
    plan, base_params = transfer_plan(series, base_params, history_window, prediction_horizon, stride, kinds)
    n_samples = kept_rows(len(plan), base_params)
    logger.info(f"Transfer Entropy: {n_samples} valid samples.")

    forward = QUANTITIES['transfer_entropy']
    results = estimate_terms(plan, forward, base_params, sweep_grid, n_workers)
    raw = {term.raw: results[term.key] for term in forward.terms}
    if bidirectional:
        reverse = QUANTITIES[forward.reverse]
        logger.info(f"Transfer Entropy (bidirectional): estimating {reverse.label}...")
        # The same offsets with the roles of X and Y swapped, on the same rows.
        back, _ = transfer_plan(series, base_params, history_window, prediction_horizon, stride, kinds,
                                reverse=True)
        back_results = estimate_terms(back, reverse, base_params, sweep_grid, n_workers)
        raw.update({term.raw: back_results[term.key] for term in reverse.terms})
    return {**raw, 'n_samples': n_samples}
