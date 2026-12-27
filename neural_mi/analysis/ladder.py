# neural_mi/analysis/ladder.py
"""The rigorous correction: the gamma ladder of a quantity and its fit.

The correction estimates a quantity on smaller and smaller chunks of the rows. At each value of gamma the rows
are cut into gamma chunks. The estimate of the quantity on one chunk is a rung. The rungs of one configuration
and repeat form its ladder. :func:`ladder_tasks` builds the rungs of every configuration and repeat of a grid,
and :func:`neural_mi.analysis.estimate.estimates` trains them in one list. :func:`fit_ladder` fits the rungs of
one ladder as a line in gamma and extrapolates the line to gamma = 0, the limit of infinite data. Each network reports its ``train_mi`` (its
value on the training rows at the epoch that its held-out curve chose), as in every other analysis.
"""
import warnings
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

from neural_mi.analysis.grid import CONFIG_KEY, merge_grid_values, split_grid
from neural_mi.analysis.quantity import QuantityKind, rung_of
from neural_mi.data.plan import RowPlan, TermRows
from neural_mi.data.rows import Roles
from neural_mi.data.rows import kept_rows, rows_in_time
from neural_mi.defaults import default_of, setting
from neural_mi.estimators import has_log_n_ceiling, trains_network
from neural_mi.exceptions import InsufficientDataError
from neural_mi.messages import logger, user_stacklevel
from neural_mi.models.io import with_model_labels
from neural_mi.analysis.task import make_task
from neural_mi.seeds import generator as seed_generator
from neural_mi.training.split import rows_to_fill_a_batch


# The values of a fit that a row of a rigorous result reports for each repeat (estimate._fit_row).
FIT_KEYS = (
    'estimate_error', 'estimate_prediction_error', 'slope', 'is_reliable', 'is_linear',
    'has_enough_fit_points', 'curvature_coefficient', 'curvature_se', 'curvature_t',
    'curvature_slope', 'has_large_residual', 'has_high_leverage', 'r_squared',
    'max_residual', 'leverage', 'n_chunks_used', 'chunk_method',
    'n_tasks', 'saturated_gammas', 'n_zero_chunks', 'n_unresolved_chunks',
)
# The diagnostics of each value of gamma that a fit gives, which details[config_id] keeps for each repeat: the
# spread of the chunks and the mean ceiling, in the reported units, and the mean saturation.
PER_GAMMA_KEYS = ('per_gamma_train_mi_spread', 'per_gamma_ceiling_mi', 'per_gamma_saturation')
# The curvature of a fit without a quadratic in gamma.
_NO_CURVATURE = {'curvature_coefficient': float('nan'), 'curvature_se': float('nan'), 'curvature_t': float('nan'),
                 'curvature_slope': float('nan')}


# ---------------------------------------------------------------------------
# Internal bias-correction helpers
# ---------------------------------------------------------------------------

def _find_linear_region(group: pd.DataFrame, max_fit_curvature_t: float,
                         min_fit_points: int) -> Tuple[List[int], bool, Dict[str, float]]:
    """Finds the linear region of the MI vs. gamma plot.

    Theory: MI_estimated(N/gamma) ≈ I_true + (a/N) * gamma, so MI is linear
    in gamma (the number of data subsets).  This function iteratively removes
    the largest gamma values (smallest data chunks, most bias) and re-fits a
    quadratic model in gamma until the quadratic term is no longer
    statistically distinguishable from zero.

    **Why a t-test on the curvature.**  The test is
    ``|a2| / SE(a2) < max_fit_curvature_t``: is the quadratic coefficient
    large compared with its own uncertainty?  Comparing the curvature with the
    slope (``|a2/a1| < delta``) divides by a quantity that goes to zero exactly
    when the data are cleanest. Measured, that ratio declared linearity on
    linear data only 67% of the time, at a rate set by the amount of bias (79%
    near zero bias, 100% at strong bias) and not by how linear the relation
    was, and it accepted visibly curved data when a large slope masked the
    curvature.  Normalising by ``SE(a2)`` is scale-free, needs no knowledge of
    the MI scale, and is the standard nested-model comparison; it declares
    linearity on linear data 100% of the time and still refuses curved data.

    The dependent variable is ``train_mi`` (the training-partition MI at the
    best-generalising checkpoint).  Extrapolating to gamma → 0 gives I_true.

    Returns
    -------
    gammas_to_fit : list of int
        The retained gamma values.
    converged : bool
        True if the curvature criterion was actually satisfied on the returned
        set.  False means no linear region was found; the returned set is then
        the smallest the search is permitted to consider (``min_fit_points``,
        or the full set when that is already smaller), and it has *not* been
        validated as linear.  The search never shrinks below
        ``min_fit_points``, so a returned set is never smaller than the floor
        purely as an artefact of the search.
    fit_stats : dict
        The quadratic-fit quantities the decision was made on, for the returned
        set: ``curvature_coefficient`` (a2), ``curvature_se`` (SE of a2),
        ``curvature_t`` (the test statistic), and ``curvature_slope`` (a1).
        Reported so the verdict can be audited instead of taken on trust.
    """
    gammas_to_fit = sorted(group['gamma'].unique())
    converged = False
    fit_stats = dict(_NO_CURVATURE)
    while True:
        # A quadratic in gamma needs at least three distinct gamma values.
        if len(gammas_to_fit) < 3:
            break
        subset = group[group['gamma'].isin(gammas_to_fit)].copy()
        if len(subset) < 3:
            break
        weights = 1 / subset['gamma'].map(subset['gamma'].value_counts())
        X_quad = sm.add_constant(np.vstack([subset['gamma'], subset['gamma']**2]).T)
        model_quad = sm.WLS(subset['train_mi'], X_quad, weights=weights).fit()
        _, a1, a2 = model_quad.params
        # bse is a pandas Series labelled ['const', 'x1', 'x2'] when endog is a
        # Series, so bse[2] is a *label* lookup that only worked on pandas < 2.0
        # via the positional fallback.  Go through numpy to index by position on
        # every pandas version.
        se_a2 = float(np.asarray(model_quad.bse)[2])
        # Is the quadratic term large relative to its OWN uncertainty?  Not
        # relative to the slope, which vanishes on exactly the clean data this
        # check should be accepting.
        t_stat = abs(a2 / se_a2) if se_a2 > 0 else float('inf')
        fit_stats = {'curvature_coefficient': float(a2), 'curvature_se': float(se_a2),
                     'curvature_t': float(t_stat), 'curvature_slope': float(a1)}
        if t_stat < max_fit_curvature_t:
            converged = True
            break
        # Stop at the floor instead of stepping past it.  Popping here would
        # return a set one shorter than the minimum, which was never tested for
        # curvature and which the caller's own length check then rejects.
        if len(gammas_to_fit) <= min_fit_points:
            break
        gammas_to_fit.pop(-1)
    return gammas_to_fit, converged, fit_stats


def _extrapolate_mi(group: pd.DataFrame, gammas_to_fit: List[int],
                     confidence_level: float) -> tuple:
    """Extrapolates MI to infinite data limit (gamma→0, i.e. 1/N→0).

    Theory: MI ≈ I_true + (a/N) * gamma, so MI is linear in gamma.
    Fits ``train_mi = intercept + slope * gamma`` via WLS and returns
    ``(intercept, estimate_error, estimate_prediction_error, slope)``.

    The extrapolation point is gamma=0 (i.e. the infinite-data limit),
    where ``MI = intercept = I_true``.

    Two uncertainty intervals are computed at the extrapolation point
    (``gamma = 0``):

    **Confidence interval** (``estimate_error``, default reported)
        Uncertainty in the *fitted mean* at the extrapolation point.  This is
        the correct interval to report when you want to quantify how well the
        bias-corrected MI estimate is determined by the data.  It only reflects
        uncertainty in the regression coefficients.

    **Prediction interval** (``estimate_prediction_error``)
        Uncertainty for a *single new observation* at the extrapolation point.
        Always wider than the confidence interval because it also accounts for
        residual noise.  Useful if you want a conservative bound that would
        also cover a hypothetical individual training run at infinite data.

    The ``estimate_error`` (confidence interval half-width) is returned as the
    primary uncertainty measure; ``estimate_prediction_error`` is provided for completeness.
    """
    final_subset = group[group['gamma'].isin(gammas_to_fit)].copy()
    if len(final_subset) < 2:
        raise InsufficientDataError("Not enough points for a reliable linear fit after pruning.")

    weights = 1 / final_subset['gamma'].map(final_subset['gamma'].value_counts())
    X_linear = sm.add_constant(final_subset['gamma'])
    fit_linear = sm.WLS(final_subset['train_mi'], X_linear, weights=weights).fit()
    intercept, slope = fit_linear.params

    # Predict at gamma=0 (infinite data → I_true)
    pred = fit_linear.get_prediction(exog=[1, 0])
    alpha = 1 - confidence_level

    # Confidence interval: uncertainty in the fitted mean at gamma = 0
    ci = pred.conf_int(obs=False, alpha=alpha)[0]
    estimate_error = (ci[1] - ci[0]) / 2.0

    # Prediction interval: also accounts for residual noise (always wider)
    pi = pred.conf_int(obs=True, alpha=alpha)[0]
    estimate_prediction_error = (pi[1] - pi[0]) / 2.0

    return intercept, estimate_error, estimate_prediction_error, slope


def _fit_target(param_dict: Dict[str, Any]) -> str:
    """What a message calls one fit's configuration and repeat: its values of the grid, or this call."""
    return str(param_dict) if param_dict else "this call"


def _fit_label(param_dict: Dict[str, Any], direction: str = '') -> str:
    """The prefix of a message about one fit. ``direction`` names the reverse direction of transfer entropy."""
    return f"Fit for {_fit_target(param_dict)}{direction}: "


def _unfittable_ladder(kept: pd.DataFrame, where: str, all_zero: bool = False) -> Optional[Dict[str, Any]]:
    """The fit of a ladder with fewer than two values of gamma left, or None.

    A line needs two values of gamma. With none left because every rung
    produced nothing (``all_zero``), no network learned anything at any chunk
    size and the fit reports 0. With none left otherwise, or with one value of
    gamma left, the ladder cannot be extrapolated and the fit reports NaN.
    Either way it is unreliable.
    """
    gammas = sorted(int(g) for g in kept['gamma'].unique())
    if len(gammas) >= 2:
        return None
    if not gammas and all_zero:
        warnings.warn(f"{where}every rung of the gamma ladder produced nothing. The fit "
                      f"reports 0 and is unreliable.", UserWarning, stacklevel=user_stacklevel())
        value = 0.0
    elif not gammas:
        warnings.warn(f"{where}no value of gamma is left once the rungs that produced nothing or did "
                      f"not resolve are left out. The networks resolved no dependence on enough chunks, "
                      f"either because there is none or because the chunks are too small for it. The fit "
                      f"reports NaN and is unreliable. permutation=True on a single estimate tests "
                      f"whether there is any.", UserWarning, stacklevel=user_stacklevel())
        value = float('nan')
    else:
        warnings.warn(f"{where}only gamma={gammas[0]} has rungs left. A line "
                      f"needs two values of gamma. The fit reports NaN and is unreliable.",
                      UserWarning, stacklevel=user_stacklevel())
        value = float('nan')
    nan = float('nan')
    return {'estimate': value, 'estimate_error': nan, 'estimate_prediction_error': nan, 'slope': nan,
            'is_reliable': False, 'is_linear': False, 'has_enough_fit_points': False,
            'n_chunks_used': gammas, 'has_large_residual': False, 'has_high_leverage': False,
            'r_squared': nan, 'max_residual': nan, 'leverage': nan, **_NO_CURVATURE}


def _left_out_per_gamma(group: pd.DataFrame, left_out: pd.Series) -> str:
    """How many rungs at each gamma ``left_out`` marks, for a message: 'gamma 2: 1 of 2, ...'."""
    per_gamma = left_out.groupby(group['gamma']).agg(['sum', 'count'])
    return ', '.join(f"gamma {int(g)}: {int(r['sum'])} of {int(r['count'])}"
                     for g, r in per_gamma.iterrows() if r['sum'] > 0)


def rungs_left_out(group: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Which rungs of a ladder the fit leaves out, as two masks: those that produced nothing (0 or NaN) and
    those that did not resolve (:func:`_drop_rungs`)."""
    zero = (group['train_mi'] == 0) | group['train_mi'].isna()
    unresolved = ~zero & (group['curve_diagnosis'] == 'not_resolved'
                          if 'curve_diagnosis' in group else False)
    return zero, unresolved


def _drop_rungs(group: pd.DataFrame, where: str, max_failed_fraction: float,
                min_fit_points: int) -> Tuple[pd.DataFrame, int, int]:
    """The ladder without the rungs the fit cannot use, and how many of them produced nothing and how
    many did not resolve.

    A rung produced nothing when it is 0, because the networks behind it learned
    nothing that generalises, or NaN, because a network behind it failed to train
    (:func:`neural_mi.analysis.task.run_training_task`) or a term of a difference
    failed (:func:`neural_mi.analysis.quantity.combine_terms`). A rung did not resolve when
    the held-out curve of its network, or of the joint term of a difference
    (:func:`neural_mi.analysis.quantity.rung`), does not rise clearly above its own
    noise (``curve_diagnosis`` is ``'not_resolved'``,
    :func:`neural_mi.training.epochs.choose_epoch`). Its value then says nothing
    about the dependence, and it would enter the fit anyway: noisy rungs pass
    the curvature test easily, because noise hides curvature. A rung of a
    difference carries its signed measured value otherwise. The fit leaves both
    kinds out like failed chunks. A gamma that loses ``max_failed_fraction`` or more
    of its rungs this way drops out of the fit with the rest of them: its chunks are too
    small for the quantity, and the rungs it keeps are the networks that
    happened to learn, which tilt the line. ``min_fit_points`` then decides
    whether enough values of gamma remain.
    """
    zero, unresolved = rungs_left_out(group)
    if zero.any():
        warnings.warn(
            f"{where}{int(zero.sum())} of {len(group)} rungs of the gamma ladder produced "
            f"nothing and are left out of the fit ({_left_out_per_gamma(group, zero)}). A rung produces "
            f"nothing when the networks behind it learned nothing that generalises (it is reported "
            f"as 0), or when a network behind it failed to train or a term of a difference failed on its "
            f"chunk (NaN). result.repeats counts them in n_zero_chunks.",
            UserWarning, stacklevel=user_stacklevel()
        )
    if unresolved.any():
        warnings.warn(
            f"{where}{int(unresolved.sum())} of {len(group)} rungs of the gamma ladder did not "
            f"resolve and are left out of the fit ({_left_out_per_gamma(group, unresolved)}). A rung does "
            f"not resolve when the held-out curve of its network, or of the joint term of a "
            f"difference, does not rise clearly above its own noise, so its value says nothing "
            f"about the dependence. result.repeats counts them in n_unresolved_chunks.",
            UserWarning, stacklevel=user_stacklevel()
        )
    left_out = zero | unresolved
    per_gamma = left_out.groupby(group['gamma']).agg(['sum', 'count'])
    dropped = [int(g) for g, r in per_gamma.iterrows()
               if r['sum'] > 0 and r['sum'] >= max_failed_fraction * r['count']]
    if dropped:
        warnings.warn(
            f"{where}at gamma={dropped} the rungs left out make up Rigorous(max_failed_fraction="
            f"{max_failed_fraction:g}) or more of the rungs, so the fit leaves out those values of gamma as well. "
            f"Their chunks are likely too small to estimate this quantity, and the rungs left there would be the "
            f"networks that happened to learn. The fit is unreliable with fewer than Rigorous(min_fit_points="
            f"{min_fit_points}) values of gamma.",
            UserWarning, stacklevel=user_stacklevel()
        )
    return group[~left_out & ~group['gamma'].isin(dropped)], int(zero.sum()), int(unresolved.sum())


def _largest_studentized_residual(fit) -> float:
    """The largest absolute externally studentized residual of a weighted linear fit.

    A weighted fit is an ordinary fit of the rows scaled by the roots of their weights. The externally
    studentized residual of a row is its residual in that fit, divided by the standard deviation that the fit
    without the row gives it. The fit without a row needs a residual degree of freedom of its own, so a fit
    with fewer than two has no such residual and the value is NaN. A row that the fit passes through by
    construction, such as the only rung of one of two values of gamma, has none either and is left out.
    """
    rows = np.asarray(fit.model.wexog, dtype=float)
    residuals = np.asarray(fit.wresid, dtype=float)
    dof = int(round(fit.df_resid))
    if dof < 2:
        return float('nan')
    leverage = np.einsum('ij,jk,ik->i', rows, np.linalg.pinv(rows.T @ rows), rows)
    with np.errstate(divide='ignore', invalid='ignore'):
        # The residual variance of the fit without each row, from the residuals of the fit with it.
        without_row = (residuals @ residuals - residuals ** 2 / (1 - leverage)) / (dof - 1)
        # A line through every rung leaves only the rounding of the fit as residuals. The small constant keeps
        # their ratio close to 0.
        studentized = residuals / (np.sqrt(np.clip(without_row, 0.0, None) * (1 - leverage)) + 1e-12)
    studentized = studentized[np.isfinite(studentized)]
    return float(np.max(np.abs(studentized))) if studentized.size else float('nan')


def _compute_fit_diagnostics(group: pd.DataFrame, n_chunks_used: List[int],
                               warn_residual_above: float, warn_leverage_above: float) -> Dict[str, Any]:
    """Computes fit diagnostics for the WLS linear extrapolation.

    Performs two checks:

    Check A, Residual quality: fits the WLS line on the final subset and
    examines externally studentized residuals
    (:func:`_largest_studentized_residual`).  Flags if
    ``max(|r_i|) > warn_residual_above``.  R² is computed and returned for
    transparency but does **not** affect ``has_large_residual``: with large N
    the bias across gamma is inherently small (near-flat line) so R² collapses
    toward zero even for a sound fit, making it an unreliable gate here.
    ``has_large_residual`` itself is also informational only, it does **not**
    affect ``is_reliable`` upstream, because a ladder has one residual for
    each rung and the largest of that many residuals often lies above the
    threshold for a valid fit.

    Check B, LOO γ=1 stability: refits WLS excluding all rows where
    ``gamma == 1`` and measures the relative shift in the intercept.  Flags
    if ``|I_full - I_loo| / (|I_full| + 1e-8) > warn_leverage_above``.  A
    line needs two values of gamma, so the check is skipped when fewer are
    left without ``gamma == 1``.

    Parameters
    ----------
    group : pd.DataFrame
        DataFrame with at least 'gamma' and 'train_mi' columns.
    n_chunks_used : list of int
        The gamma values retained after ``_find_linear_region``.
    warn_residual_above : float
        Maximum allowed absolute externally studentized residual.
    warn_leverage_above : float
        Maximum allowed relative shift in intercept when γ=1 is left out.

    Returns
    -------
    dict
        Keys: ``has_large_residual``, ``has_high_leverage``, ``r_squared``,
        ``max_residual``, ``leverage``.
    """
    _empty = {
        'has_large_residual': False,
        'has_high_leverage': False,
        'r_squared': float('nan'),
        'max_residual': float('nan'),
        'leverage': float('nan'),
    }

    final_subset = group[group['gamma'].isin(n_chunks_used)].copy()
    if len(final_subset) < 3:
        return _empty

    weights = 1 / final_subset['gamma'].map(final_subset['gamma'].value_counts())
    X_linear = sm.add_constant(final_subset['gamma'])
    fit_linear = sm.WLS(final_subset['train_mi'], X_linear, weights=weights).fit()

    # ------------------------------------------------------------------
    # Check A: residual quality
    # ------------------------------------------------------------------
    # A ladder with no spread (every chunk at the same value, typically 0) leaves
    # R-squared undefined. It is reported as NaN, which the summary skips.
    with np.errstate(divide='ignore', invalid='ignore'):
        r_squared = fit_linear.rsquared

    max_residual = _largest_studentized_residual(fit_linear)
    has_large_residual = (max_residual > warn_residual_above)

    # ------------------------------------------------------------------
    # Check B: LOO γ=1 stability
    # ------------------------------------------------------------------
    has_high_leverage = False
    leverage = float('nan')

    gamma1_mask = final_subset['gamma'] == 1
    if gamma1_mask.any():
        loo_subset = final_subset[~gamma1_mask].copy()
        if loo_subset['gamma'].nunique() >= 2:
            loo_weights = 1 / loo_subset['gamma'].map(loo_subset['gamma'].value_counts())
            X_loo = sm.add_constant(loo_subset['gamma'])
            fit_loo = sm.WLS(loo_subset['train_mi'], X_loo, weights=loo_weights).fit()

            I_full = fit_linear.params.iloc[0]   # intercept ('const')
            I_loo = fit_loo.params.iloc[0]
            delta_loo = abs(I_full - I_loo) / (abs(I_full) + 1e-8)
            leverage = float(delta_loo)
            has_high_leverage = delta_loo > warn_leverage_above
        # else: fewer than two values of gamma are left without γ=1, and a line needs two. The check is skipped.

    return {
        'has_large_residual': bool(has_large_residual),
        'has_high_leverage': bool(has_high_leverage),
        'r_squared': float(r_squared),
        'max_residual': max_residual,
        'leverage': leverage,
    }


def _compute_per_gamma_diagnostics(group: pd.DataFrame, n_chunks_used: List[int], warn_ceiling_fraction_above: float,
                                   where: str = 'Fit for this call: ', log_n_ceiling: bool = True) -> Dict[str, Any]:
    """Per-gamma diagnostics the extrapolation currently has no visibility into.

    Both are blind spots for the same underlying reason: ``_find_linear_region``
    only looks at curvature (|a2/a1|) in gamma, and both non-stationarity and
    ceiling saturation are approximately *smooth* in gamma. They inflate or
    suppress every rung's train_mi by a similar amount without bending the
    fitted line, so a real problem can sail through that check untouched.

    Spread : the std of train_mi across the ``gamma`` independently-trained
        chunks at each gamma level. With contiguous (temporal) chunking,
        large spread at high gamma means different segments of the recording
        give different answers. That is non-stationarity showing up for free, and
        the only diagnostic the library has for it. gamma=1 has a single chunk, so its spread is always 0.0/NaN
        (not a real signal, just nothing to compare).

    Ceiling / saturation : each chunk has its own train_eval_rows and
        therefore its own ceiling; the deepest gammas have the smallest
        chunks (lowest ceilings) while most influencing the fitted slope.
        Warns by name when the gammas actually used in the fit are, on
        average, saturated. An estimator without ``log_n_ceiling`` can
        exceed this ceiling, so none of its gammas counts as saturated.
    """
    # A rung counts as saturated above the ceiling fraction of the call (Evaluation(warn_ceiling_fraction_above=...)).
    fraction = float(warn_ceiling_fraction_above)
    out: Dict[str, Any] = {
        'per_gamma_train_mi_spread': {},
        'per_gamma_ceiling_mi': {},
        'per_gamma_saturation': {},
    }
    has_ceiling_cols = 'train_mi_ceiling' in group.columns and 'train_ceiling_fraction' in group.columns
    saturated_gammas = []
    for gamma, sub in group.groupby('gamma'):
        g = int(gamma)
        vals = sub['train_mi'].dropna()
        out['per_gamma_train_mi_spread'][g] = float(vals.std()) if len(vals) > 1 else 0.0
        if has_ceiling_cols:
            ceil_vals = sub['train_mi_ceiling'].dropna()
            sat_vals = sub['train_ceiling_fraction'].dropna()
            mean_ceil = float(ceil_vals.mean()) if len(ceil_vals) else float('nan')
            mean_sat = float(sat_vals.mean()) if len(sat_vals) else float('nan')
            out['per_gamma_ceiling_mi'][g] = mean_ceil
            out['per_gamma_saturation'][g] = mean_sat
            if log_n_ceiling and g in n_chunks_used and mean_sat == mean_sat and mean_sat > fraction:
                saturated_gammas.append(g)
    if saturated_gammas:
        warnings.warn(
            f"{where}the mean train_ceiling_fraction of the rungs at gamma={sorted(saturated_gammas)} lies above "
            f"Evaluation(warn_ceiling_fraction_above={fraction:g}) of their own ceiling. An extrapolation anchored on "
            f"saturated rungs cannot be trusted. The fitted slope reflects the ceiling "
            f"as much as the true bias. Raise Evaluation(max_eval_rows=...) or narrow "
            f"Rigorous(n_chunks=...) to leave these out.",
            UserWarning, stacklevel=user_stacklevel()
        )
        out['saturated_gammas'] = sorted(saturated_gammas)
    else:
        out['saturated_gammas'] = []
    return out


def fit_ladder(rungs: pd.DataFrame, settings: Mapping[str, Any], where: str,
               warn_ceiling_fraction_above: Optional[float] = None, log_n_ceiling: bool = True) -> Dict[str, Any]:
    """Fit the rungs of one configuration and repeat, and return the fit with its diagnostics.

    ``rungs`` holds one row for each rung: ``gamma``, ``chunk`` and ``train_mi``, with the diagnostics of its
    networks where the rungs carry them. ``settings`` are the resolved settings of the correction
    (:func:`neural_mi.defaults.rigorous_settings`). ``where`` begins every message about the fit and names
    the call, such as ``"Fit for this call: "``.

    The fit leaves out the rungs that produced nothing or did not resolve (:func:`_drop_rungs`). A ladder with
    fewer than two values of gamma left cannot be extrapolated (:func:`_unfittable_ladder`). Otherwise the fit
    finds the linear region of the ladder and extrapolates it to infinite data. When pruning leaves too few
    rungs for the line, the fit uses every value of gamma and is unreliable. The diagnostics of the fit and of
    each value of gamma come in every case. A value of gamma is saturated when the mean saturation of its rungs is
    above ``warn_ceiling_fraction_above``, the setting of ``nmi.Evaluation`` (its default when None).
    ``log_n_ceiling`` says whether the estimator of the rungs cannot exceed the log of the rows that it scores. No
    value of gamma is saturated for another estimator.
    """
    if warn_ceiling_fraction_above is None:
        warn_ceiling_fraction_above = default_of('warn_ceiling_fraction_above')
    n_rungs = len(rungs)
    kept, n_zero_chunks, n_unresolved_chunks = _drop_rungs(rungs, where, settings['max_failed_fraction'],
                                                     settings['min_fit_points'])
    counts = {'n_zero_chunks': n_zero_chunks, 'n_unresolved_chunks': n_unresolved_chunks}
    unfittable = _unfittable_ladder(kept, where, n_zero_chunks == n_rungs)
    if unfittable is not None:
        return {**unfittable, **counts,
                **_compute_per_gamma_diagnostics(kept, [], warn_ceiling_fraction_above, where, log_n_ceiling)}
    min_fit_points = settings['min_fit_points']
    n_chunks_used, is_linear, curvature_stats = _find_linear_region(
        kept, settings['max_fit_curvature_t'], min_fit_points)
    n_chunks_used = [int(g) for g in n_chunks_used]
    try:
        estimate, estimate_error, estimate_prediction_error, slope = _extrapolate_mi(kept, n_chunks_used, settings['confidence_level'])
    except InsufficientDataError:
        # Pruning left too few rungs for the line: the fit uses every value of gamma and is unreliable.
        n_chunks_used = sorted(int(g) for g in kept['gamma'].unique())
        is_linear = False
        warnings.warn(
            f"{where}the linear region is too small after pruning. The fit falls back to all "
            f"{len(n_chunks_used)} gamma values and is_reliable is False.",
            UserWarning, stacklevel=user_stacklevel())
        estimate, estimate_error, estimate_prediction_error, slope = _extrapolate_mi(kept, n_chunks_used, settings['confidence_level'])
    diagnostics = _compute_fit_diagnostics(kept, n_chunks_used, settings['warn_residual_above'],
                                           settings['warn_leverage_above'])
    per_gamma = _compute_per_gamma_diagnostics(kept, n_chunks_used, warn_ceiling_fraction_above, where, log_n_ceiling)

    has_enough_fit_points = len(n_chunks_used) >= min_fit_points
    is_reliable = has_enough_fit_points and is_linear
    if not has_enough_fit_points:
        warnings.warn(f"{where}the fit is unreliable, because it uses fewer values of gamma than "
                      f"Rigorous(min_fit_points={min_fit_points}). It uses {n_chunks_used}.",
                      UserWarning, stacklevel=user_stacklevel())
    elif not is_linear:
        warnings.warn(
            f"{where}the fit is unreliable. No linear region was found down to "
            f"Rigorous(min_fit_points={min_fit_points}). The fit uses gamma={n_chunks_used} without having "
            f"satisfied the curvature criterion.",
            UserWarning, stacklevel=user_stacklevel())
    if diagnostics['has_high_leverage']:
        is_reliable = False
        warnings.warn(f"{where}the fit depends strongly on the full data. Leaving out the rungs at gamma=1 shifts its "
                      f"intercept by more than Rigorous(warn_leverage_above={settings['warn_leverage_above']:g}) of its "
                      f"value, so the fit is marked unreliable (has_high_leverage).",
                      UserWarning, stacklevel=user_stacklevel())
    # has_large_residual is informational only; does not affect is_reliable
    if diagnostics['has_large_residual']:
        logger.debug(f"{where}a studentized residual of the fit is above Rigorous(warn_residual_above="
                     f"{settings['warn_residual_above']:g}) (has_large_residual). A ladder has one residual for each "
                     f"rung. The largest of them often lies above this value for a valid fit, so the flag is "
                     f"informational only.")
    # Saturation is smooth in gamma, the blind spot of the curvature check and of
    # has_high_leverage. A fit anchored on saturated rungs is unreliable.
    if per_gamma['saturated_gammas']:
        is_reliable = False
        warnings.warn(f"{where}the fit is unreliable: gamma={per_gamma['saturated_gammas']} used in the fit "
                      f"are ceiling-saturated.", UserWarning, stacklevel=user_stacklevel())
    return {'estimate': estimate, 'estimate_error': estimate_error, 'estimate_prediction_error': estimate_prediction_error, 'slope': slope,
            'is_reliable': is_reliable, 'is_linear': is_linear,
            'has_enough_fit_points': has_enough_fit_points, **curvature_stats, 'n_chunks_used': n_chunks_used,
            **counts, **diagnostics, **per_gamma}


# ---------------------------------------------------------------------------
# The ladder
# ---------------------------------------------------------------------------

class _Chunker:
    """The rows of a plan cut into the chunks of the gamma ladder.

    At each gamma one ordering of the rows is split into gamma equal chunks. The chunks at gamma=2 are
    therefore the two halves of the data at gamma=1. Every gamma sees the same data at another size.

    Rows in time order are cut into contiguous stretches. A blocked split inside a chunk takes contiguous
    blocks of the order that it receives, so that no held-out row lies next to a training row in time. In a
    chunk of shuffled rows these blocks would be random in time, so held-out rows would lie next to training
    rows. Rows are in time order when their geometry is recorded (:mod:`neural_mi.data.rows`) or when each
    task windows raw streams itself. Other rows are cut in a random order, so that each chunk represents the
    whole data when the rows are independent. ``chunk_method`` overrides the choice for rows that exist
    already. On a process that drifts, contiguous chunks at a high gamma sample different stretches of it. The
    spread of the chunks at each gamma (``per_gamma_train_mi_spread``) shows this.

    A chunk is the plan of its rows (:meth:`~neural_mi.data.plan.RowPlan.cut`). Every term of its rung reads it.
    """

    def __init__(self, plan: RowPlan, params: Dict[str, Any], *, chunk_method: Optional[str] = None):
        self.plan = plan
        self.n = len(plan)
        raw = plan.route != 'rows'
        if raw and chunk_method == 'random':
            raise ValueError(
                "Rigorous(chunk_method='random') cannot apply here, because each chunk cuts the windows of a "
                "recording for itself. A chunk of a recording is a stretch of it. Leave "
                "Rigorous(chunk_method=...) unset."
            )
        in_time = raw or plan.geometry() is not None or rows_in_time(params)
        self.contiguous = in_time if chunk_method is None else chunk_method == 'blocked'
        self.mode = 'blocked' if self.contiguous else 'random'
        self.seed = setting(params, 'seed')
        self.reorder(params.get('repeat_id', 0))

    def reorder(self, repeat_id: Any = 0) -> None:
        """The ordering the chunks of one repeat are cut from: time order, or a permutation drawn from
        the repeat's seed, which every configuration of the repeat shares."""
        self.order = (np.arange(self.n) if self.contiguous
                      else seed_generator(self.seed, repeat_id, 'chunk order').permutation(self.n))

    def chunks(self, gamma: int) -> List[np.ndarray]:
        """The row indices of each chunk at ``gamma``. A ``gamma`` above the number of rows would leave a chunk
        without a row, so it is refused."""
        if gamma > self.n:
            raise InsufficientDataError(
                f"Rigorous(n_chunks=...) contains {gamma}, but only {self.n} "
                f"{'row reaches' if self.n == 1 else 'rows reach'} the estimator. Each chunk needs at least one row. "
                f"Use smaller values of n_chunks or more data.")
        return np.array_split(self.order, gamma)

    def cut(self, chunk: np.ndarray) -> RowPlan:
        """The plan of the rows of one chunk."""
        return self.plan.cut(chunk)


def ladder_tasks(plan: RowPlan, kind: QuantityKind, params: Dict[str, Any], grid: Optional[Dict[str, List]],
                 settings: Mapping[str, Any]) -> Tuple[List[tuple], List[tuple]]:
    """The trainings of the ladder of every configuration and repeat of ``grid``, and the ladders that read them.

    Each ladder is ``(values of the grid, chunking mode, rungs, place of its configuration)``. Each rung is
    ``(gamma, chunk, index of its
    first training)``. The estimates of a call fit them (:func:`neural_mi.analysis.estimate.estimates`).
    """
    several = len(kind.terms) > 1
    configs, repeat_ids = split_grid(grid)
    tasks, ladders = [], []
    for place, config in enumerate(configs):
        chunker = _Chunker(plan, merge_grid_values(params, config), chunk_method=settings['chunk_method'])
        for repeat_id in repeat_ids:
            point = {**config, 'repeat_id': repeat_id}
            values = {key: point[key] for key in grid or {}}
            repeat = merge_grid_values(params, values)
            chunker.reorder(repeat.get('repeat_id', 0))
            rungs = []
            for gamma in settings['n_chunks']:
                chunks = chunker.chunks(gamma)
                _warn_if_chunks_small(gamma, chunks, repeat, settings.get('warn_chunk_rows_below'))
                for c, rows in enumerate(chunks):
                    chunk_plan = chunker.cut(rows)
                    role = f"gamma{gamma}chunk{c}"
                    rung = {**repeat, 'gamma': gamma, 'chunk': c}
                    rungs.append((gamma, c, len(tasks)))
                    for term in kind.terms:
                        # Each saved network is named by its values of the grid, its rung and its term.
                        labels = dict(values, n_chunks=gamma, chunk_id=c, **({'term': term.key} if several else {}))
                        tasks.append(make_task(TermRows(chunk_plan, Roles(x=term.x, y=term.y)),
                                               with_model_labels(rung, **labels), role=role, term=several))
            ladders.append((values, chunker.mode, rungs, place))
    return tasks, ladders


def ladder_tables(kind: QuantityKind, results: List[Dict[str, Any]], ladders: List[tuple]) -> List[pd.DataFrame]:
    """The table of the rungs of each ladder of :func:`ladder_tasks`, from the results of its trainings. The rung
    of a quantity of one term is the result of its network. The rung of a quantity of several terms combines
    its terms (:func:`neural_mi.analysis.quantity.rung_of`)."""
    tables = []
    for _, _, rungs, _ in ladders:
        records = []
        for gamma, c, first in rungs:
            trained = results[first:first + len(kind.terms)]
            record = (rung_of(kind, {term.key: [result] for term, result in zip(kind.terms, trained)})
                      if len(kind.terms) > 1 else dict(trained[0]))
            records.append({**record, 'gamma': gamma, 'chunk': c})
        tables.append(pd.DataFrame(records))
    return tables


def refuse_valueless(tables: List[pd.DataFrame]) -> None:
    """Raise when no rung of the tables of a call has a value, because the call has nothing to extrapolate."""
    if not any('train_mi' in table and pd.to_numeric(table['train_mi'], errors='coerce').notna().any()
               for table in tables):
        raise InsufficientDataError("The rigorous fit has no rung with a value, because every training of the "
                                    "ladder failed. It has nothing to extrapolate.")


def fit_ladders(ladders: List[tuple], tables: List[pd.DataFrame], settings: Mapping[str, Any],
                params: Mapping[str, Any], direction: str = '',
                axis: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """One fit (:func:`fit_ladder`) for each ladder of :func:`ladder_tasks`, with the values of its grid,
    ``chunk_method``, ``n_tasks`` (the number of its rungs) and ``rungs`` (the table that the fit
    read). ``params`` are the settings that the tasks of the ladders were made from. Each fit reads
    ``warn_ceiling_fraction_above`` and the estimator of its configuration from them. The messages of a fit name the
    values of its grid and of ``axis``, such as its lag. ``direction`` names the reverse direction of transfer
    entropy."""
    fits = []
    for (values, mode, rungs, place), table in zip(ladders, tables):
        config = merge_grid_values(params, values)
        fit = fit_ladder(table, settings, _fit_label({**(axis or {}), **values}, direction),
                         setting(config, 'warn_ceiling_fraction_above'),
                         has_log_n_ceiling(setting(config, 'estimator')))
        fits.append({**values, CONFIG_KEY: place, **fit, 'chunk_method': mode, 'n_tasks': len(rungs), 'rungs': table})
    return fits


def _warn_if_chunks_small(gamma: int, chunks: List[np.ndarray], params: Dict[str, Any],
                          line: Optional[int] = None) -> None:
    """Warn when the smallest chunk at ``gamma`` cannot fill one evaluation batch with its held-out rows.

    Not a gate. The line is where a chunk's held-out partition no longer fills
    a single evaluation batch, below which a chunk's value stops measuring
    anything. ``Rigorous(warn_chunk_rows_below=...)`` moves it. A nonparametric
    estimator holds nothing out, so the line does not apply to it.
    """
    if not trains_network(params.get('estimator')):
        return
    smallest = min(kept_rows(len(c), params) for c in chunks)
    if line is None:
        # The line the call's held-out check draws (split.too_few_held_out).
        line = rows_to_fill_a_batch(setting(params, 'batch_size'), float(setting(params, 'train_fraction')))
    if smallest < line:
        warnings.warn(
            f"gamma={gamma}: the smallest data subset has {smallest} "
            f"samples. Below about {line} the held-out partition "
            f"of a chunk cannot fill one evaluation batch "
            f"(Training(batch_size={setting(params, 'batch_size')}), "
            f"Split(train_fraction={setting(params, 'train_fraction')})). "
            f"MI values from chunks this small are dominated by noise. The "
            f"fit leaves out the rungs whose held-out curves do not resolve. "
            f"The others can still be noisy, and a straight line through "
            f"noisy rungs still looks straight, so the linearity check cannot "
            f"catch it. Use a smaller Rigorous(n_chunks=...) or more data. Set "
            f"Rigorous(warn_chunk_rows_below=...) to move this line.",
            UserWarning, stacklevel=user_stacklevel()
        )


