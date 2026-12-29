"""The figures of a result: one function for each figure that ``Results.plot`` and ``Results.compare`` draw.

A function of the form ``_draw_*(result, ax, panel)`` draws one configuration of a result on ``ax``. The panel
contains the configuration's view, its rows, its repeats, its details, the units, ``show`` and the caller's keyword
arguments. The function returns the axes and whether it showed them itself. A function of the form
``_overlay_*(results_list, labels, ax, units, kwargs)`` draws several results on one ``ax``. The view of
a result (``Results.view``) names its figure in :data:`FIGURES` and its overlay in :data:`OVERLAYS`. It also
gives the quantity, the terms and the axis that the figures name. A figure of one configuration reads the view of that
configuration (``panel.view``). The public plots that they use are in
:mod:`neural_mi.visualize.plot`.

A figure stops at a keyword of its call that it does not read, with the message of a name that a place does not have
(:func:`_reads`). The heatmap of the pairs and the curve over a swept key give their other keywords to matplotlib
instead. Matplotlib stops at a keyword that it does not know.
"""
import math
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cbook

from neural_mi.places import channel_names_key, listed_as
from neural_mi.visualize import plot as _plot


# The keywords that Results.plot() and Results.compare() read themselves for every figure.
PLOT_READS = ('ax', 'config_id', 'show', 'units', 'figsize')
COMPARE_READS = ('labels', 'ax', 'show', 'units', 'figsize')


def _reads(kwargs: Dict[str, Any], figure: str, *own: str, call: str = 'plot()') -> None:
    """Stop at a keyword of ``kwargs`` that the figure ``figure`` does not read. ``own`` names the keywords that this
    figure reads beside the ones that ``call`` reads for every figure."""
    every = PLOT_READS if call == 'plot()' else COMPARE_READS
    _plot.refuse_other_keywords(kwargs, f"{call} of {figure}", every + own)


def scalar(value: Any) -> Any:
    """A numpy scalar as its Python value; anything else unchanged."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def finite(value) -> bool:
    """Whether an entry of a result has a value: a number or a recording, and neither None nor NaN."""
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def quantity_name(*views: Dict[str, Any]) -> str:
    """What the figures and the summary call the values of results with these views: 'MI', or the symbol of a
    quantity that is no plain MI, such as 'TE(source→target)' or 'I(X;Y|W)'. The view of such a quantity lists its
    terms. The values of different quantities together are called 'Estimate'."""
    names = {view['quantity']['symbol'] if view.get('terms') else 'MI' for view in views}
    return names.pop() if len(names) == 1 else 'Estimate'


def _training_errors(rows) -> List[str]:
    """The messages of the errors that stopped the trainings of the repeats ``rows``. A repeat whose network trained
    has none."""
    return [error for error in rows['training_error'] if isinstance(error, str)] if 'training_error' in rows else []


def no_curve(result, config_id: int, call: str, errors: List[str]) -> str:
    """Why ``call`` has no training curve to draw for the configuration ``config_id`` of ``result``. ``errors`` are
    the messages of the errors that stopped the trainings of the networks that ``call`` reads. The networks of the
    terms of a difference and of the chunks of the rigorous correction have their curves in the table
    ``details[config_id]['trainings']``. An estimator such as KSG trains no network. A chunk of a difference keeps the
    combined value alone."""
    if errors:
        what = 'The network' if len(errors) == 1 else f'Each of the {len(errors)} networks'
        return f"{what} failed to train, so {call} has no training curve to draw. {errors[0]}"
    trainings = result.details.get(config_id, {}).get('trainings')
    if trainings is not None and 'test_mi_history' in trainings:
        terms = list(dict.fromkeys(trainings['term'])) if 'term' in trainings else []
        what = (f"the networks of {len(terms)} terms, {listed_as(terms)}" if terms else
                f"{len(trainings)} networks, one for each chunk of the rigorous correction")
        return (f"This result combines {what}. Each network has its own training curve, in the column "
                f"test_mi_history of result.details[config_id]['trainings']. {call} draws the training of one "
                f"network, so it has no curve to draw for this result.")
    estimator = result._estimator_without_network(config_id)
    if estimator is not None:
        return f"nmi.Estimator('{estimator}') trains no network, so {call} has no training curve to draw."
    return (f"This result has no training curve, so {call} has nothing to draw. {call} reads the curve in the "
            f"column test_mi_history of result.repeats.")


def unreliable_reasons(fit: Dict[str, Any]) -> List[str]:
    """The checks that set ``is_reliable=False`` on this fit.

    These are the four that decide it. ``has_large_residual`` and R² are
    reported beside the fit and decide nothing, so they are not reasons.
    """
    reasons = []
    if fit.get('has_enough_fit_points') is False:
        left_out = [f"{int(n)} {what}" for n, what in ((fit.get('n_zero_chunks'), 'produced nothing'),
                                                       (fit.get('n_unresolved_chunks'), 'did not resolve'))
                    if finite(n) and n]
        reasons.append("too few gamma points (has_enough_fit_points=False"
                       + (f"; rungs left out: {', '.join(left_out)}" if left_out else "") + ")")
    if fit.get('is_linear') is False:
        reasons.append("no linear region found (is_linear=False)")
    if fit.get('has_high_leverage'):
        shift = fit.get('leverage')
        reasons.append("gamma=1 leverage (has_high_leverage=True, leverage"
                       + (f"={shift:.3f}" if finite(shift) else "") + ")")
    saturated = fit.get('n_chunks_near_ceiling')
    if saturated is not None and len(saturated):
        reasons.append(f"ceiling-saturated gammas in the fit ({list(saturated)})")
    return reasons


def _rigorous_unreliable_reason(fit: Dict[str, Any]) -> str:
    """Compact ' (reason)' suffix for an is_reliable=False annotation."""
    reasons = [r.split(' (')[0] for r in unreliable_reasons(fit)]
    return f" ({'; '.join(reasons)})" if reasons else ""


def _ladder_and_fit(trainings: pd.DataFrame, rep: pd.Series):
    """The ladder of one repeat and the fit that extrapolates it, read from the repeat's row of ``repeats``.

    For a difference quantity the ladder keeps the rungs of the combined value, the value that the fit
    extrapolates.
    """
    fit = {k: scalar(rep[k]) for k in rep.index}
    rid = fit.get('repeat_id', 0)
    ladder = trainings[trainings['repeat_id'] == rid] if 'repeat_id' in trainings.columns else trainings
    if 'term' in ladder.columns:
        ladder = ladder[ladder['term'] == 'combined']
    return ladder, fit


def _draw_training(result, ax, panel):
    """The held-out curve of each repeat, with the chosen epoch marked. A repeat whose network failed to train has
    no curve."""
    runs, units, kwargs = panel.repeats, panel.units, panel.kwargs
    _reads(kwargs, 'a training curve', 'title')
    if (runs is None or runs.empty or 'test_mi_history' not in runs.columns
            or runs['test_mi_history'].isna().all()):
        row = panel.row
        if row is not None and not row.empty and not pd.isna(row.iloc[0].get('estimate_mean')):
            r = row.iloc[0]
            _bars(ax, ['MI estimate'], [r['estimate_mean']], 'MI', units, kwargs.pop('title', 'Estimate'))
            std = r.get('estimate_std')
            if std is not None and not pd.isna(std):
                ax.errorbar(0, r['estimate_mean'], yerr=std, color='black', capsize=6, linewidth=1.5)
            return ax, False
        errors = _training_errors(runs) if runs is not None else []
        raise ValueError(no_curve(result, panel.cid, 'plot()', errors))
    colours = _plot._colours(len(runs))
    index_col = 'repeat_id' if 'repeat_id' in runs.columns else None
    for i, (_, rep) in enumerate(runs.iterrows()):
        if not finite(rep['test_mi_history']):
            continue
        history = list(rep['test_mi_history'])
        colour = colours[i]
        label = 'Held-out MI' if len(runs) == 1 else f"repeat {rep[index_col]}"
        ax.plot(range(len(history)), history, color=colour, linewidth=1.5, label=label)
        if len(runs) == 1:
            train_history = rep.get('train_mi_history')
            if isinstance(train_history, (list, np.ndarray)) and len(train_history):
                ax.plot(range(len(train_history)), list(train_history), color='darkorange',
                        linewidth=1.5, linestyle='--', alpha=0.8, label='Training MI')
        best = rep.get('best_epoch')
        if best is not None and not pd.isna(best) and 0 <= int(best) < len(history):
            best = int(best)
            ax.axvline(best, color=colour if len(runs) > 1 else 'tomato',
                       linestyle='--', linewidth=1.2,
                       label=f'Best epoch ({best})' if len(runs) == 1 else None)
            peak = rep.get('peak_epoch')
            if len(runs) == 1 and peak is not None and not pd.isna(peak) and int(peak) != best:
                ax.axvline(int(peak), color='grey', linestyle=':', linewidth=1.2,
                           label=f'Peak of the smoothed curve ({int(peak)})')
        conservative = rep.get('conservative_epoch')
        if (len(runs) == 1 and conservative is not None and not pd.isna(conservative)
                and 0 <= int(conservative) < len(history)):
            conservative = int(conservative)
            ax.axvline(conservative, color='mediumseagreen', linestyle=':', linewidth=1.5,
                       label=f'Conservative epoch ({conservative}), used for estimate')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(f'MI ({units})', fontsize=12)
    ax.set_title(kwargs.pop('title', 'Training curve'), fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    return ax, False


# The columns of ``dataframe`` with the ± of a value that one fit of the rigorous correction gives, and with that of the
# reverse direction of transfer entropy. The summary and the figures show the prediction interval of the fit, because
# its confidence interval is narrower than the spread of the estimate over new recordings.
FIT_ERROR, FIT_ERROR_REVERSE = 'estimate_prediction_error', 'estimate_reverse_prediction_error'


def fit_errors(result, frame) -> Dict[str, str]:
    """The keyword with which a figure over the rows ``frame`` draws the ± of the fit of each row (``FIT_ERROR``). It is
    empty when the call did not ask for the rigorous correction and when each row has several repeats."""
    drawn = result._is_rigorous() and FIT_ERROR in frame and frame[FIT_ERROR].notna().any()
    return {'std_col': FIT_ERROR} if drawn else {}


def _draw_extrapolation(result, ax, panel):
    """Each repeat's ladder and the fit that extrapolates it."""
    runs, entry, units = panel.repeats, panel.entry, panel.units
    _reads(panel.kwargs, 'an extrapolation', 'title')
    trainings = entry.get('trainings')
    if trainings is None or runs is None or runs.empty:
        raise ValueError("This rigorous result holds no extrapolation to draw.")
    lines = []
    colours = _plot._colours(len(runs))
    for i, (_, rep) in enumerate(runs.iterrows()):
        rid = rep.get('repeat_id', 0)
        ladder, fit = _ladder_and_fit(trainings, rep)
        label = None if len(runs) == 1 else f"repeat {rid}"
        _plot.plot_rigorous_fit(ladder, fit, units=units, ax=ax, show=False,
                                 label=label,
                                 color=None if len(runs) == 1 else colours[i],
                                 title=panel.kwargs.get('title'), _quantity=quantity_name(panel.view))
        reliable = fit.get('is_reliable')
        prefix = '' if len(runs) == 1 else f"repeat {rid}: "
        if reliable is False:
            lines.append(f"⚠ {prefix}extrapolation unreliable{_rigorous_unreliable_reason(fit)}")
        elif reliable is True:
            lines.append(f"✓ {prefix}extrapolation reliable")
    if lines:
        ax.text(0.02, 0.98, '\n'.join(lines), transform=ax.transAxes, va='top',
                ha='left', fontsize=9,
                bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85,
                          boxstyle='round,pad=0.3'))
    if len(runs) > 1:
        ax.legend(fontsize=9)
    return ax, False


def _bars(ax, labels, values, name, units, title):
    """One bar for each value. ``name`` says on the y-axis what the values are."""
    bars = ax.bar(labels, values, color=_plot._colours(len(values)), width=0.5, edgecolor='white')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_ylabel(f'{name} ({units})', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.grid(True, axis='y', alpha=0.3)
    span = max(abs(v) for v in values) or 1.0
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + span * 0.02 * (1 if val >= 0 else -1),
                f'{val:.3f}', ha='center', va='bottom' if val >= 0 else 'top', fontsize=9)


def _draw_terms(result, ax, panel):
    """A difference quantity's terms and the quantity itself, as bars, with the names that the view gives."""
    quantity, terms = panel.view['quantity'], panel.view['terms']
    _reads(panel.kwargs, 'the terms of a quantity', 'title')
    r = panel.row.iloc[0]
    labels = [label for _, label in terms] + [quantity['symbol']]
    values = [r[f'{key}_mean'] for key, _ in terms] + [r['estimate_mean']]
    _bars(ax, labels, values, 'Estimate', panel.units, panel.kwargs.pop('title', quantity['title']))
    return ax, False


def _draw_directions(result, ax, panel):
    """Transfer entropy each way, with the directionality index when both were estimated. The title names
    the direction that dominates when the index lies more than ``direction_band`` from zero."""
    quantity = panel.view['quantity']
    _reads(panel.kwargs, 'the two directions of a transfer entropy', 'title', 'direction_band')
    band = panel.kwargs.pop('direction_band', 0.1)
    row = panel.row
    r = row.iloc[0]
    labels, values = [quantity['symbol']], [r['estimate_mean']]
    if 'estimate_reverse_mean' in row.columns:
        labels.append('TE(target→source)')
        values.append(r['estimate_reverse_mean'])
    title = quantity['title']
    if 'directionality_index_mean' in row.columns:
        di = r['directionality_index_mean']
        verdict = ('source → target dominates' if di > band else
                   'target → source dominates' if di < -band else '≈ symmetric')
        title += f'\nDirectionality index = {di:.3f}  ({verdict})'
    _bars(ax, labels, values, 'Estimate', panel.units, panel.kwargs.pop('title', title))
    return ax, False


def _draw_precision(result, ax, panel):
    """The MI against the corruption level, with the threshold and precision τ."""
    entry, units, kwargs = panel.entry, panel.units, panel.kwargs
    _reads(kwargs, 'the MI against the corruption level', 'title')
    df = panel.row.sort_values('corruption_level')
    if df['estimate_mean'].isna().all():
        raise ValueError(f"The network failed to train, so plot() has no curve to draw. {entry['training_error']}")
    ax.plot(df['corruption_level'], df['estimate_mean'], 'o-', color='steelblue', linewidth=2,
            markersize=5, label='MI vs corruption')
    if 'estimate_std' in df.columns and df['estimate_std'].notna().any():
        ax.fill_between(df['corruption_level'], df['estimate_mean'] - df['estimate_std'].fillna(0),
                        df['estimate_mean'] + df['estimate_std'].fillna(0),
                        alpha=0.2, color='steelblue')
    threshold = entry.get('threshold_mi')
    tau_star = entry.get('coding_precision')
    baseline = entry.get('baseline_mi')
    if threshold is not None:
        ax.axhline(threshold, color='tomato', linestyle='--', linewidth=1.5,
                   label=f'Threshold ({threshold:.3f} {units})')
    if tau_star is not None:
        ax.axvline(tau_star, color='darkorange', linestyle='--', linewidth=1.5,
                   label=f'Coding precision τ = {tau_star:.4g}')
    if baseline is not None:
        ax.annotate(f'Baseline MI = {baseline:.3f} {units}',
                    xy=(df['corruption_level'].iloc[0], baseline), xytext=(0.05, 0.92),
                    textcoords='axes fraction', fontsize=9, color='gray',
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1))
    ax.set_xlabel('Corruption level (τ)', fontsize=12)
    ax.set_ylabel(f'MI ({units})', fontsize=12)
    ax.set_title(kwargs.pop('title', 'MI against corruption level'), fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    return ax, False


def _pairs_of_one_signal(entry: Dict[str, Any]) -> bool:
    """Whether a matrix has the pairs of the channels of one signal, so that the cells [i, j] and [j, i] are the two
    orders of one pair. ``entry`` gives one number of channels for such pairs and two for the pairs of two signals."""
    return np.ndim(entry.get('n_channels')) == 0


def _one_value_for_both_orders(entry: Dict[str, Any], frame, first: str) -> bool:
    """Whether the value of a pair (i, j) stands in both cells [i, j] and [j, i] of the matrix of the pairs
    (analysis.pairwise.produce_pairwise). It does for the pairs of one signal when the order of a pair makes no
    difference. The order makes a difference for a quantity from a source to a target and under a lag other than 0.
    ``frame`` contains the rows of the configuration in ``dataframe``, and ``first`` is the column of the first channel
    of a pair."""
    lagged = 'lag' in frame and (frame['lag'] != 0).any()
    return _pairs_of_one_signal(entry) and first != 'channel_source' and not lagged


def cells_without_estimate(matrix: np.ndarray, entry: Dict[str, Any], frame, first: str, second: str) -> np.ndarray:
    """The cells of the matrix of the pairs without an estimate, as a mask. The figure of the matrix leaves them
    empty and the summary of the result leaves them out of its range.

    ``frame`` contains the rows of the configuration in ``dataframe``, and ``first`` and ``second`` are the columns of
    the two channels of a pair. The row of a pair (i, j) says that the cell [i, j] has an estimate. In a matrix of the
    pairs of one signal the cell [j, i] has one as well in two cases. A call with ``both_directions`` wrote the
    estimate of the reverse direction there. A call in which the order of a pair makes no difference wrote the value
    of the pair to both cells (:func:`_one_value_for_both_orders`). A cell is NaN where every repeat of its pair
    failed.

    The mask does not read a 0 of the matrix, because an estimate can be 0 and a cell without an estimate is 0. A
    result without a ``dataframe`` does not name its pairs. Its mask gives the cells that are NaN and the diagonal of
    the pairs of one signal.
    """
    one_signal = _pairs_of_one_signal(entry)
    if frame is None:
        return np.isnan(matrix) | (np.eye(*matrix.shape, dtype=bool) & one_signal)
    both_cells = one_signal and ('estimate_reverse_mean' in frame or _one_value_for_both_orders(entry, frame, first))
    mask = np.ones(matrix.shape, dtype=bool)
    for i, j in zip(frame[first].astype(int), frame[second].astype(int)):
        mask[i, j] = False
        if both_cells:
            mask[j, i] = False
    return mask | np.isnan(matrix)


def _draw_matrix(result, ax, panel):
    """The value of the quantity for every pair of channels, as a heatmap."""
    entry, units, kwargs = panel.entry, panel.units, panel.kwargs
    matrix = entry.get('estimate_matrix')
    if matrix is None:
        raise ValueError("This pairwise result holds no 'estimate_matrix' to draw.")
    name = quantity_name(panel.view)
    title = kwargs.pop('title', f'Pairwise {name} matrix')
    fmt = kwargs.pop('fmt', '.3f')
    cmap = kwargs.pop('cmap', 'viridis')
    figsize = kwargs.pop('figsize', None)
    n_rows, n_cols = matrix.shape
    if ax is None:
        if figsize is None:
            figsize = (max(4, n_cols * 0.65 + 1.2), max(3, n_rows * 0.65 + 1.0))
        _, ax = plt.subplots(1, 1, figsize=figsize)
    # The first channel of a pair is a row of the matrix and the second a column, under the names that the view of
    # the configuration gives (pair_keys).
    first, second = panel.view['axis']
    names_of_rows = entry.get(channel_names_key(first)) or [str(i) for i in range(n_rows)]
    names_of_columns = entry.get(channel_names_key(second)) or [str(i) for i in range(n_cols)]
    frame = result.dataframe[result.dataframe['config_id'] == panel.cid] if result.dataframe is not None else None
    mask = cells_without_estimate(matrix, entry, frame, first, second)
    # With the rigorous correction each cell also gives the half-width of the fit of its pair. In a matrix of the pairs
    # of one signal, the cell of a reverse direction gives the half-width of the fit of that direction. Two estimates
    # of 0 are the values of two directions as well, so the values of the matrix do not say which of the two cases a
    # cell is. The matrix of two signals has no cell for the reverse direction.
    errors = None
    if frame is not None and fit_errors(result, frame):
        errors = np.full(matrix.shape, np.nan)
        both_orders = _one_value_for_both_orders(entry, frame, first)
        for _, row in frame.iterrows():
            i, j = int(row[first]), int(row[second])
            errors[i, j] = row[FIT_ERROR]
            if both_orders:
                errors[j, i] = row[FIT_ERROR]
            elif _pairs_of_one_signal(entry) and finite(row.get(FIT_ERROR_REVERSE)):
                errors[j, i] = row[FIT_ERROR_REVERSE]
    _plot._heatmap(ax, matrix, mask=mask, fmt=fmt, cmap=cmap, xticklabels=names_of_columns,
                   yticklabels=names_of_rows,
             cbar_label=f'{name} ({units})', errors=errors, **kwargs)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel(_label_of_channel(second), fontsize=11)
    ax.set_ylabel(_label_of_channel(first), fontsize=11)
    return ax, False


def _label_of_channel(key: str) -> str:
    """The label of an axis of the matrix of the pairs: 'Channel X' for channel_x, 'Source channel' for
    channel_source."""
    word = key.split('_', 1)[1]
    return f"Channel {word.upper()}" if len(word) == 1 else f"{word.capitalize()} channel"


def _draw_dimensionality(result, ax, panel):
    """The curve over embedding dimensions."""
    _reads(panel.kwargs, 'the curve of dimensionality()', 'title')
    return _plot.plot_dimensionality_curve(panel.repeats, panel.entry, ax=ax, show=panel.show, units=panel.units,
                                     **panel.kwargs), True


def _one_repeat_each(results_list, labels, what: str) -> None:
    for i, (res, label) in enumerate(zip(results_list, labels)):
        n_repeats = 0 if res.repeats is None else len(res.repeats)
        if n_repeats > 1:
            raise ValueError(
                f"Result '{label}' (index {i}) holds {n_repeats} repeats. compare() "
                f"overlays one {what} per result. Call result.plot() to draw every repeat of one result."
            )


def _overlay_training(results_list, labels, ax, units, kwargs) -> None:
    """One held-out curve per result."""
    _reads(kwargs, 'training curves', call='compare()')
    _one_repeat_each(results_list, labels, 'training curve')
    colours = _plot._colours(len(results_list))
    for i, (res, label) in enumerate(zip(results_list, labels)):
        network = res._one_network()
        history = network.get('test_mi_history')
        if not finite(history):
            error = network.get('training_error')
            reason = no_curve(res, res._one_config(None, f"Result '{label}'"), 'compare()',
                              [error] if isinstance(error, str) else [])
            raise ValueError(f"Result '{label}' (index {i}) has no curve to overlay. {reason}")
        history = list(history)
        ax.plot(range(len(history)), history, color=colours[i], linewidth=1.5, label=label)
        best = network.get('best_epoch')
        if best is not None and not pd.isna(best) and 0 <= int(best) < len(history):
            ax.axvline(int(best), color=colours[i], linestyle='--', linewidth=1, alpha=0.6)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(f'Held-out MI ({units})', fontsize=12)
    ax.set_title('Training curves', fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def _overlay_extrapolations(results_list, labels, ax, units, kwargs) -> None:
    """One extrapolation per result."""
    _reads(kwargs, 'extrapolations', 'title', call='compare()')
    _one_repeat_each(results_list, labels, 'extrapolation')
    lines = []
    colours = _plot._colours(len(results_list))
    quantity = quantity_name(*(res.view for res in results_list))
    for i, (res, label) in enumerate(zip(results_list, labels)):
        cid = res._one_config(None, f"Result '{label}'")
        runs = res.repeats[res.repeats['config_id'] == cid]
        trainings = res.details.get(cid, {}).get('trainings')
        if trainings is None or runs.empty:
            raise ValueError(f"Rigorous result '{label}' (index {i}) holds no extrapolation.")
        ladder, fit = _ladder_and_fit(trainings, runs.iloc[0])
        _plot.plot_rigorous_fit(ladder, fit, units=units, ax=ax, label=label,
                                 color=colours[i], show=False, title=kwargs.get('title'), _quantity=quantity)
        if fit.get('is_reliable') is False:
            lines.append(f"⚠ {label}: unreliable{_rigorous_unreliable_reason(fit)}")
        elif fit.get('is_reliable') is True:
            lines.append(f"✓ {label}: reliable")
    ax.legend(fontsize=9)
    if lines:
        ax.text(0.02, 0.98, '\n'.join(lines), transform=ax.transAxes, va='top', ha='left',
                fontsize=8, bbox=dict(facecolor='white', edgecolor='gray', alpha=0.85,
                                      boxstyle='round,pad=0.3'))


def _overlay_curves(results_list, labels, ax, units, kwargs) -> None:
    """One curve per result over its one swept key with several values (``Results._swept_keys``). Each curve has
    the band that ``Results.plot`` draws around it. The figure of some analyses is drawn for each configuration and is
    never a curve over the swept keys (``draws_per_config`` of the view), so such a result has no curve to
    overlay. The curves share one axis, so every result has the same key. The values of all results give the places
    of that axis (``plot.curve_axes``). Every check runs before the first curve is drawn."""
    keys_of = [res._swept_keys() for res in results_list]
    for i, (res, label, keys) in enumerate(zip(results_list, labels, keys_of)):
        if len(keys) != 1:
            raise ValueError(
                f"Result '{label}' (index {i}) is indexed by {keys or 'no swept setting'}. "
                f"compare() overlays results over exactly one swept setting. Call "
                f"result.plot() on each result."
            )
        if res.view.get('draws_per_config'):
            raise ValueError(
                f"Result '{label}' (index {i}) has a figure for each configuration and no curve over {keys[0]}. "
                f"compare() overlays curves. Call result.plot() on each result."
            )
        if keys != keys_of[0]:
            raise ValueError(
                f"compare() overlays curves over the same swept setting. The setting of result '{labels[0]}' (index 0) "
                f"is {keys_of[0][0]}. The setting of result '{label}' (index {i}) is {keys[0]}. Call result.plot() on "
                f"each result."
            )
    quantity = quantity_name(*(res.view for res in results_list))
    axes = _plot.curve_axes([res.dataframe[keys[0]] for res, keys in zip(results_list, keys_of)])
    # A colour of the caller, under either of its names in matplotlib, replaces the colour of each curve.
    style = cbook.normalize_kwargs(kwargs, plt.Line2D)
    # The curves share one axis, so the lines at the values of these arguments are drawn once, with the last curve.
    lines = {name: style.pop(name) for name in ('true_value', 'estimated_values') if name in style}
    for left, res, label, keys, axis, colour in zip(range(len(results_list), 0, -1), results_list, labels, keys_of,
                                                    axes, _plot._colours(len(results_list))):
        _plot.plot_sweep_curve(res.dataframe, setting_col=keys[0], units=units, ax=ax, show=False, label=label,
                               _axis=axis, _quantity=quantity, **fit_errors(res, res.dataframe),
                               **(lines if left == 1 else {}), **{'color': colour, **style})
    ax.legend(fontsize=9)


# The figure of one configuration of each name that a view gives (Results.view['figure']).
FIGURES = {
    'training': _draw_training,
    'extrapolation': _draw_extrapolation,
    'terms': _draw_terms,
    'directions': _draw_directions,
    'precision': _draw_precision,
    'matrix': _draw_matrix,
    'dimensionality': _draw_dimensionality,
}

# The overlay of several results of each name that a view gives (Results.view['overlay']).
OVERLAYS = {
    'training': _overlay_training,
    'extrapolations': _overlay_extrapolations,
    'curves': _overlay_curves,
}

# What one result draws in each overlay, as a message names it.
OVERLAY_WORDS = {
    'training': 'the training curves of one configuration',
    'extrapolations': 'the extrapolation of one configuration',
    'curves': 'a curve over a swept setting',
}
