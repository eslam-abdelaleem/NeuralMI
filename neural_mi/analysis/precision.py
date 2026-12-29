# neural_mi/analysis/precision.py
"""Estimates spike-timing precision of a representation relative to a target.

This module trains a baseline mutual information estimator, then freezes the
network and repeatedly evaluates the *train* partition across a grid of precision
levels (tau). It degrades the data by rounding to bins of width tau or by
uniform jitter of width tau, through :func:`neural_mi.data.corruption.corrupt`,
to find the precision at which mutual information falls. Entries that hold no
measurement, such as unused spike-time slots, are never corrupted.
"""
import torch
import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Union

from neural_mi.defaults import processor_setting, setting
from neural_mi.analysis.task import TRAINED_KEY, make_task
from neural_mi.analysis.assemble import convert_record
from neural_mi.analysis.estimate import floor_at_zero, produced
from neural_mi.analysis.grid import merge_grid_values, network_labels, split_grid
from neural_mi.models.io import with_model_labels
from neural_mi.units import mi_report_units, units_of
from neural_mi.analysis.runner import Batch, run_tasks
from neural_mi.data.plan import RowPlan, TermRows, retention_record
from neural_mi.data.rows import PAIR
from neural_mi.data.corruption import corrupt
from neural_mi.seeds import network_seed
import warnings
from neural_mi.messages import logger, signal_name, user_stacklevel, warn_ignored_settings
from neural_mi.places import listed_as


def _empty_value(stream) -> Optional[float]:
    """The value of an entry that holds no measurement in the windows of the record ``stream``
    (:class:`neural_mi.data.plan.Stream`), or None for a stream whose every entry is a measurement.

    Spike times are windowed into fixed slots padded with ``padding_value``. Binned spikes and labels mark an empty
    entry with zero. Every value of a continuous signal is a measurement. An array without a record is a continuous
    signal.
    """
    if stream.processor in (None, 'continuous'):
        return None
    if stream.processor == 'spike' and stream.params.get('bin_size') is None:
        return float(processor_setting('spike', stream.params, 'padding_value'))
    return 0.0


def _pad(stream) -> float:
    """The pad that a window of spike times adds to every stored time (``start_pad_fraction`` of the window), or 0
    for every other representation."""
    if stream.processor != 'spike' or stream.params.get('bin_size') is not None:
        return 0.0
    return float(processor_setting('spike', stream.params, 'start_pad_fraction')) * float(stream.params['window_size'])


def side_padding(call) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    """The value of an empty entry and the pad of the spike times of X and of Y, read from the records of the call
    (``Call.streams``)."""
    x, y = call.x_stream(), call.streams['y']
    return {'empty_values': (_empty_value(x), _empty_value(y)), 'pads': (_pad(x), _pad(y))}

def run_precision_analysis(
    plan: RowPlan, settings: Dict[str, Any], *,
    corruption_levels: List[float], corrupted_signal: str, corruption_method: str, n_noise_draws: int,
    threshold_fraction: Union[float, List[float]], empty_values: Tuple[Optional[float], Optional[float]],
    pads: Tuple[float, float],
) -> Dict[str, Any]:
    """The MI of one trained network at each corruption level, and the level of spike-timing precision.

    One network is trained at full precision (no corruption). The function
    then freezes the network and evaluates it across a grid of corruption levels
    (*tau*).  The precision threshold is defined as the smallest *tau* at which
    the MI drops below ``threshold_fraction`` × baseline MI. The settings of the analysis arrive resolved
    (:func:`neural_mi.analysis.analyses.analysis_settings`), with the defaults of :func:`neural_mi.coding_precision`.

    Parameters
    ----------
    plan : RowPlan
        The plan of X and Y that the call built (:class:`neural_mi.data.plan.RowPlan`).
    settings : Dict[str, Any]
        Parameters for the MI estimator (model architecture, training schedule, etc.).
        ``reference/PARAMETERS.md`` lists every setting.
    corruption_levels : list of float
        Corruption levels to sweep over (ascending order recommended).  Each value
        is applied to *corrupted_signal* according to *corruption_method*.
    corrupted_signal : {'x', 'y', 'both'}
        Which variable to corrupt during the sweep.  Use ``'both'`` to apply
        the same corruption level simultaneously to X and Y (e.g. to measure
        shared temporal precision).
    corruption_method : {'rounding', 'noise'}
        How corruption is applied. ``'rounding'`` moves every value to the
        centre of its bin of width *tau* (deterministic). ``'noise'`` adds
        uniform noise drawn from U(-tau/2, tau/2). Either way, the entries that
        contain no measurement stay as they are: the unused slots of spike times,
        the empty bins of spikes and the 0 of a label that a window does not
        contain. No spike is created or deleted. A value of 0 of a continuous
        signal is a measurement, so it is corrupted like every other value.
    n_noise_draws : int
        Number of independent noise realizations to average when
        ``corruption_method='noise'``.  Ignored for ``'rounding'``.
    threshold_fraction : float or list of float
        The precision threshold is the smallest *tau* at which MI falls below
        ``threshold_fraction × baseline_MI``.  Each value must be in (0, 1].
        If a list is provided, thresholds are computed for all ratios and
        returned in the ``coding_precision_by_threshold`` dict.
        ``details['coding_precision']`` and ``details['threshold_mi']`` report the values of the largest ratio.

    Returns
    -------
    Dict[str, Any]
        A dictionary with the following keys:

        - ``'samples'`` : list with one dict for each evaluation of the network, with its ``corruption_level``, its
          ``mi`` (float, nats) and, for ``'noise'``, its ``noise_draw_id``.
        - ``'details'`` : dict containing:

          - ``'baseline_mi'``: MI at zero corruption (float, nats).
          - ``'coding_precision'``: the smallest *tau* at which the MI falls below the
            largest ratio of ``threshold_fraction`` (float), or ``None`` if the MI never
            fell below it or the baseline MI is 0 (check with ``is None``, not ``np.isnan``).
          - ``'threshold_fraction'``: the value of ``threshold_fraction`` (scalar or list).
          - ``'threshold_mi'``: the largest ratio times the baseline MI (float, nats).
          - ``'coding_precision_by_threshold'``: dict mapping each ratio to its
            ``{'coding_precision', 'threshold_mi'}`` result (``coding_precision``
            is ``None`` per-ratio under the same not-found condition).
        - ``'windows'`` : dict with the share of the windows that the rows of the baseline keep and the counts
          behind it (:func:`neural_mi.data.plan.retention_record`).
    """
    # 1. Train the baseline at full precision. It goes through the same task as
    # every other analysis, so every Model, Training and Split setting applies to it,
    # and the task hands back the trainer and the dataset for the sweep below.
    logger.info("coding_precision(): training the network on the clean data.")
    # The settings arrive resolved, as for every analysis.
    params = dict(settings)
    # Each level once, with 0 for the exact baseline, and each fraction once, the largest first.
    levels = sorted({0.0, *corruption_levels})
    fractions = sorted(set(np.atleast_1d(threshold_fraction).tolist()), reverse=True)
    # The record of the training run keeps the rows at offset 0 for the corruption below (TrainingRun.x).
    [baseline_results] = run_tasks([make_task(TermRows(plan, PAIR), params, keep_trained=True)])
    # Every evaluation reads the rows of the baseline, so each of its rows in the result gives their windows.
    windows = {key: baseline_results[key] for key in retention_record(None)}
    if TRAINED_KEY not in baseline_results:
        # The baseline network failed to train. The training task warned with the cause. The configuration
        # has no curve, so its values are NaN, as for any network that failed, and the call goes on.
        return {**_without_baseline(levels, fractions, threshold_fraction, corruption_method, corrupted_signal,
                                    baseline_results.get('training_error')), 'windows': windows}
    run = baseline_results.pop(TRAINED_KEY)
    trainer = run.trainer
    device = trainer.device
    # The sweep scores the network that gives the reported estimate. The run left the network of the best epoch
    # loaded, and Evaluation(peak_fraction=...) below 1 can read the estimate at an earlier epoch.
    if run.estimate_state is not None:
        trainer.load_state(run.estimate_state)
    baseline_mi = baseline_results['train_mi']
    model_path = baseline_results.get('model_path')
    scale, unit = mi_report_units(settings)
    logger.info(f"coding_precision(): the network gives {baseline_mi * scale:.3f} {unit} on the clean data.")

    # 3. The Precision Sweep (Inference Only)
    # Every tau scores the training rows behind the reported estimate (train_eval_rows), as the baseline
    # does. The value at tau = 0 is the reported estimate.
    corrupted = "`x` and `y`" if corrupted_signal == 'both' else f"`{corrupted_signal}`"
    logger.info(f"coding_precision(): evaluating the network on {corrupted} corrupted by "
                f"corruption_method='{corruption_method}' at {len(levels) - 1} levels.")
    trainer.model.eval()
    # The rows that the network was scored on (TrainingRun): after a shift the
    # rows of the dataset hold the windows of the last shift drawn, not the
    # rows that this sweep corrupts.
    x_train_raw = run.x[run.estimate_rows, ...]
    y_train_raw = run.y[run.estimate_rows, ...]
    max_eval = setting(settings, 'max_eval_rows')

    # The MI at each tau, and every individual evaluation, one per tau for rounding and one per noise
    # draw for noise, so the caller keeps the values the per-tau mean is made of.
    curve, samples = {}, []

    # Entries that count as no measurement (unused spike-time slots and empty bins)
    # are never corrupted, so neither method invents activity.
    (empty_x, empty_y), (pad_x, pad_y) = empty_values, pads
    noise = corruption_method == 'noise'

    with torch.no_grad():
        for tau in levels:
            # The noise of a level comes from the call's seed and the level (neural_mi/seeds.py). It depends neither on
            # the other levels of the list nor on the state that the training of the baseline left behind.
            noise_seed = network_seed(setting(settings, 'seed'), settings.get('repeat_id', 0),
                                      f'corruption{float(tau)}')
            draws = torch.Generator().manual_seed(noise_seed) if noise_seed is not None else None
            # Noise is averaged over several draws; rounding is deterministic.
            mis = [] if tau > 0 else [baseline_mi]
            for _ in range(0 if tau == 0 else n_noise_draws if noise else 1):
                x_c = (corrupt(x_train_raw, tau, corruption_method, empty_x, generator=draws, offset=pad_x)
                       if corrupted_signal in ('x', 'both') else x_train_raw)
                y_c = (corrupt(y_train_raw, tau, corruption_method, empty_y, generator=draws, offset=pad_y)
                       if corrupted_signal in ('y', 'both') else y_train_raw)
                mis.append(trainer.evaluate(x_c.to(device), y_c.to(device), max_eval))
            curve[tau] = float(np.mean(mis))
            samples += [{'corruption_level': tau, 'mi': mi, **({'noise_draw_id': draw} if noise else {})}
                        for draw, mi in enumerate(mis)]
    # The value at the level 0 is the reported estimate. A reported 0 whose measured value lies below 0 keeps that value
    # as the raw one, as the values of the other levels do. A measured value above 0 of a network that learned nothing
    # comes from the rows of its training and stays in the details of the baseline.
    samples[0]['mi_raw'] = min(baseline_results.get('train_mi_raw', baseline_mi), baseline_mi)

    # The threshold of each fraction and the first level at which the MI falls below it. A network that found no
    # information on the clean data has none to lose.
    coding_precision_by_threshold = {
        fraction: {'coding_precision': next((tau for tau in levels[1:] if curve[tau] < baseline_mi * fraction), None)
                   if baseline_mi > 0 else None,
                   'threshold_mi': baseline_mi * fraction} for fraction in fractions}

    # A negative value at a level means that the estimate has broken. The critic was trained on clean data and scores
    # corrupted inputs, where the value of the estimator has no lower limit. The depth of the fall therefore says how
    # badly the estimate has broken and not how much information the corruption destroyed. One warning names every such
    # level, because the crossing of the threshold before them can still be read.
    below_zero = [tau for tau in levels[1:] if curve[tau] < 0]
    negative = below_zero[0] if below_zero else None
    if not baseline_mi > 0:
        warnings.warn("coding_precision(): the network found no information between the signals on the clean data. "
                      "The corruption has nothing to remove, so the coding precision is None.",
                      UserWarning, stacklevel=user_stacklevel())
    elif negative is not None:
        # Reported as a multiple of the baseline instead of as an absolute value: this runs in nats while the
        # returned frame is converted to the caller's units, so an absolute figure here would not match the curve
        # that the caller prints.
        depth = abs(min(curve.values())) / baseline_mi
        before = levels[levels.index(negative) - 1]
        late = [fraction for fraction, entry in coding_precision_by_threshold.items()
                if entry['coding_precision'] == negative]
        crossing = ("The threshold crossing lies before the first of these levels and is unaffected." if not late else
                    f"No level before it brings the MI below {late[0] * 100:.0f}% of its value on the clean data, so "
                    f"the coding precision lies between {before:g} and {negative:g}. Values between the two in "
                    f"coding_precision(corruption_levels=...) show where.")
        warnings.warn(
            f"coding_precision(): the MI is negative at corruption_level="
            f"{listed_as([f'{tau:g}' for tau in below_zero])}. Its lowest value is {depth:.2g} times the MI on the "
            f"clean data, with a minus sign. "
            f"At these levels the frozen critic reads inputs it was never "
            f"trained for. The value of the estimator has no lower limit there. The "
            f"depth of the fall measures how badly the estimate has broken. MI cannot be "
            f"negative. Those values are reported as 0 and the measured ones are kept "
            f"as estimate_raw in result.repeats. {crossing}",
            UserWarning, stacklevel=user_stacklevel()
        )
    for fraction, entry in coding_precision_by_threshold.items():
        if entry['coding_precision'] is None and baseline_mi > 0:
            warnings.warn(
                f"coding_precision(): the MI never dropped below {fraction * 100:.0f}% of its value on the clean data. "
                f"Larger values in coding_precision(corruption_levels=...) may reach that level.",
                UserWarning, stacklevel=user_stacklevel()
            )

    # The result reports the values of the largest fraction, the first of the list, on their own as well.
    largest = coding_precision_by_threshold[fractions[0]]
    if largest['coding_precision'] is not None:
        logger.info(f"coding_precision(): the MI falls below {fractions[0] * 100:.0f}% of its value on the clean data "
                    f"at the corruption level {largest['coding_precision']:g}.")

    return {
        'samples': samples,
        'windows': windows,
        'details': {
            'baseline_mi': baseline_mi,
            'coding_precision': largest['coding_precision'],
            'threshold_fraction': threshold_fraction,        # original input (scalar or list)
            'threshold_mi': largest['threshold_mi'],
            'coding_precision_by_threshold': coding_precision_by_threshold,  # full multi-threshold dict
            'corruption_method': corruption_method,
            'corrupted_signal': corrupted_signal,
            **({'model_path': model_path} if model_path else {}),
        }
    }


def _without_baseline(levels, fractions, threshold_fraction, corruption_method: str, corrupted_signal: str,
                      error: Optional[str]) -> Dict[str, Any]:
    """The result of a configuration whose baseline network failed to train: NaN at every tau and no threshold,
    with the message of the error as ``training_error`` in the details."""
    nan = float('nan')
    return {
        'samples': [{'corruption_level': tau, 'mi': nan} for tau in levels],
        'details': {
            'baseline_mi': nan,
            'coding_precision': None,
            'threshold_fraction': threshold_fraction,
            'threshold_mi': None,
            'coding_precision_by_threshold': {fraction: {'coding_precision': None, 'threshold_mi': None}
                                              for fraction in fractions},
            'corruption_method': corruption_method,
            'corrupted_signal': corrupted_signal,
            'training_error': error,
        },
    }


# ---------------------------------------------------------------------------
# The producer of coding_precision() and its settings
# ---------------------------------------------------------------------------

def produce_precision(plan, settings, grid, *, ctx, to_bits):
    """One baseline network for each configuration of the grid, evaluated at every tau. The configurations are
    one batch of the runner (:class:`neural_mi.analysis.runner.Batch`), so a call with workers runs them in a
    pool, with the configurations of every value of a list of the call."""
    configs, _ = split_grid(grid)
    config_keys = [k for k in (grid or {}) if k != 'repeat_id']
    kwargs = ctx.get('precision_kwargs') or {}
    applied = settings.get('_transforms') or {}
    transformed = [side for side in ('x', 'y') if side in applied and kwargs.get('corrupted_signal') in (side, 'both')]
    if transformed:
        warnings.warn(
            f"coding_precision(): {listed_as(list(dict.fromkeys(applied[side] for side in transformed)))} transforms "
            f"{listed_as([signal_name(side) for side in transformed])} before the corruption. corruption_levels and "
            f"the coding precision are therefore in the units of the transformed values.",
            UserWarning, stacklevel=user_stacklevel())
    tasks = [(plan, with_model_labels(merge_grid_values(settings, cfg), **network_labels(grid, cid)), kwargs)
             for cid, cfg in enumerate(configs)]
    outs = yield Batch(tasks, _precision_of_configuration, "Coding precision", setting(settings, 'show_progress'))
    rows, details = [], {}
    for cid, (cfg, out) in enumerate(zip(configs, outs)):
        rows.extend(_precision_rows(out, cid, {k: cfg.get(k) for k in config_keys}, to_bits))
        details[cid] = _precision_details(out, to_bits)
    return produced(rows, details, config_keys, mean_cols=())


def _precision_of_configuration(task) -> Dict[str, Any]:
    """:func:`run_precision_analysis` for one configuration, as a task of the runner: the plan, the settings of
    the configuration and the settings of the analysis."""
    plan, params, kwargs = task
    return run_precision_analysis(plan, params, **kwargs)


def _precision_rows(out, cid, values, to_bits) -> List[Dict[str, Any]]:
    """The rows of one baseline network: its MI at every tau and noise draw."""
    rows = []
    for record in out['samples']:
        value, raw = (convert_record({'mi': mi}, to_bits)['mi'] for mi in (record['mi'], record.get('mi_raw')))
        row = {'config_id': cid, **values, 'corruption_level': record['corruption_level'], 'estimate': value}
        # A measured value below 0 is reported as 0 and kept in its own column, and a warning of the call names its
        # level. The crossing of the threshold was read off the measured values. The threshold lies above 0, so the
        # reported values cross it at the same level.
        floor_at_zero(row, 'estimate')
        if raw is not None:
            row['estimate_raw'] = raw
        if 'noise_draw_id' in record:
            row['noise_draw_id'] = record['noise_draw_id']
        rows.append({**row, **out['windows']})
    return rows


def _precision_details(out, to_bits) -> Dict[str, Any]:
    """The details of one baseline network: its MI and its thresholds, in the reported units."""
    info = dict(out['details'])
    scale, _ = units_of(to_bits)
    for key in ('baseline_mi', 'threshold_mi'):
        if info.get(key) is not None:
            info[key] = info[key] * scale
    for entry in (info.get('coding_precision_by_threshold') or {}).values():
        if entry.get('threshold_mi') is not None:
            entry['threshold_mi'] = entry['threshold_mi'] * scale
    return info


def check_precision_settings(call) -> None:
    """The number of the noise draws, reported in a call that draws no noise."""
    if 'n_noise_draws' in call.set_by_caller and call.analysis_settings.get('corruption_method') != 'noise':
        warn_ignored_settings("coding_precision(n_noise_draws=...) (coding_precision(corruption_method='noise') only)")


def prepare_precision(call) -> Dict[str, Any]:
    """The settings of the analysis, with the empty value and the pad of each side from the records of the call."""
    return {'precision_kwargs': {**call.analysis_settings, **side_padding(call)}}

