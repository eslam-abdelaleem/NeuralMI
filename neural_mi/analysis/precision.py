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
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple, Union

from neural_mi.defaults import processor_setting, setting
from neural_mi.analysis.task import TRAINED_KEY, make_task
from neural_mi.analysis.assemble import convert_record
from neural_mi.analysis.estimate import floor_at_zero, produced
from neural_mi.analysis.grid import merge_grid_values, split_grid
from neural_mi.models.io import with_model_labels
from neural_mi.units import mi_report_units, units_of
from neural_mi.analysis.runner import Batch, run_tasks
from neural_mi.data.plan import RowPlan, TermRows, retention_record
from neural_mi.data.rows import PAIR
from neural_mi.data.corruption import corrupt
from neural_mi.seeds import network_seed
import warnings
from neural_mi.messages import logger, user_stacklevel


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


def _pad(stream, window: Optional[float]) -> float:
    """The pad that a window of spike times adds to every stored time (``start_pad_fraction`` of the window), or 0
    for every other representation. ``window`` is the window of X, for a record that has none of its own."""
    if stream is None or stream.processor != 'spike' or stream.params.get('bin_size') is not None:
        return 0.0
    window = stream.params.get('window_size') or window
    return float(processor_setting('spike', stream.params, 'start_pad_fraction') or 0.0) * float(window or 0.0)


def side_padding(call) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    """The value of an empty entry and the pad of the spike times of X and of Y, read from the records of the call
    (``Call.streams``). Y reads X's record where the call has no Y, and its empty value with X's record when it has
    no processor of its own."""
    x = call.x_stream()
    y = call.streams.get('y') or x
    window = x.params.get('window_size') if x.processor is not None else None
    return {'empty_values': (_empty_value(x), _empty_value(y if y.processor is not None else x)),
            'pads': (_pad(x, window), _pad(y, window))}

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
          ``mi`` (float, nats) and, for ``'noise'``, its ``noise_sample``.
        - ``'dataframe'`` : pd.DataFrame with columns ``corruption_level``, ``train_mi``, ``train_mi_std`` and
          ``test_eval_rows`` (one row per corruption level).
        - ``'details'`` : dict containing:

          - ``'baseline_mi'``: MI at zero corruption (float, nats).
          - ``'coding_precision'``: the smallest *tau* at which the MI falls below the
            largest ratio of ``threshold_fraction`` (float), or ``None`` if the MI never
            fell below it (check with ``is None``, not ``np.isnan``).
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
    # The record of the training run keeps the rows at offset 0 for the corruption below (TrainingRun.x).
    [baseline_results] = run_tasks([make_task(TermRows(plan, PAIR), params, keep_trained=True)])
    # Every evaluation reads the rows of the baseline, so each of its rows in the result gives their windows.
    windows = {key: baseline_results[key] for key in retention_record(None)}
    if TRAINED_KEY not in baseline_results:
        # The baseline network failed to train. The training task warned with the cause. The configuration
        # has no curve, so its values are NaN, as for any network that failed, and the call goes on.
        return {**_without_baseline(corruption_levels, threshold_fraction, corruption_method, corrupted_signal,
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
    # does, so the value at tau = 0 is the reported estimate.
    corrupted = "`x` and `y`" if corrupted_signal == 'both' else f"`{corrupted_signal}`"
    logger.info(f"coding_precision(): evaluating the network on {corrupted} corrupted by "
                f"corruption_method='{corruption_method}' at {len(corruption_levels)} levels.")
    trainer.model.eval()
    # The rows that the network was scored on (TrainingRun): after a shift the
    # rows of the dataset hold the windows of the last shift drawn, not the
    # rows that this sweep corrupts.
    x_train_raw = run.x[run.estimate_rows, ...]
    y_train_raw = run.y[run.estimate_rows, ...]
    max_eval = setting(settings, 'max_eval_rows')

    results_list = []
    # Every individual evaluation, one per tau for rounding and one per noise
    # draw for noise, so the caller keeps the values the per-tau mean is made of.
    samples = []

    # Force 0.0 into the grid to log the exact baseline
    sorted_tau = sorted(list(set([0.0] + corruption_levels)))

    # Entries that count as no measurement (unused spike-time slots and empty bins)
    # are never corrupted, so neither method invents activity.
    (empty_x, empty_y), (pad_x, pad_y) = empty_values, pads
    noise = corruption_method == 'noise'
    # The noise comes from the call's seed (neural_mi/seeds.py), not from
    # whatever state the baseline's training left behind.
    noise_seed = network_seed(setting(settings, 'seed'), settings.get('repeat_id', 0), 'corruption')
    draws = torch.Generator().manual_seed(noise_seed) if noise_seed is not None else None

    with torch.no_grad():
        for tau in sorted_tau:
            # Noise is averaged over several draws; rounding is deterministic.
            mis = []
            for _ in range(n_noise_draws if noise and tau > 0 else 1):
                x_c = (corrupt(x_train_raw, tau, corruption_method, empty_x, generator=draws, offset=pad_x)
                       if corrupted_signal in ('x', 'both') else x_train_raw)
                y_c = (corrupt(y_train_raw, tau, corruption_method, empty_y, generator=draws, offset=pad_y)
                       if corrupted_signal in ('y', 'both') else y_train_raw)
                mis.append(trainer.evaluate(x_c.to(device), y_c.to(device), max_eval))
                sample = {'corruption_level': tau, 'mi': mis[-1]}
                if noise:
                    sample['noise_sample'] = len(mis) - 1
                samples.append(sample)
            results_list.append({'corruption_level': tau, 'train_mi': float(np.mean(mis)),
                                 'train_mi_std': float(np.std(mis)) if noise else float('nan'),
                                 'test_eval_rows': len(run.estimate_rows)})

    df = pd.DataFrame(results_list)

    # A negative swept value means the estimator has left the region where its
    # output is interpretable, not that information went below zero. The critic
    # is frozen on clean data and then scored on corrupted inputs, and InfoNCE's
    # bound is unbounded below, so the magnitude reports how badly the bound has
    # broken instead of how much information the corruption destroyed. Warn on
    # the first one, because the threshold crossing above it is still readable
    # and a reader plotting the tail otherwise has nothing telling them so.
    _neg = df[(df['corruption_level'] > 0) & (df['train_mi'] < 0)]
    if not _neg.empty:
        _first = _neg.iloc[0]
        _worst = df['train_mi'].min()
        # Reported as a multiple of baseline instead of as an absolute value:
        # this runs in nats while the returned frame is converted to the caller's
        # units, so an absolute figure here would not match the curve the
        # caller prints.
        _depth = abs(_worst) / baseline_mi if baseline_mi else float('inf')
        warnings.warn(
            f"coding_precision(): MI goes negative from corruption_level={_first['corruption_level']:g} onward and "
            f"reaches roughly {_depth:.0f}x the baseline in the opposite direction. "
            f"Past this point the frozen critic is evaluated on inputs it was never "
            f"trained for. The estimator's lower bound is unbounded below there. The "
            f"depth of the fall measures how badly the bound has broken. MI cannot be "
            f"negative. Those values are reported as 0 and the measured ones are kept "
            f"as estimate_raw in result.repeats. The threshold crossing lies before that "
            f"point and is unaffected.",
            UserWarning, stacklevel=user_stacklevel()
        )

    # 4. Find Precision Threshold(s)
    # Normalise threshold_fraction to a list for uniform handling
    if isinstance(threshold_fraction, (int, float)):
        ratio_list = [float(threshold_fraction)]
    else:
        ratio_list = sorted([float(r) for r in threshold_fraction], reverse=True)

    coding_precision_by_threshold = {}
    for ratio in ratio_list:
        threshold_value_i = baseline_mi * ratio
        tau_i = None
        for _, row in df.iterrows():
            if row['corruption_level'] > 0 and row['train_mi'] < threshold_value_i:
                tau_i = row['corruption_level']
                break
        if tau_i is None:
            warnings.warn(
                f"coding_precision(): the MI never dropped below {ratio*100:.0f}% of its value on the clean data. "
                f"Larger values in coding_precision(corruption_levels=...) may reach that level.",
                UserWarning, stacklevel=user_stacklevel()
            )
        coding_precision_by_threshold[ratio] = {
            'coding_precision': tau_i,
            'threshold_mi': threshold_value_i,
        }

    # The result reports the values of the largest ratio, the first of the list, on their own as well.
    largest_ratio = ratio_list[0]
    coding_precision = coding_precision_by_threshold[largest_ratio]['coding_precision']
    threshold_mi = coding_precision_by_threshold[largest_ratio]['threshold_mi']
    if coding_precision is None:
        logger.info(f"coding_precision(): the MI stays above {largest_ratio*100:.0f}% of its value on the clean data "
                    f"at every corruption level.")
    else:
        logger.info(f"coding_precision(): the MI falls below {largest_ratio*100:.0f}% of its value on the clean data "
                    f"at the corruption level {coding_precision:g}.")

    return {
        'samples': samples,
        'dataframe': df,
        'windows': windows,
        'details': {
            'baseline_mi': baseline_mi,
            'coding_precision': coding_precision,
            'threshold_fraction': threshold_fraction,        # original input (scalar or list)
            'threshold_mi': threshold_mi,        # of the largest ratio
            'coding_precision_by_threshold': coding_precision_by_threshold,  # full multi-threshold dict
            'corruption_method': corruption_method,
            'corrupted_signal': corrupted_signal,
            **({'model_path': model_path} if model_path else {}),
        }
    }


def _without_baseline(corruption_levels, threshold_fraction, corruption_method: str, corrupted_signal: str,
                      error: Optional[str]) -> Dict[str, Any]:
    """The result of a configuration whose baseline network failed to train: NaN at every tau and no threshold,
    with the message of the error as ``training_error`` in the details."""
    taus = sorted(set([0.0] + list(corruption_levels)))
    ratios = ([float(threshold_fraction)] if isinstance(threshold_fraction, (int, float))
              else sorted((float(r) for r in threshold_fraction), reverse=True))
    nan = float('nan')
    return {
        'samples': [{'corruption_level': tau, 'mi': nan} for tau in taus],
        'dataframe': pd.DataFrame({'corruption_level': taus, 'train_mi': nan, 'train_mi_std': nan, 'test_eval_rows': nan}),
        'details': {
            'baseline_mi': nan,
            'coding_precision': None,
            'threshold_fraction': threshold_fraction,
            'threshold_mi': None,
            'coding_precision_by_threshold': {r: {'coding_precision': None, 'threshold_mi': None} for r in ratios},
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
    tasks = [(plan, with_model_labels(merge_grid_values(settings, cfg), **cfg), kwargs) for cfg in configs]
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
    """The rows of one baseline network: its MI at every tau and noise sample."""
    rows = []
    for record in out['samples']:
        value = convert_record({'mi': record['mi']}, to_bits)['mi']
        row = {'config_id': cid, **values, 'corruption_level': record['corruption_level'], 'estimate': value}
        # Past the point where the curve crosses zero the frozen critic's bound
        # has broken. Those values are reported as 0, measured ones kept, and
        # precision.py's warning says so. The threshold is read off the
        # measured curve, and a crossing of a positive threshold is the same
        # either way.
        floor_at_zero(row, 'estimate')
        if 'noise_sample' in record:
            row['noise_sample'] = record['noise_sample']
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
        warnings.warn(
            "These settings have no effect in this call and are ignored: coding_precision(n_noise_draws=...) "
            "(coding_precision(corruption_method='noise') only).", UserWarning, stacklevel=user_stacklevel())


def prepare_precision(call) -> Dict[str, Any]:
    """The settings of the analysis, with the empty value and the pad of each side from the records of the call."""
    return {'precision_kwargs': {**call.analysis_settings, **side_padding(call)}}

