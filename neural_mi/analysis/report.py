# neural_mi/analysis/report.py
"""The report on the rows of a call: how many reach the estimator, how many each configuration holds out, and the
warnings when they are few. It reads the grid, the split and the estimator of the call.

:func:`warn_small_sample` gives the line of the log and the warning about a small dataset.
:func:`report_checked_rows` is the part of the data check that needs the rows. :func:`scaled_inputs` says which
streams the encoders scale, for that report and for the data check of the streams. :func:`direct_reading` says for the
data check of the streams what the estimators of a call without a network do with the rows.
:func:`warn_covariance_rows` warns when an estimator of the call reads the covariance of padded spike times or of
labels. :func:`warn_if_shift_windows_dead` warns when a call asks for moved windows and its rows cannot move.
"""
import warnings
from typing import Dict, Optional, Tuple

import numpy as np

from neural_mi.analysis.grid import grid_settings
from neural_mi.data.arrays import as_array
from neural_mi.data.check import DirectReading
from neural_mi.data.rows import PHASES_KEY, row_geometry
from neural_mi.defaults import norm_layer_of, setting
from neural_mi.estimators import ESTIMATORS, trains_network
from neural_mi.messages import logger, signal_name, streams_of_each_signal, user_stacklevel
from neural_mi.models.factory import encoders_scale
from neural_mi.places import listed_as
from neural_mi.training.split import block_layout, blocks_have_room, held_out_rows, index_array, too_few_held_out
from neural_mi.transforms import constant_channels


def scaled_inputs(settings: dict, scaled: Optional[Dict[str, Optional[str]]] = None) -> Dict[str, bool]:
    """Whether the encoders this call builds scale the input from each stream: as ``scaled`` says for the stream, by
    default the decision of the call (``_scaled_streams``), when the setting reaches the encoders
    (:func:`neural_mi.models.factory.encoders_scale`)."""
    reaches = encoders_scale(setting(settings, 'use_input_scaling'), settings.get('custom_critic'))
    decided = settings['_scaled_streams'] if scaled is None else scaled
    return {name: reaches and mode is not None for name, mode in decided.items()}


def direct_reading(settings: dict, sweep_grid: Optional[dict] = None) -> Optional[DirectReading]:
    """What the estimators of a call do with the rows that they read without a network. It is None when an estimator of
    the call, or of a configuration of ``sweep_grid``, trains a network, because the encoders of the network then read
    the rows (:func:`scaled_inputs`)."""
    configs = grid_settings(settings, sweep_grid, ('estimator', 'gaussianize'))
    if any(trains_network(p.get('estimator')) for p in configs):
        return None
    scales = [p for p in configs if ESTIMATORS[p['estimator']].scales_columns]
    return DirectReading(
        scales_columns=next((p['estimator'] for p in scales), None),
        divides_by_deviation=next((p['estimator'] for p in scales if not setting(p, 'gaussianize')), None),
        reads_covariance=covariance_reader(settings, sweep_grid))


def covariance_reader(settings: dict, sweep_grid: Optional[dict] = None) -> Optional[str]:
    """The name of the first estimator of a call, or of a configuration of ``sweep_grid``, that reads the covariance of
    the rows, or None. A grid can have it beside an estimator that trains a network."""
    specs = (ESTIMATORS.get(p.get('estimator')) for p in grid_settings(settings, sweep_grid, ('estimator',)))
    return next((spec.name for spec in specs if spec is not None and spec.reads_covariance), None)


def warn_covariance_rows(settings: dict, sweep_grid: Optional[dict], kinds: Dict[str, str]) -> None:
    """Warn when an estimator of the call, or of a configuration of ``sweep_grid``, reads the covariance of rows whose
    covariance does not give the information: the rows of padded spike times, and labels as X or as Y. Labels as the
    condition W only remove the mean of each group of rows. ``kinds`` gives the kind of the rows of each stream of the
    call (:func:`neural_mi.data.processors.stream_kind_of`)."""
    reader = covariance_reader(settings, sweep_grid)
    if reader is None:
        return
    times, labels = ([signal_name(name) for name in streams_of_each_signal(
        [stream for stream, kind in kinds.items() if kind == wanted and stream in streams])]
        for wanted, streams in (('spike_times', ('x', 'y', 'w')), ('categorical', ('x', 'y'))))
    if times:
        warnings.warn(
            f"nmi.Estimator('{reader}') reads the covariance of the rows. The rows of {listed_as(times)} hold spike "
            f"times padded to a common length, so their covariance has no meaning. Give the spikes a bin_size, as in "
            f"nmi.Spikes(data, bin_size=...), so that the rows hold counts.",
            UserWarning, stacklevel=user_stacklevel())
    if labels:
        warnings.warn(
            f"nmi.Estimator('{reader}') gives the information of Gaussian variables with the covariance of the rows. "
            f"The rows of {listed_as(labels)} hold labels, with one column for each label, so the value can be larger "
            f"than the information of the labels. An estimator that trains a network reads labels, as "
            f"nmi.Estimator('infonce') does.",
            UserWarning, stacklevel=user_stacklevel())


def listed(values) -> str:
    """The distinct values, in order, as a phrase: '64', '16 and 64', '16, 32 and 64' (:func:`listed_as`)."""
    return listed_as(list(dict.fromkeys(str(v) for v in values)))


def _held_out_how(n_rows: int, settings: dict) -> str:
    """How a split of ``n_rows`` holds out its rows, as the data check says it: by the caller's test indices, at
    random, or in blocks with the gap that the split leaves on each side of a block (``split.block_layout``). A split
    whose blocks have no room in the rows holds out rows at random (``split.blocks_have_room``)."""
    if settings.get('test_indices') is not None:
        return "by Split(test_indices=...)"
    if setting(settings, 'split_method') == 'random':
        return "at random"
    n_test, k, block, gap = block_layout(n_rows, setting(settings, 'train_fraction'), setting(settings, 'n_test_blocks'),
                                         setting(settings, 'split_gap_fraction'))
    if not k:
        return "in no block"
    if n_test < n_rows and not blocks_have_room(n_rows, n_test, k):
        return "at random"
    more = " or more" if n_test > k * block else ""
    return (f"in {k} {'block' if k == 1 else 'blocks'} of {block}{more} {'row' if block == 1 and not more else 'rows'}, "
            f"with a gap of {gap} {'row' if gap == 1 else 'rows'} on each side of each block")


def held_out_count(n_rows: int, settings: dict) -> int:
    """The held-out rows of ``n_rows``: the caller's own test indices when given, otherwise what
    ``train_fraction`` leaves (``split.held_out_rows``, the count the split itself takes)."""
    test_indices = settings.get('test_indices')
    if test_indices is not None:
        return index_array(test_indices).size
    return held_out_rows(n_rows, setting(settings, 'train_fraction'))


def _scale_of(rows) -> Optional[float]:
    """The standard deviation of the values of ``rows``, computed in 64 bits. The channels are the second axis of
    ``rows``. When every channel is constant (:func:`neural_mi.transforms.constant_channels`), the scale is 0. A row of
    a series without a sample of its own is NaN and is left out. None when no row is left."""
    values = as_array(rows, float)
    values = values[np.isfinite(values.reshape(len(values), -1)).all(axis=1)]
    if not len(values):
        return None
    others = tuple(axis for axis in range(values.ndim) if axis != 1)
    constant = constant_channels(values.std(axis=others), values.min(axis=others), values.max(axis=others))
    return 0.0 if constant.all() else float(values.std())


def report_checked_rows(n_samples: int, unit: str, settings: dict, rows: Optional[dict],
                streams: Optional[dict], sweep_grid: Optional[dict] = None,
                encoder_scales: Optional[Dict[str, bool]] = None, of_pair: Optional[Tuple[int, int]] = None) -> None:
    """The part of the data check that needs the rows: how many reach the estimator, how many are held out,
    and their scale (:func:`_scale_of`). ``rows`` maps the name of each stream to its rows, or to its series in a
    function over time. A signal that several streams read (:func:`neural_mi.messages.streams_of_each_signal`) is
    given once. The held-out rows are counted for every configuration of `sweep_grid`. Rows a spike
    processor built far from unit scale warn when the encoders of a network leave them as they are; a continuous
    stream's scale was checked before its rows were built (neural_mi/data/check.py). A categorical
    processor's rows are one-hot vectors, probabilities or the number of the labels of each category in each slot,
    with no unit to remove. `encoder_scales` says for each stream
    whether the encoders scale its input (:func:`scaled_inputs`). Where the pairs of channels of a call keep different
    rows, ``n_samples`` counts the rows of the pair with the fewest and `of_pair` names this pair."""
    warn_scale_factor_above, check_first_rows = setting(settings, 'warn_scale_factor_above'), setting(settings, 'check_first_rows')
    trained = [p for p in grid_settings(settings, sweep_grid, ('estimator', 'train_fraction', 'batch_size',
                                                                   'split_method', 'n_test_blocks', 'split_gap_fraction'))
               if trains_network(p.get('estimator'))]
    counts = sorted({held_out_count(n_samples, p) for p in trained})
    ways = sorted({_held_out_how(n_samples, p) for p in trained})
    if not trained:
        held = "an estimate without a network holds none out"
    elif len(counts) == 1 and len(ways) == 1:
        held = f"{counts[0]} of them held out {ways[0]}"
    elif len(counts) == 1:
        held = f"{counts[0]} of them held out, in blocks that vary with the settings of the split"
    else:
        held = f"{counts[0]} to {counts[-1]} of them held out, as Split(train_fraction=...) varies"
    short = sorted((held_out_count(n_samples, p), setting(p, 'batch_size')) for p in trained
                   if too_few_held_out(held_out_count(n_samples, p), setting(p, 'batch_size')))
    if short:
        # The count only. The warnings about the held-out curve name it when it changes how a result reads.
        _, batch = short[0]
        held += (f", fewer than one training batch (Training(batch_size={batch}))"
                 + (" in some configurations of the grid" if len(short) < len(trained) else ""))
    scales = []
    for name in streams_of_each_signal(rows or {}):
        # The first rows tell the scale; reading every row would copy a large dataset.
        scale = _scale_of(rows[name][:check_first_rows])
        if scale is None:
            continue
        scales.append(f"{signal_name(name)} {scale:.3g}")
        stream = (streams or {}).get(name)
        kind = stream.processor if stream is not None else None
        if (trained and kind == 'spike' and not 1.0 / warn_scale_factor_above <= scale <= warn_scale_factor_above
                and not (encoder_scales or {}).get(name, False)):
            side = stream.params or {}
            if side.get('bin_size') is not None and side.get('convert_counts_to_rates'):
                held_in = ("They hold spike rates, the counts of each bin divided by the bin width. "
                           "nmi.Spikes(convert_counts_to_rates=False) keeps the counts.")
            elif side.get('bin_size') is not None:
                held_in = ("They hold spike counts per bin. nmi.Spikes(convert_counts_to_rates=True) gives rates, "
                           "the counts of each bin divided by the bin width.")
            else:
                held_in = "They hold spike times within each window, in the time unit of the signal."
            warnings.warn(
                f"The rows of the spike signal {signal_name(name)} have a typical scale of {scale:.3g}, more than "
                f"a factor of Preprocessing(warn_scale_factor_above={warn_scale_factor_above:g}) from unit scale, where the networks start. "
                f"{held_in} Model(use_input_scaling=True), the default, divides them by one number for the whole "
                f"signal. That removes the unit and keeps the neurons' relative scales.",
                UserWarning, stacklevel=user_stacklevel(),
            )
    logger.info(f"Data check: {_that_reach(n_samples, unit, of_pair)} the estimator, {held}."
                + (f" Every other pair keeps as many {unit} or more." if of_pair is not None else "")
                + (f" {'Their scale' if of_pair is None else f'The scale of all {unit} of the call'} is "
                   f"{listed_as(scales)}." if scales else ""))


def _that_reach(n_samples: int, unit: str, of_pair: Optional[Tuple[int, int]]) -> str:
    """The rows that reach the estimator, for the start of a sentence: their number, and their pair of channels where
    the pairs of a call keep different rows."""
    whose = '' if of_pair is None else f' of the pair {of_pair}'
    return f"{n_samples} {_one(unit) if n_samples == 1 else unit}{whose} {'reaches' if n_samples == 1 else 'reach'}"


def _one(unit: str) -> str:
    """The word ``unit`` (``'windows'`` or ``'rows'``) for one of them."""
    return unit[:-1] if unit.endswith('s') else unit


def warn_small_sample(n_samples: int, unit: str, settings: dict, rows: Optional[dict] = None,
                      streams: Optional[dict] = None, sweep_grid: Optional[dict] = None,
                      encoder_scales: Optional[Dict[str, bool]] = None, dropped: Optional[str] = None,
                      of_pair: Optional[Tuple[int, int]] = None, *, advise_rigorous: bool) -> None:
    """The warning for a small dataset, whether the caller passed arrays or the
    library windowed the data (``unit`` is 'windows' or 'rows'): too few rows
    in all. The rows' part of the data check (:func:`report_checked_rows`) is reported
    here, where their count is known. It says when fewer rows are held out than
    one training batch, which is not a warning of its own: it costs the curve
    only where the curve then cannot be read, and every warning about the curve
    names the count (:func:`neural_mi.training.epochs.warn_about_curve`). The
    advice reads the settings of every configuration of `sweep_grid`. The warning
    adds ``dropped``, the sentence about the windows that the call dropped
    (:func:`neural_mi.data.plan.drop_note`). It names ``rigorous=True`` when
    ``advise_rigorous`` says that the call can still turn the correction on
    (``engine.Call.can_add_rigorous``), as it names only the regularisation
    that the call does not use yet. ``of_pair`` names the pair of channels whose
    rows ``n_samples`` counts (:func:`report_checked_rows`)."""
    report_checked_rows(n_samples, unit, settings, rows, streams, sweep_grid, encoder_scales, of_pair)
    warn_rows_below = setting(settings, 'warn_rows_below')
    if not 0 < n_samples < warn_rows_below:
        return
    configs = grid_settings(settings, sweep_grid, ('dropout', 'norm_layer', 'hidden_dim', 'embedding_dim',
                                                       'optimizer', 'optimizer_params', 'estimator'))
    # The advice on regularisation is for a network, so it reads the configurations whose estimator trains one.
    configs = [p for p in configs if trains_network(p.get('estimator'))]
    tips = []
    if any(setting(p, 'dropout') == 0.0 for p in configs):
        tips.append("a Model(dropout=...) above 0")
    if any(norm_layer_of(p) is None for p in configs):
        tips.append("Model(norm_layer='layer')")
    if configs:
        hidden = listed(setting(p, 'hidden_dim') for p in configs)
        embed = listed(setting(p, 'embedding_dim') for p in configs)
        tips.append(f"a smaller Model(hidden_dim=...) (now {hidden}) and Model(embedding_dim=...) (now {embed})")
    if any(not (setting(p, 'optimizer_params') or {}).get('weight_decay') for p in configs):
        tips.append("Training(optimizer='adamw') with a weight_decay in Training(optimizer_params=...)")
    warnings.warn(
        f"Only {_that_reach(n_samples, unit, of_pair)} the estimator, which is fewer than Evaluation(warn_rows_below="
        f"{warn_rows_below}). "
        f"The samples an estimate needs grow "
        f"roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent "
        f"dimensions that carry the shared information and I is the information itself. "
        f"Neither is known before estimating. A few latent dimensions that carry several bits need "
        f"few samples. Many dimensions or little information need far more."
        + (" rigorous=True tests whether the estimate still moves with the sample size." if advise_rigorous else "")
        + (f" At this size regularisation also helps: {listed_as(tips)}." if tips else "")
        + (f" {dropped}" if dropped else ""),
        UserWarning, stacklevel=user_stacklevel(),
    )


def say_offsets(plan, user_set_keys, trains: bool) -> None:
    """Say how the windows of the training rows move at each epoch (``Training(use_random_window_offset=True)``),
    once for a call. A call whose rows move says it in a line of the log, with the offsets that it draws and the
    setting that turns them off. A call whose only offset is 0 does not move its rows. It warns when the caller set
    the setting by name, and says it in a line of the log otherwise (:meth:`neural_mi.data.plan.RowPlan.offsets`).
    A call that trains no network (``trains=False``) has no training rows, so it has no line. It still warns about the
    setting when the caller set it by name."""
    offsets, step = plan.offsets(), float(plan.step)
    if plan.shift:
        if trains:
            drawn = (f"by a time drawn inside one step of {step:g}" if offsets is None else
                     f"by one of {len(offsets)} offsets, the whole multiples of {offsets[1]:g} inside one step of "
                     f"{step:g}")
            by = 'the same time' if offsets is None else 'a whole number of its periods'
            logger.info(f"The windows of the training rows move at each epoch {drawn}. Every signal moves by {by}, so "
                        f"the rows stay paired. Training(use_random_window_offset=False) keeps them in place.")
        return
    still = (f"No time inside one step of {step:g} but 0 is a whole number of the periods of every signal that the "
             f"call reads by its samples, so the rows do not move.")
    if trains:
        still += (" An interpolation reads a signal at any time, as in nmi.Continuous(data, "
                  "interpolation_method='linear'), and lets the rows move.")
    if 'use_random_window_offset' in user_set_keys:
        warnings.warn("Training(use_random_window_offset=True) has no effect here. " + still, UserWarning,
                      stacklevel=user_stacklevel())
    elif trains:
        logger.info(still)


def warn_if_shift_windows_dead(settings: dict, shifts: bool, user_set_keys: set, offsets: bool = False, *,
                               trains: bool) -> None:
    """Warn when an explicit use_random_window_offset=True cannot take effect on this call.

    Rows that the window of a call cuts can move. Rows that a function over time
    builds by offset can move when a stride above one thins them. ``shifts`` says
    whether the rows of this call can move. Only an explicit setting
    warns (a key in `user_set_keys`, the keys present before defaults were
    applied); the schema default stays silent. A call that trains no network
    (``trains=False``) names the setting among the settings that it does not read
    (:func:`neural_mi.validation.warn_ineffective_settings`), so it raises no
    second warning here.
    """
    if 'use_random_window_offset' not in user_set_keys or not trains:
        return
    if settings.get('use_random_window_offset') is not True or shifts or settings.get(PHASES_KEY):
        return
    if row_geometry(settings) is not None or offsets:
        # Rows built by offset at every step of their series (stride=1).
        warnings.warn(
            "Training(use_random_window_offset=True) has no effect here. The rows start one step apart, so a "
            "shift would only relabel them. The rows of a quantity built by time offsets shift when a "
            "stride above one thins them. Set Training(use_random_window_offset=False) to silence this warning.",
            UserWarning, stacklevel=user_stacklevel(),
        )
        return
    warnings.warn(
        "Training(use_random_window_offset=True) has no effect here, because no window cuts the signals. "
        "There are no windows to move. "
        "Set Training(use_random_window_offset=False) to silence this warning.",
        UserWarning, stacklevel=user_stacklevel(),
    )
