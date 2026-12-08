"""The data check: what a call tells about its streams and about the rows that reach the estimator.

The check of the streams (:func:`check_streams`) runs before rows are built. It reads each stream as the
networks will receive it and reports its scale, its spread and the transforms that suit it. The check of the
rows runs once the rows are known. It reports how many rows reach the estimator, how many each configuration
holds out and their scale, and it warns when the rows are few. A call that asks for a shift of the windows that
cannot take effect is told so as well.
"""
import numbers
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from neural_mi.data.rows import PHASES_KEY, row_geometry
from neural_mi.data.shift_windowing import resolve_step_size, safe_n_windows, seconds_to_samples
from neural_mi.defaults import BASE_PARAMS_SCHEMA, CHECK_SETTINGS, norm_layer_of, setting
from neural_mi.messages import logger, user_stacklevel
from neural_mi.preprocessing import ARWhitening, constant_channels, describe, stream_kind


def _spike_population_extent(spikes: list, base_params: dict, side: str = 'x') -> Tuple[float, float]:
    """``(t_start, t_end)`` of a raw spike-time population.

    Follows ``SpikeDataset.get_temporal_extent()``: ``t_start`` is the earliest
    spike across neurons, and ``t_end`` is ``processor_params_<side>['n_seconds']``
    when the caller set it (a recording can extend past its last spike),
    otherwise the latest spike across neurons.
    """
    valid = [np.asarray(st) for st in spikes if len(st) > 0]
    t_start = min((st[0] for st in valid), default=0.0)
    n_seconds = (base_params.get(f'processor_params_{side}') or {}).get('n_seconds')
    if n_seconds is not None:
        t_end = float(n_seconds)
    else:
        t_end = max((st[-1] for st in valid), default=0.0)
    return float(t_start), float(t_end)


def _grid_settings(base_params: dict, sweep_grid: Optional[dict], names) -> List[dict]:
    """The params of every configuration of `sweep_grid` that differs in the settings ``names``:
    `base_params` with the grid's values of those settings in place. A check or a message made once per
    call reads its settings through this, so that it judges every configuration of a grid rather than the
    base configuration alone."""
    from neural_mi.analysis.assemble import split_grid
    varied = {k: v for k, v in (sweep_grid or {}).items() if k in names}
    return [{**base_params, **combo} for combo in split_grid(varied)[0]]


def _listed(values) -> str:
    """The distinct values, in order, as a phrase: '64', '16 and 64', '16, 32 and 64'."""
    distinct = list(dict.fromkeys(str(v) for v in values))
    return distinct[0] if len(distinct) == 1 else f"{', '.join(distinct[:-1])} and {distinct[-1]}"


def _deferred_window_count(x_data, base_params: dict, largest_lag: float = 0.0):
    """``(count, unit)`` of the rows X yields once the tasks have windowed it,
    or None when X's shape does not say.

    A spike population is counted from its time span, a regular stream from its
    length, both in the stream's own units (seconds with a clock or a
    ``sample_rate``, samples otherwise). ``largest_lag`` is taken off the extent,
    since a lag shortens the stretch where X and Y overlap.
    """
    wp = base_params.get('processor_params_x') or {}
    window = wp.get('window_size')
    if isinstance(x_data, list):
        if window is None:
            return None
        t_start, t_end = _spike_population_extent(x_data, base_params, 'x')
        step = resolve_step_size(window, wp.get('step_size'))
        # A plan that shifts leaves one step at its end (neural_mi/data/plan.py).
        span = t_end - t_start - largest_lag - (step if base_params.get('shift_windows') else 0.0)
        return max(0, int((span - window) // step) + 1), 'windows'
    if getattr(x_data, 'ndim', None) is None:
        return None
    if window is None:
        return max(0, x_data.shape[0] - int(round(largest_lag))), 'samples'
    if getattr(x_data, 'ndim', None) != 2:
        return None
    period = 1.0 / wp['sample_rate'] if wp.get('sample_rate') else 1.0
    step = seconds_to_samples(resolve_step_size(window, wp.get('step_size')), period)
    n_rows = x_data.shape[0] - int(round(largest_lag / period))
    return safe_n_windows(max(n_rows, 0), seconds_to_samples(window, period), step,
                          step - 1 if base_params.get('shift_windows') else 0), 'windows'


def _held_out_count(n_rows: int, base_params: dict) -> int:
    """The held-out rows of ``n_rows``: the caller's own test indices when given, otherwise what
    ``train_fraction`` leaves (``trainer.held_out_rows``, the count the split itself takes)."""
    from neural_mi.training.trainer import held_out_rows
    test_indices = base_params.get('test_indices')
    if test_indices is not None:
        return len(test_indices)
    return held_out_rows(n_rows, setting(base_params, 'train_fraction'))


def _report_rows(n_samples: int, unit: str, base_params: dict, rows: Optional[dict],
                 processors: Optional[dict], sweep_grid: Optional[dict] = None,
                 encoder_scales: Optional[Dict[str, bool]] = None) -> None:
    """The part of the data check that needs the rows: how many reach the estimator, how many are held out,
    and their scale. The held-out rows are counted for every configuration of `sweep_grid`. Rows a spike
    processor built far from unit scale warn when the encoders leave them as they are; a continuous
    stream's scale was checked before its rows were built (neural_mi/preprocessing.py). A categorical
    processor's rows are one-hot or probabilities, with no unit to remove. `encoder_scales` says for each stream
    whether the encoders scale its input (:func:`neural_mi.models.factory._encoders_scale`)."""
    from neural_mi.estimators import NONPARAMETRIC
    from neural_mi.training.trainer import too_few_held_out
    scale_band, sample_rows = setting(base_params, 'scale_band'), setting(base_params, 'sample_rows')
    trained = [p for p in _grid_settings(base_params, sweep_grid, ('estimator_name', 'train_fraction',
                                                                   'batch_size'))
               if p.get('estimator_name') not in NONPARAMETRIC]
    counts = sorted({_held_out_count(n_samples, p) for p in trained})
    if not trained:
        held = "a nonparametric estimate holds none out"
    elif len(counts) == 1:
        held = f"{counts[0]} of them held out"
    else:
        held = f"{counts[0]} to {counts[-1]} of them held out, as train_fraction varies"
    short = sorted((_held_out_count(n_samples, p), setting(p, 'batch_size')) for p in trained
                   if too_few_held_out(_held_out_count(n_samples, p), setting(p, 'batch_size')))
    if short:
        # Not a warning: the curve warnings name the count when it matters.
        n_held_out, batch = short[0]
        held += (f", fewer than one training batch (batch_size={batch})"
                 + (" in some configurations of the grid" if len(short) < len(trained) else "")
                 + f", so the held-out curve's noise is large and its ceiling of log({n_held_out}) low")
    scales = []
    for name, data in (rows or {}).items():
        if not (torch.is_tensor(data) or isinstance(data, np.ndarray)) or len(data) == 0:
            continue
        # The first rows tell the scale; reading every row would copy a large dataset.
        sample = data[:sample_rows]
        scale = float(np.std(sample.detach().cpu().numpy() if torch.is_tensor(sample) else sample))
        scales.append(f"{name} {scale:.3g}")
        kind = (processors or {}).get(name)
        if (kind == 'spike' and not 1.0 / scale_band <= scale <= scale_band
                and not (encoder_scales or {}).get(name, False)):
            side = base_params.get(f'processor_params_{name}') or {}
            if side.get('bin_size') is not None:
                held_in = ("They hold spike counts per bin, divided by the bin width when normalize_bins is "
                           "set, which makes them rates. normalize_bins=False keeps the counts.")
            else:
                held_in = "They hold spike times within each window, in the stream's time unit."
            warnings.warn(
                f"The rows {name}'s spike processor builds have a typical scale of {scale:.3g}, more than "
                f"a factor of Preprocessing(scale_band={scale_band:g}) from unit scale, where the networks start. "
                f"{held_in} Model(input_scaling='auto'), the default, divides them by one number for the whole "
                f"stream. That removes the unit and keeps the neurons' relative scales.",
                UserWarning, stacklevel=user_stacklevel(),
            )
    logger.info(f"Data check: {n_samples} {unit} reach the estimator, {held}"
                + (f"; their scale is {', '.join(scales)}" if scales else "") + ".")


def _warn_small_sample(n_samples: int, unit: str, base_params: dict,
                       mode: str = 'estimate', rows: Optional[dict] = None,
                       processors: Optional[dict] = None, sweep_grid: Optional[dict] = None,
                       encoder_scales: Optional[Dict[str, bool]] = None) -> None:
    """The warning for a small dataset, whether the caller passed arrays or the
    library windowed the data (``unit`` is 'samples' or 'windows'): too few rows
    in all. The rows' part of the data check (:func:`_report_rows`) is reported
    here, where their count is known. It says when fewer rows are held out than
    one training batch, which is not a warning of its own: it costs the curve
    only where the curve then cannot be read, and every warning about the curve
    names the count (:func:`neural_mi.training.epochs.warn_about_curve`). The
    advice reads the settings of every configuration of `sweep_grid`."""
    _report_rows(n_samples, unit, base_params, rows, processors, sweep_grid, encoder_scales)
    small_sample = setting(base_params, 'small_sample')
    if not 0 < n_samples < small_sample:
        return
    configs = _grid_settings(base_params, sweep_grid, ('dropout', 'norm_layer', 'hidden_dim', 'embedding_dim',
                                                       'optimizer', 'optimizer_params'))
    tips = []
    if any(setting(p, 'dropout') == 0.0 for p in configs):
        tips.append("a dropout above 0")
    if any(norm_layer_of(p) is None for p in configs):
        tips.append("norm_layer='layer'")
    hidden = _listed(setting(p, 'hidden_dim') for p in configs)
    embed = _listed(setting(p, 'embedding_dim') for p in configs)
    tips.append(f"a smaller hidden_dim (now {hidden}) and embedding_dim (now {embed})")
    if any(not (setting(p, 'optimizer_params') or {}).get('weight_decay') for p in configs):
        tips.append("optimizer='adamw' with a weight_decay in optimizer_params")
    warnings.warn(
        f"Only {n_samples} {unit} reach the estimator, which is fewer than Training(small_sample="
        f"{small_sample}). "
        f"The samples an estimate needs grow "
        f"roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent "
        f"dimensions that carry the shared information and I is the information itself. "
        f"Neither is known before estimating. A few latent dimensions that carry several bits need "
        f"few samples. Many dimensions or little information need far more. "
        f"mode='rigorous' tests whether the estimate still moves with the sample size. At "
        f"this size regularisation also helps: {'; '.join(tips)}.",
        UserWarning, stacklevel=user_stacklevel(),
    )


def _warn_if_shift_windows_dead(base_params: dict, mode: str, shifts: bool,
                                user_set_keys: Optional[set] = None, offsets: bool = False) -> None:
    """Warn when an explicit shift_windows=True cannot take effect on this call.

    Rows a processor cuts from raw streams move in every mode but transfer
    entropy, and rows built by offset move when a stride above one thins them.
    ``shifts`` says whether this call's rows move. Only an explicit setting
    warns (a key in `user_set_keys`, the keys present before defaults were
    applied); the schema default stays silent.
    """
    if user_set_keys is not None and 'shift_windows' not in user_set_keys:
        return
    if base_params.get('shift_windows') is not True or shifts or base_params.get(PHASES_KEY):
        return
    if row_geometry(base_params) is not None or offsets:
        # Rows built by offset at every step of their series (stride=1).
        warnings.warn(
            "shift_windows=True has no effect here: the rows start one step apart, so a shift "
            "would only relabel them. The rows of a quantity built by time offsets shift when a "
            "stride above one thins them. Set Training(shift_windows=False) to silence this warning.",
            UserWarning, stacklevel=user_stacklevel(),
        )
        return
    warnings.warn(
        f"shift_windows=True has no effect for mode='{mode}' here: no processor windows the streams, so "
        "there are no windows to move. "
        f"Set Training(shift_windows=False) to silence this warning.",
        UserWarning, stacklevel=user_stacklevel(),
    )


def check_settings(preprocessing) -> Dict[str, Any]:
    """The settings of the data check (:data:`neural_mi.defaults.CHECK_SETTINGS`) that ``preprocessing``, a
    ``Preprocessing`` or a dict, sets. :func:`neural_mi.defaults.setting` reads each, or its default."""
    given = preprocessing.to_kwargs() if hasattr(preprocessing, 'to_kwargs') else dict(preprocessing or {})
    checks = {name: value for name, value in given.items() if name in CHECK_SETTINGS and value is not None}
    # Checked here, where every path first reads them, so a named quantity refuses a bad value before its
    # own data check runs, as run() does.
    for name, value in checks.items():
        schema = BASE_PARAMS_SCHEMA[name]
        kind = numbers.Integral if schema['type'] is int else numbers.Real
        if isinstance(value, bool) or not isinstance(value, kind) or value < schema['min']:
            raise ValueError(f"Preprocessing({name}={value!r}) must be {'a whole number' if kind is numbers.Integral else 'a number'} "
                             f"of at least {schema['min']:g}.")
    return checks


def _fmt(value: float) -> str:
    return f"{value:.3g}"


def _channel_view(chunk) -> np.ndarray:
    """A stretch of a stream with its channels as columns, without converting its type."""
    array = chunk.detach().cpu().numpy() if torch.is_tensor(chunk) else np.asarray(chunk)
    if array.ndim == 1:
        return array[:, None]
    if array.ndim == 2:
        return array
    return np.moveaxis(array, 1, -1).reshape(-1, array.shape[1])


def _channel_moments(data, rows: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Whether every value of each channel is finite, and each channel's mean and standard deviation over
    every row, read in stretches of ``rows`` rows whose moments combine exactly (Chan et al.), so no more
    than one stretch is copied at a time."""
    finite, n, mean, m2 = None, 0, None, None
    for start in range(0, len(data), rows):
        block = _channel_view(data[start:start + rows]).astype(float)
        ok = np.isfinite(block).all(axis=0)
        finite = ok if finite is None else finite & ok
        count, block_mean = len(block), block.mean(axis=0)
        block_m2 = ((block - block_mean) ** 2).sum(axis=0)
        if mean is None:
            n, mean, m2 = count, block_mean, block_m2
            continue
        delta, total = block_mean - mean, n + count
        mean = mean + delta * count / total
        m2 = m2 + block_m2 + delta ** 2 * n * count / total
        n = total
    return finite, mean, np.sqrt(m2 / max(n, 1))


def _shapes(columns: np.ndarray, std: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For each column of ``columns``, the share of its values equal to its most common value, and its
    standard deviation ``std`` in interquartile ranges (infinite when the quartiles coincide)."""
    ordered = np.sort(columns, axis=0)
    tied = np.empty(ordered.shape[1])
    for j in range(ordered.shape[1]):
        starts = np.flatnonzero(np.r_[True, ordered[1:, j] != ordered[:-1, j], True])
        tied[j] = np.diff(starts).max() / len(ordered)
    q25, q75 = np.quantile(ordered, [0.25, 0.75], axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(q75 > q25, std / (q75 - q25), np.inf)
    return tied, ratio


def _channels(indices) -> str:
    return f"channel {indices[0]}" if len(indices) == 1 else f"channels {indices}"


def check_streams(streams: Dict[str, Any], processors: Dict[str, Optional[str]], *, quantity: str,
                  rate: bool, preprocessing=None, encoder_scales=False) -> None:
    """Report what the streams of a call look like before any network sees them, and change nothing.

    For each regularly sampled stream or array of rows: its channels, their
    scales, whether its encoder scales it and, for a rate quantity on a series,
    how much of each channel's variance its own past predicts linearly. The
    report is logged at the info level. It warns about non-finite and constant
    channels; about channels far from unit scale or zero when the encoder leaves
    them as they are; about channel scales that spread widely, means so far
    from zero that single precision resolves the variation coarsely, and heavy
    tails; and, when the encoder scales the stream, about channels that are
    mostly one repeated value, as padded or sparse rows are. Each warning names
    the option that addresses it.

    ``encoder_scales`` says whether the encoders scale their own inputs
    (``Model(input_scaling=...)``): one answer for every stream, or a stream's
    name to its answer. The check reads every row in stretches of
    ``check_rows`` rows, so it never copies a large stream, fits the own past on
    the first ``check_rows`` rows, and reads quartiles and repeated values from
    the first ``sample_rows``. Its thresholds come from ``preprocessing``
    (:func:`check_settings`).
    """
    asked = describe(preprocessing) or {}
    checks = check_settings(preprocessing)
    scale_band, predicted_share = setting(checks, 'scale_band'), setting(checks, 'predicted_share')
    rows, sample_rows = setting(checks, 'check_rows'), setting(checks, 'sample_rows')
    spread_band, offset_band = setting(checks, 'spread_band'), setting(checks, 'offset_band')
    tail_band, tie_share = setting(checks, 'tail_band'), setting(checks, 'tie_share')
    parts, any_scaled = [], False
    for name, data in streams.items():
        if data is None:
            continue
        kind = stream_kind(data, processors.get(name))
        if kind in ('spike', 'categorical'):
            parts.append(f"{name}: {kind}, rows built by its processor")
            continue
        scaled = bool(encoder_scales.get(name, False) if isinstance(encoder_scales, dict) else encoder_scales)
        finite, mean, std = _channel_moments(data, rows)
        if not finite.all():
            bad = np.flatnonzero(~finite).tolist()
            warnings.warn(
                f"{name} has non-finite values (NaN or infinite) in channel(s) {bad}. Every network that "
                f"receives them produces NaN. Remove or fill them before the call.",
                UserWarning, stacklevel=user_stacklevel())
            parts.append(f"{name}: {len(finite)} channels, {len(bad)} with non-finite values")
            continue
        constant = np.flatnonzero(constant_channels(std)).tolist()
        if constant:
            warnings.warn(
                f"{name} has constant channel(s) {constant}. They carry no information and, under "
                f"Preprocessing(channel='zca'), no direction to sphere. Drop them before the call.",
                UserWarning, stacklevel=user_stacklevel())
        live_index = np.setdiff1d(np.arange(len(std)), constant)
        live, live_mean = std[live_index], mean[live_index]
        line = f"{name}: {len(std)} channels"
        if live.size:
            typical, typical_mean = float(np.median(live)), float(np.median(np.abs(live_mean)))
            line += f", scale {_fmt(live.min())} to {_fmt(live.max())}"
            if scaled:
                any_scaled = True
                line += ", centred and scaled channel by channel by its encoder"
            elif 'channel' not in asked:
                _warn_unit_scale(name, typical, typical_mean, scale_band)
            spread = float(live.max() / live.min())
            if spread > spread_band:
                _warn_spread(name, spread, spread_band, scaled)
            far = live_index[np.abs(live_mean) > offset_band * live].tolist()
            if far:
                warnings.warn(
                    f"{_channels(far).capitalize()} of {name} lie more than Preprocessing(offset_band="
                    f"{offset_band:g}) of their standard deviations from zero. The networks receive the rows in "
                    f"single precision. Single precision resolves the variation of such a channel only coarsely, "
                    f"so no scaling inside a network can recover what is lost. Subtract each channel's mean before the call, "
                    f"while the data are in double precision, or set Preprocessing(channel='zscore'), which "
                    f"centres each channel before the rows are built.",
                    UserWarning, stacklevel=user_stacklevel())
            tied, ratio = _shapes(_channel_view(data[:sample_rows]).astype(float)[:, live_index], live)
            repeated = live_index[tied > tie_share].tolist()
            if repeated and scaled:
                warnings.warn(
                    f"In {_channels(repeated)} of {name}, more than Preprocessing(tie_share={tie_share:g}) of the "
                    f"values are one repeated value, as in padded or sparse rows such as spike rows built by "
                    f"hand. The encoder scales each channel to unit scale. That moves the repeated value away from "
                    f"0 and raises a channel that is quiet because it carries little to the level of the others. "
                    f"Spike rows that a spike processor builds, such as Processing(x='spike') for X, are divided "
                    f"by one number for the whole stream instead, so the padding stays at 0 and quiet neurons stay "
                    f"quiet. Model(input_scaling='none') leaves the rows as they are.",
                    UserWarning, stacklevel=user_stacklevel())
            heavy = live_index[(ratio > tail_band) & np.isfinite(ratio) & (tied <= tie_share)].tolist()
            if heavy:
                warnings.warn(
                    f"{_channels(heavy).capitalize()} of {name} have heavy tails. In each, the standard deviation "
                    f"exceeds Preprocessing(tail_band={tail_band:g}) interquartile ranges. Scaling divides by the "
                    f"standard deviation, which the extreme values set, so most values of such a channel end up "
                    f"close together. Preprocessing(channel='copula') maps each channel through its ranks to a "
                    f"normal distribution before the rows are built, which leaves every quantity unchanged.",
                    UserWarning, stacklevel=user_stacklevel())
        if rate and kind == 'series' and live.size and len(data) > 2:
            columns = _channel_view(data[:rows]).astype(float)
            ar = ARWhitening().fit(columns[:, [j for j in range(columns.shape[1]) if j not in constant]])
            share = max(ar.predicted_)
            line += f", own past predicts up to {share:.1%} of a channel's variance"
            if share > predicted_share and 'time' not in asked:
                line += (" (a large conditioning term, of which the rate is a small residual; "
                         "Preprocessing(time='ar') removes it and leaves the rate unchanged)")
        parts.append(line)
    if parts:
        logger.info(f"Data check for {quantity}: " + "; ".join(parts) + "."
                    + (" Model(input_scaling='none') turns the encoders' scaling off." if any_scaled else ""))


def _warn_unit_scale(name: str, typical: float, typical_mean: float, scale_band: float) -> None:
    """The warning for a stream that its encoder leaves as it is while its channels sit far from unit scale,
    or far from zero."""
    remedy = ("Model(input_scaling='auto'), the default, centres and scales each channel of a continuous stream "
              "inside the network. Preprocessing(channel='zscore') does so before the rows are built. Both leave "
              "every quantity unchanged.")
    if not 1.0 / scale_band <= typical <= scale_band:
        warnings.warn(
            f"The channels of {name} have a typical scale of {_fmt(typical)}, more than a factor of "
            f"Preprocessing(scale_band={scale_band:g}) from unit scale. The networks start from weights sized for "
            f"inputs near unit scale, so the estimate depends on the units. The same dependence can give an "
            f"estimate close to its value at unit scale and close to 0 far from it. {remedy}",
            UserWarning, stacklevel=user_stacklevel())
    elif typical_mean > scale_band:
        warnings.warn(
            f"The channels of {name} have a typical mean of {_fmt(typical_mean)}, more than "
            f"Preprocessing(scale_band={scale_band:g}) from zero. The networks start from weights sized for inputs "
            f"near zero, so an offset this large can hide the variation that carries the information. The "
            f"estimate can then come out far below the information. {remedy}",
            UserWarning, stacklevel=user_stacklevel())


# What giving every channel the same weight does. The warning about widely spread channel scales states it
# whether or not the encoder scales the stream.
_SAME_WEIGHT = ("That is right when the scales differ only by units. When a channel is quiet because it carries "
                "little, scaling lifts its noise to the level of the signal, so the network needs more rows to "
                "learn to ignore it.")


def _warn_spread(name: str, spread: float, spread_band: float, scaled: bool) -> None:
    """The warning for channel scales that spread widely within a stream, which reads differently whether
    the encoder scales each channel or leaves them as they are."""
    if scaled:
        body = ("Its encoder scales each channel to unit scale and so gives every channel the same weight. "
                f"{_SAME_WEIGHT} Model(input_scaling='none') keeps the channels' relative scales. Dividing the "
                "stream by one number before the call, such as its overall standard deviation, then brings it near "
                "unit scale.")
    else:
        body = ("The encoders leave the channels as they are. The loudest channels then dominate what the "
                "networks receive, so the estimate can miss information that the quiet ones carry. "
                "Model(input_scaling='auto'), the default, scales each channel to unit scale inside the network "
                f"and so gives every channel the same weight. {_SAME_WEIGHT}")
    warnings.warn(
        f"The standard deviations of the channels of {name} span a factor of {_fmt(spread)}, more than "
        f"Preprocessing(spread_band={spread_band:g}). {body}", UserWarning, stacklevel=user_stacklevel())
