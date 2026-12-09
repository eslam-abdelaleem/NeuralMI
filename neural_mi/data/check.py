"""The data check of the streams: what a call tells about its streams before rows are built.

The check of the streams (:func:`check_streams`) reads each stream as the networks will receive it and reports
its scale, its spread and the transforms that suit it. The report on the rows that reach the estimator reads the
grid, the split and the estimator of the call, so it sits beside the plans of a call
(:func:`neural_mi.analysis.estimate._warn_small_sample`).
"""
import numbers
import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from neural_mi.config import SIGNALS
from neural_mi.defaults import BASE_PARAMS_SCHEMA, CHECK_SETTINGS, setting
from neural_mi.messages import logger, signal_name, user_stacklevel
from neural_mi.data.processors import stream_kind_of
from neural_mi.transforms import ARWhitening, constant_channels, describe


def _spike_population_extent(spikes: list, base_params: dict, side: str = 'x') -> Tuple[float, float]:
    """``(t_start, t_end)`` of a raw spike-time population.

    Follows ``SpikeDataset.get_temporal_extent()``: ``t_start`` is the earliest
    spike across neurons, and ``t_end`` is ``processor_params_<side>['duration']``
    when the caller set it (a recording can extend past its last spike),
    otherwise the latest spike across neurons.
    """
    valid = [np.asarray(st) for st in spikes if len(st) > 0]
    t_start = min((st[0] for st in valid), default=0.0)
    duration = (base_params.get(f'processor_params_{side}') or {}).get('duration')
    if duration is not None:
        t_end = float(duration)
    else:
        t_end = max((st[-1] for st in valid), default=0.0)
    return float(t_start), float(t_end)


def check_settings(preprocessing) -> Dict[str, Any]:
    """The settings of the data check (:data:`neural_mi.defaults.CHECK_SETTINGS`) that ``preprocessing``, a
    ``Preprocessing`` or a dict, sets. :func:`neural_mi.defaults.setting` reads each, or its default."""
    given = preprocessing.settings() if hasattr(preprocessing, 'settings') else dict(preprocessing or {})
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
                  rate: bool, preprocessing=None, encoder_scales=False, missing=None) -> None:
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
    (``Model(use_input_scaling=...)``): one answer for every stream, or a stream's
    name to its answer. The check reads every row in stretches of
    ``check_rows_at_once`` rows, so it never copies a large stream, fits the own past on
    the first ``check_rows_at_once`` rows, and reads quartiles and repeated values from
    the first ``check_first_rows``. Its thresholds come from ``preprocessing``
    (:func:`check_settings`). ``missing`` marks the rows of a series that have
    no sample of their own, and the check reads the other rows.
    """
    asked = describe(preprocessing) or {}
    checks = check_settings(preprocessing)
    warn_scale_factor_above, warn_predictable_fraction_above = setting(checks, 'warn_scale_factor_above'), setting(checks, 'warn_predictable_fraction_above')
    rows, check_first_rows = setting(checks, 'check_rows_at_once'), setting(checks, 'check_first_rows')
    warn_scale_spread_above, warn_offset_above = setting(checks, 'warn_scale_spread_above'), setting(checks, 'warn_offset_above')
    warn_heavy_tail_above, warn_constant_fraction_above = setting(checks, 'warn_heavy_tail_above'), setting(checks, 'warn_constant_fraction_above')
    parts, any_scaled = [], False
    for name, data in streams.items():
        if data is None:
            continue
        # A processor whose rows are not continuous builds them itself (data.processors.stream_kind_of). Spike
        # times passed without a processor count as a spike stream.
        processor = processors.get(name)
        if stream_kind_of(processor) != 'continuous' or isinstance(data, list):
            parts.append(f"{signal_name(name)}: the rows that nmi.{SIGNALS[processor or 'spike'].__name__}() builds")
            continue
        series = np.ndim(data) <= 2
        marks = None if missing is None else missing.get(name)
        if marks is not None:
            kept = ~np.asarray(marks, dtype=bool)
            data = data[torch.as_tensor(kept)] if torch.is_tensor(data) else np.asarray(data)[kept]
        scaled = bool(encoder_scales.get(name, False) if isinstance(encoder_scales, dict) else encoder_scales)
        finite, mean, std = _channel_moments(data, rows)
        if not finite.all():
            bad = np.flatnonzero(~finite).tolist()
            warnings.warn(
                f"The signal {signal_name(name)} has non-finite values (NaN or infinite) in channel(s) {bad}. Every network that "
                f"receives them produces NaN. Remove or fill them before the call.",
                UserWarning, stacklevel=user_stacklevel())
            parts.append(f"{signal_name(name)}: {len(finite)} channels, {len(bad)} with non-finite values")
            continue
        constant = np.flatnonzero(constant_channels(std)).tolist()
        if constant:
            warnings.warn(
                f"The signal {signal_name(name)} has constant channel(s) {constant}. They carry no information and, under "
                f"Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.",
                UserWarning, stacklevel=user_stacklevel())
        live_index = np.setdiff1d(np.arange(len(std)), constant)
        live, live_mean = std[live_index], mean[live_index]
        line = f"{signal_name(name)}: {len(std)} channels"
        if live.size:
            typical, typical_mean = float(np.median(live)), float(np.median(np.abs(live_mean)))
            line += f", scale {_fmt(live.min())} to {_fmt(live.max())}"
            if scaled:
                any_scaled = True
                line += ", centred and scaled channel by channel by its encoder"
            elif 'channel' not in asked:
                _warn_unit_scale(name, typical, typical_mean, warn_scale_factor_above)
            spread = float(live.max() / live.min())
            if spread > warn_scale_spread_above:
                _warn_spread(name, spread, warn_scale_spread_above, scaled)
            far = live_index[np.abs(live_mean) > warn_offset_above * live].tolist()
            if far:
                warnings.warn(
                    f"{_channels(far).capitalize()} of the signal {signal_name(name)} lie more than Preprocessing(warn_offset_above="
                    f"{warn_offset_above:g}) of their standard deviations from zero. The networks receive the rows in "
                    f"single precision. Single precision resolves the variation of such a channel only coarsely, "
                    f"so no scaling inside a network can recover what is lost. Subtract each channel's mean before the call, "
                    f"while the data are in double precision, or set Preprocessing(channel_transform='std'), which "
                    f"centres each channel before the rows are built.",
                    UserWarning, stacklevel=user_stacklevel())
            tied, ratio = _shapes(_channel_view(data[:check_first_rows]).astype(float)[:, live_index], live)
            repeated = live_index[tied > warn_constant_fraction_above].tolist()
            if repeated and scaled:
                warnings.warn(
                    f"In {_channels(repeated)} of the signal {signal_name(name)}, more than Preprocessing(warn_constant_fraction_above={warn_constant_fraction_above:g}) of the "
                    f"values are one repeated value, as in padded or sparse rows such as spike rows built by "
                    f"hand. The encoder scales each channel to unit scale. That moves the repeated value away from "
                    f"0 and raises a channel that is quiet because it carries little to the level of the others. "
                    f"The rows of a record of spikes (nmi.Spikes) are divided by one number for the whole stream "
                    f"instead, so the padding stays at 0 and quiet neurons stay quiet. Model(use_input_scaling=False) "
                    f"leaves the rows as they are.",
                    UserWarning, stacklevel=user_stacklevel())
            heavy = live_index[(ratio > warn_heavy_tail_above) & np.isfinite(ratio) & (tied <= warn_constant_fraction_above)].tolist()
            if heavy:
                warnings.warn(
                    f"{_channels(heavy).capitalize()} of the signal {signal_name(name)} have heavy tails. In each, the standard deviation "
                    f"exceeds Preprocessing(warn_heavy_tail_above={warn_heavy_tail_above:g}) interquartile ranges. Scaling divides by the "
                    f"standard deviation, which the extreme values set, so most values of such a channel end up "
                    f"close together. Preprocessing(channel_transform='copula') maps each channel through its ranks to a "
                    f"normal distribution before the rows are built, which leaves every quantity unchanged.",
                    UserWarning, stacklevel=user_stacklevel())
        if rate and series and live.size and len(data) > 2:
            columns = _channel_view(data[:rows]).astype(float)
            ar = ARWhitening().fit(columns[:, [j for j in range(columns.shape[1]) if j not in constant]])
            share = max(ar.predicted_)
            line += f", own past predicts up to {share:.1%} of a channel's variance"
            if share > warn_predictable_fraction_above and 'time' not in asked:
                line += (f" (more than Preprocessing(warn_predictable_fraction_above="
                         f"{warn_predictable_fraction_above:g}): a large conditioning term, of which the rate is a small "
                         f"residual. Preprocessing(time_transform='ar') removes it and leaves the rate unchanged)")
        parts.append(line)
    if parts:
        logger.info(f"Data check for {quantity}: " + "; ".join(parts) + "."
                    + (" Model(use_input_scaling=False) turns the encoders' scaling off." if any_scaled else ""))


def _warn_unit_scale(name: str, typical: float, typical_mean: float, warn_scale_factor_above: float) -> None:
    """The warning for a stream that its encoder leaves as it is while its channels sit far from unit scale,
    or far from zero."""
    remedy = ("Model(use_input_scaling=True), the default, centres and scales each channel of a continuous stream "
              "inside the network. Preprocessing(channel_transform='std') does so before the rows are built. Both leave "
              "every quantity unchanged.")
    if not 1.0 / warn_scale_factor_above <= typical <= warn_scale_factor_above:
        warnings.warn(
            f"The channels of the signal {signal_name(name)} have a typical scale of {_fmt(typical)}, more than a factor of "
            f"Preprocessing(warn_scale_factor_above={warn_scale_factor_above:g}) from unit scale. The networks start from weights sized for "
            f"inputs near unit scale, so the estimate depends on the units. The same dependence can give an "
            f"estimate close to its value at unit scale and close to 0 far from it. {remedy}",
            UserWarning, stacklevel=user_stacklevel())
    elif typical_mean > warn_scale_factor_above:
        warnings.warn(
            f"The channels of the signal {signal_name(name)} have a typical mean of {_fmt(typical_mean)}, more than "
            f"Preprocessing(warn_scale_factor_above={warn_scale_factor_above:g}) from zero. The networks start from weights sized for inputs "
            f"near zero, so an offset this large can hide the variation that carries the information. The "
            f"estimate can then come out far below the information. {remedy}",
            UserWarning, stacklevel=user_stacklevel())


# What giving every channel the same weight does. The warning about widely spread channel scales states it
# whether or not the encoder scales the stream.
_SAME_WEIGHT = ("That is right when the scales differ only by units. When a channel is quiet because it carries "
                "little, scaling lifts its noise to the level of the signal, so the network needs more rows to "
                "learn to ignore it.")


def _warn_spread(name: str, spread: float, warn_scale_spread_above: float, scaled: bool) -> None:
    """The warning for channel scales that spread widely within a stream, which reads differently whether
    the encoder scales each channel or leaves them as they are."""
    if scaled:
        body = ("Its encoder scales each channel to unit scale and so gives every channel the same weight. "
                f"{_SAME_WEIGHT} Model(use_input_scaling=False) keeps the channels' relative scales. Dividing the "
                "stream by one number before the call, such as its overall standard deviation, then brings it near "
                "unit scale.")
    else:
        body = ("The encoders leave the channels as they are. The loudest channels then dominate what the "
                "networks receive, so the estimate can miss information that the quiet ones carry. "
                "Model(use_input_scaling=True), the default, scales each channel to unit scale inside the network "
                f"and so gives every channel the same weight. {_SAME_WEIGHT}")
    warnings.warn(
        f"The standard deviations of the channels of the signal {signal_name(name)} span a factor of {_fmt(spread)}, more than "
        f"Preprocessing(warn_scale_spread_above={warn_scale_spread_above:g}). {body}", UserWarning, stacklevel=user_stacklevel())
