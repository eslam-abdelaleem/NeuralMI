"""The data check of the streams: what a call tells about its streams before rows are built.

The check of the streams (:func:`check_streams`) reads each stream as the rows of the call will read it and reports
its scale, its spread and the transforms that suit it. The report on the rows that reach the estimator reads the
grid, the split and the estimator of the call, so it sits beside the plans of a call
(:func:`neural_mi.analysis.report.warn_small_sample`). :func:`data_check_settings` reads the settings of the check from
a ``Preprocessing``. :func:`unread_checks` says which of them the check reads for no signal of a call.
"""
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from neural_mi.config import SIGNALS
from neural_mi.data.arrays import as_array, not_finite, not_finite_text, refuse_not_finite
from neural_mi.defaults import CHECK_SETTINGS, OFFSET_LIMITS, setting
from neural_mi.messages import logger, signal_name, streams_of_each_signal, user_stacklevel
from neural_mi.data.processors import builds_its_rows
from neural_mi.transforms import ARWhitening, constant_channels, describe


@dataclass(frozen=True)
class DirectReading:
    """What the estimators of a call without a network do with the columns of the rows, which they read directly
    (:func:`neural_mi.analysis.report.direct_reading`). A property of a channel, such as its scale, changes the estimate
    of one estimator and leaves the estimate of another as it is. The data check warns where it changes the estimate.
    Each field gives the name of an estimator of the call, or None when no estimator of the call does this.

    The estimator ``scales_columns`` brings each column to unit scale, so every channel has the same weight (KSG).
    The estimator ``divides_by_deviation`` does so with the standard deviation of the column (KSG with
    ``gaussianize=False``). The estimator ``reads_covariance`` reads the covariance of the rows (the Gaussian
    estimator).
    """
    scales_columns: Optional[str] = None
    divides_by_deviation: Optional[str] = None
    reads_covariance: Optional[str] = None


def data_check_settings(preprocessing) -> Dict[str, Any]:
    """The settings of the data check (:data:`neural_mi.defaults.CHECK_SETTINGS`) that ``preprocessing``, a
    ``Preprocessing`` or None, sets. :func:`neural_mi.defaults.setting` reads each, or its default. A call checks
    their values before any work (``validation.check_values``)."""
    given = preprocessing.settings() if preprocessing is not None else {}
    return {name: value for name, value in given.items() if name in CHECK_SETTINGS and value is not None}


def unread_checks(preprocessing, kinds, rate: bool, scaled: bool, direct: Optional[DirectReading]) -> Dict[str, str]:
    """The settings of the data check that the check of a call reads for none of its signals, each with the reason.
    ``kinds`` holds the kind of each signal: ``'continuous'``, ``'spike'`` or ``'categorical'``. ``rate`` says whether
    the call estimates a rate quantity and ``scaled`` whether its encoders scale their inputs. ``direct`` is None for a
    call that trains a network. The conditions are those under which :func:`check_streams` and
    :func:`neural_mi.analysis.report.report_checked_rows` read the settings of ``preprocessing``."""
    asked, continuous = describe(preprocessing) or {}, 'continuous' in kinds
    unread = {}
    if not (continuous and rate):
        unread['warn_predictable_fraction_above'] = "a rate quantity of a continuous signal only"
    elif 'time_transform' in asked:
        unread['warn_predictable_fraction_above'] = "a call without Preprocessing(time_transform=...) only"
    if not (continuous or 'spike' in kinds):
        unread['warn_scale_factor_above'] = "a continuous signal or a spike signal only"
    elif direct is not None:
        unread['warn_scale_factor_above'] = "a call that trains a network only"
    elif scaled:
        unread['warn_scale_factor_above'] = "the encoders scale their inputs"
    elif 'spike' not in kinds and 'channel_transform' in asked:
        unread['warn_scale_factor_above'] = "a call without Preprocessing(channel_transform=...) only"
    if not continuous:
        unread.update(dict.fromkeys(('check_rows_at_once', 'warn_scale_spread_above', 'warn_offset_above',
                                     'warn_heavy_tail_above', 'warn_constant_fraction_above'),
                                    "a continuous signal only"))
    elif direct is not None and direct.scales_columns is None:
        unread['warn_scale_spread_above'] = (f"the value of Estimator('{direct.reads_covariance}') does not depend on "
                                             f"the scale of a channel")
    elif direct is not None and direct.divides_by_deviation is None and direct.reads_covariance is None:
        unread.update(dict.fromkeys(('warn_heavy_tail_above', 'warn_constant_fraction_above'),
                                    f"Estimator('{direct.scales_columns}') reads each column through its ranks"))
    return unread


def _fmt(value: float) -> str:
    return f"{value:.3g}"


def _channel_view(chunk) -> np.ndarray:
    """A stretch of a stream with its channels as columns, without converting its type."""
    array = as_array(chunk)
    return array if array.ndim == 2 else np.moveaxis(array, 1, -1).reshape(-1, array.shape[1])


def _channel_moments(data, rows: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Whether every value of each channel is finite, and each channel's mean and standard deviation over
    every row, read in stretches of ``rows`` rows whose moments combine exactly (Chan et al.), so no more
    than one stretch is copied at a time. The smallest and the largest value of each channel follow, for the
    judgement of the constant channels (:func:`neural_mi.transforms.constant_channels`)."""
    finite, n, mean, m2, lowest, highest = None, 0, None, None, None, None
    for start in range(0, len(data), rows):
        block = _channel_view(data[start:start + rows]).astype(float)
        ok = np.isfinite(block).all(axis=0)
        finite = ok if finite is None else finite & ok
        low, high = block.min(axis=0), block.max(axis=0)
        lowest = low if lowest is None else np.minimum(lowest, low)
        highest = high if highest is None else np.maximum(highest, high)
        count, block_mean = len(block), block.mean(axis=0)
        block_m2 = ((block - block_mean) ** 2).sum(axis=0)
        if mean is None:
            n, mean, m2 = count, block_mean, block_m2
            continue
        delta, total = block_mean - mean, n + count
        mean = mean + delta * count / total
        m2 = m2 + block_m2 + delta ** 2 * n * count / total
        n = total
    return finite, mean, np.sqrt(m2 / max(n, 1)), lowest, highest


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


def _count_of_channels(n: int) -> str:
    """``n`` channels in a message, in the number that ``n`` asks for."""
    return f"{n} channel" if n == 1 else f"{n} channels"


def refuse_values_that_are_not_finite(streams) -> None:
    """Refuse, before any work, a stream of a call or of ``create_dataset`` that holds a value that is NaN or
    infinite: an array of samples or of rows, the labels of a categorical signal or the spike times of a spike
    signal. The message gives the argument, the count and the channels (:func:`neural_mi.data.arrays.not_finite`). A
    stream of values that are no real numbers is refused as well
    (:func:`neural_mi.data.arrays.refuse_values_that_are_no_numbers`). ``streams`` maps the name of each stream to its
    :class:`neural_mi.data.plan.Stream`."""
    for name, stream in streams.items():
        refuse_not_finite(signal_name(name), stream.data, spike_times=stream.processor == 'spike',
                          labels=stream.processor == 'categorical')


def _without_variation(data) -> list:
    """The channels without variation of a signal whose record builds its rows: the neurons without a spike in a list
    of spike times, and the columns of one value in an array of labels or of binned counts."""
    if isinstance(data, list):
        return [neuron for neuron, train in enumerate(data) if not len(train)]
    values = as_array(data)
    return np.flatnonzero((values == values[:1]).all(axis=0)).tolist()


def _warn_constant_channels(name: str, constant: list, more: str = '') -> None:
    """Warn about the channels ``constant`` of the stream ``name``. ``more`` adds what else such a channel lacks."""
    if constant:
        warnings.warn(f"The signal {signal_name(name)} has constant channel(s) {constant}. They carry no "
                      f"information{more}. Drop them before the call.", UserWarning, stacklevel=user_stacklevel())


def check_streams(streams: Dict[str, Any], processors: Dict[str, Optional[str]], *, quantity: str,
                  rate: bool, preprocessing=None, encoder_scales: Optional[Dict[str, bool]] = None,
                  direct: Optional[DirectReading] = None, covariance_reader: Optional[str] = None,
                  missing=None) -> None:
    """Report what the streams of a call look like before rows are built from them. The check changes no stream.

    For each regularly sampled stream or array of rows: its channels, their
    scales, whether its encoder scales it and, for a rate quantity on a series,
    how much of each channel's variance its own past predicts linearly. The
    report is logged at the info level. A signal that several streams read
    (:func:`neural_mi.messages.streams_of_each_signal`) is reported once, from
    its first stream, and the warnings below read that stream. A value that is
    NaN or infinite in any stream stops
    the call, because the signals hold none and a transform made it. The check
    warns about constant channels, also in labels and in spike times, about channels far from unit scale or zero
    when the encoder leaves them as they are, about channel scales that spread
    widely, about means so far from zero that single precision resolves the
    variation coarsely and about heavy tails. When the encoder scales the
    stream, it also warns about channels that are mostly one repeated value, as
    padded or sparse rows are. Each warning names the option that addresses it.

    ``encoder_scales`` says whether the encoders scale their own inputs
    (``Model(use_input_scaling=...)``): a stream's name to its answer. A stream
    that it leaves out is not scaled. ``direct`` is for a call whose estimators train
    no network and is None for every other call. Such a call builds no encoder, so the
    warnings about scales, spreads and tails are raised where ``direct`` says that they
    change the estimate. ``covariance_reader`` names the estimator of the call that reads the
    covariance of the rows, also in a grid beside an estimator that trains a network
    (:func:`neural_mi.analysis.report.covariance_reader`). The warning about a mean far from
    zero comes at a smaller mean for it. The check reads every row in stretches of
    ``check_rows_at_once`` rows, so it never copies a large stream, fits the own past on
    the first ``check_rows_at_once`` rows, and reads quartiles and repeated values from
    the first ``check_first_rows``. Its thresholds come from ``preprocessing``
    (:func:`data_check_settings`). ``missing`` marks the rows of a series that have
    no sample of their own, and the check reads the other rows.
    """
    asked = describe(preprocessing) or {}
    checks = data_check_settings(preprocessing)
    warn_scale_factor_above, warn_predictable_fraction_above = setting(checks, 'warn_scale_factor_above'), setting(checks, 'warn_predictable_fraction_above')
    rows, check_first_rows = setting(checks, 'check_rows_at_once'), setting(checks, 'check_first_rows')
    warn_scale_spread_above, warn_offset_above = setting(checks, 'warn_scale_spread_above'), setting(checks, 'warn_offset_above')
    warn_heavy_tail_above, warn_constant_fraction_above = setting(checks, 'warn_heavy_tail_above'), setting(checks, 'warn_constant_fraction_above')
    if warn_offset_above is None:
        warn_offset_above = OFFSET_LIMITS['other' if covariance_reader is None else 'covariance']
    parts, any_scaled = [], False
    # A signal that several streams read is described once, by its first stream. Under a lag the pairs of one
    # recording read the recording through two streams (messages.streams_of_each_signal).
    firsts = set(streams_of_each_signal([name for name, data in streams.items() if data is not None]))
    for name, data in streams.items():
        if data is None:
            continue
        processor = processors.get(name)
        if builds_its_rows(processor):
            if name in firsts:
                parts.append(f"{signal_name(name)}: the rows that nmi.{SIGNALS[processor].__name__}() builds")
                _warn_constant_channels(name, _without_variation(data))
            continue
        series = np.ndim(data) <= 2
        marks = None if missing is None else missing.get(name)
        if marks is not None:
            kept = ~np.asarray(marks, dtype=bool)
            if not kept.any():
                # No row is left to describe. The rows of the quantity give the reason (neural_mi.data.offsets).
                continue
            data = data[torch.as_tensor(kept)] if torch.is_tensor(data) else np.asarray(data)[kept]
        scaled = direct is None and bool((encoder_scales or {}).get(name, False))
        finite, mean, std, lowest, highest = _channel_moments(data, rows)
        if not finite.all():
            # The call refused such values in the signals themselves (refuse_values_that_are_not_finite),
            # so a transform of the preprocessing made these.
            count, where = not_finite(data)
            made = not_finite_text(count, where, given=False)
            raise ValueError(f"After its preprocessing, {signal_name(name)} holds {made}. "
                             f"The signal itself holds none, so a transform of Preprocessing(...) made "
                             f"{'it' if count == 1 else 'them'}. A transform must give finite values.")
        if name not in firsts:
            continue
        constant = np.flatnonzero(constant_channels(std, lowest, highest)).tolist()
        _warn_constant_channels(name, constant, " and, under Preprocessing(channel_transform='zca'), no direction to "
                                                "sphere")
        live_index = np.setdiff1d(np.arange(len(std)), constant)
        live, live_mean = std[live_index], mean[live_index]
        line = f"{signal_name(name)}: {_count_of_channels(len(std))}"
        if live.size:
            typical, typical_mean = float(np.median(live)), float(np.median(np.abs(live_mean)))
            line += f", scale {_fmt(live.min())} to {_fmt(live.max())}"
            if scaled:
                any_scaled = True
                line += ", centred and scaled channel by channel by its encoder"
            elif direct is None and 'channel_transform' not in asked:
                _warn_unit_scale(name, typical, typical_mean, warn_scale_factor_above)
            spread = float(live.max() / live.min())
            if spread > warn_scale_spread_above and (direct is None or direct.scales_columns):
                _warn_spread(name, spread, warn_scale_spread_above, scaled, direct)
            far = live_index[np.abs(live_mean) > warn_offset_above * live].tolist()
            if far:
                effect = ("Single precision resolves the variation of such a channel only coarsely, so no scaling of "
                          "the rows can recover what is lost." if covariance_reader is None else
                          f"nmi.Estimator('{covariance_reader}') reads small differences between channels and between "
                          f"the samples of a window. The rounding of such a channel adds a noise to them, so the "
                          f"estimate can come out too high when channels are combinations of each other or when a "
                          f"window contains many samples of a slow signal.")
                warnings.warn(
                    f"{_channels(far).capitalize()} of the signal {signal_name(name)} "
                    f"{'lies' if len(far) == 1 else 'lie'} more than Preprocessing(warn_offset_above="
                    f"{warn_offset_above:g}) of {'its' if len(far) == 1 else 'their'} standard deviations from zero. "
                    f"The call builds its rows in single precision. {effect} Subtract each "
                    f"channel's mean before the call, while the data are in double precision, or set "
                    f"Preprocessing(channel_transform='std'), which centres each channel before the rows are built.",
                    UserWarning, stacklevel=user_stacklevel())
            tied, ratio = _shapes(_channel_view(data[:check_first_rows]).astype(float)[:, live_index], live)
            repeated = live_index[tied > warn_constant_fraction_above].tolist()
            if repeated and scaled:
                warnings.warn(
                    f"In {_channels(repeated)} of the signal {signal_name(name)}, more than "
                    f"Preprocessing(warn_constant_fraction_above={warn_constant_fraction_above:g}) of the values are "
                    f"one repeated value, as in padded or sparse rows such as spike rows built by hand. The encoder "
                    f"scales each channel to unit scale. That moves the repeated value away from 0 and raises a "
                    f"channel that is quiet because it carries little to the level of the others. "
                    f"The rows of a record of spikes (nmi.Spikes) take one scale for the whole signal instead, so "
                    f"quiet neurons stay quiet. Rows of spike times are not centred, so their padding stays at 0. "
                    f"Model(use_input_scaling=False) leaves the rows as they are. Dividing the signal by one number "
                    f"before the call, such as its overall standard deviation, then brings it near unit scale.",
                    UserWarning, stacklevel=user_stacklevel())
            heavy = live_index[(ratio > warn_heavy_tail_above) & np.isfinite(ratio) & (tied <= warn_constant_fraction_above)].tolist()
            if heavy and (direct is None or direct.divides_by_deviation or direct.reads_covariance):
                if direct is None or direct.divides_by_deviation:
                    effect = ("Scaling divides by the standard deviation. The extreme values set it, so most values of "
                              "such a channel end up close together.")
                else:
                    effect = (f"nmi.Estimator('{direct.reads_covariance}') reads the covariance of the rows. The "
                              f"extreme values set it, so the estimate can miss the dependence of all other values.")
                warnings.warn(
                    f"{_channels(heavy).capitalize()} of the signal {signal_name(name)} "
                    f"{'has' if len(heavy) == 1 else 'have'} heavy tails. In {'it' if len(heavy) == 1 else 'each'}, "
                    f"the standard deviation exceeds Preprocessing(warn_heavy_tail_above={warn_heavy_tail_above:g}) "
                    f"interquartile ranges. {effect} Preprocessing(channel_transform='copula') "
                    f"maps each channel through its ranks to a normal distribution before the rows are built. That "
                    f"leaves every quantity unchanged.",
                    UserWarning, stacklevel=user_stacklevel())
        if rate and series and live.size and len(data) > 2:
            columns = _channel_view(data[:rows]).astype(float)
            ar = ARWhitening().fit(columns[:, [j for j in range(columns.shape[1]) if j not in constant]])
            share = max(ar.predicted_)
            line += f", own past predicts up to {share:.1%} of a channel's variance"
            if share > warn_predictable_fraction_above and 'time_transform' not in asked:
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
    remedy = ("Model(use_input_scaling=True), the default, centres and scales each channel of a continuous signal "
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


# What giving every channel the same weight does. The warning about widely spread channel scales states it for an
# encoder and for an estimator that scales each channel, and for an encoder that leaves them as they are.
_SAME_WEIGHT = ("That is right when the scales differ only by units. When a channel is quiet because it carries "
                "little, scaling lifts its noise to the level of the signal, so")
_MORE_ROWS = "the network needs more rows to learn to ignore it."


def _warn_spread(name: str, spread: float, warn_scale_spread_above: float, scaled: bool,
                 direct: Optional[DirectReading]) -> None:
    """The warning for channel scales that spread widely within a stream. Its text depends on what reads the
    channels: an encoder that scales each of them, an encoder that leaves them as they are or, in a call without a
    network, an estimator that scales each of them (:class:`DirectReading`)."""
    if direct is not None:
        body = (f"nmi.Estimator('{direct.scales_columns}') scales each channel to unit scale and so gives every "
                f"channel the same weight. {_SAME_WEIGHT} the estimate can come out lower. Leave such a channel out "
                f"of the call.")
    elif scaled:
        body = ("Its encoder scales each channel to unit scale and so gives every channel the same weight. "
                f"{_SAME_WEIGHT} {_MORE_ROWS} Model(use_input_scaling=False) keeps the channels' relative scales. "
                "Dividing the signal by one number before the call, such as its overall standard deviation, then "
                "brings it near unit scale.")
    else:
        body = ("The encoders leave the channels as they are. The loudest channels then dominate what the "
                "networks receive, so the estimate can miss information that the quiet ones carry. "
                "Model(use_input_scaling=True), the default, scales each channel to unit scale inside the network "
                f"and so gives every channel the same weight. {_SAME_WEIGHT} {_MORE_ROWS}")
    warnings.warn(
        f"The standard deviations of the channels of the signal {signal_name(name)} span a factor of {_fmt(spread)}, more than "
        f"Preprocessing(warn_scale_spread_above={warn_scale_spread_above:g}). {body}", UserWarning, stacklevel=user_stacklevel())
