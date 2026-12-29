# neural_mi/training/epochs.py
"""How the library chooses the epoch at which the reported estimate is taken, and what the held-out curve
says about that choice.

The held-out curve is noisy, so its highest point is not always the right epoch. On a curve that rises and
falls, the highest point is close to it. On a plateau, the highest point falls wherever the noise happens to
be highest. That is often many epochs into a stretch where the network no longer improves on held-out data
and only fits its training rows further. Fitting them further raises the training value that the estimate
reports.

``'plateau_start'`` chooses the earliest epoch at the top instead. The noise of the curve is measured from
the raw curve near its top, up to its smoothed top and over the epochs past it that the smoothing reaches.
The smoothing settings set this span, so it needs no constant of its own. Once the network fits its training
rows, a curve keeps falling after its top and grows noisier as it falls. If the noise included that fall, the
threshold would be lower and the chosen epoch earlier, by more the longer training ran. The level of the top
is the median of the smoothed curve near its maximum. The chosen epoch is the first whose smoothed value
comes within half the noise of that level. This is the peak of a clean peak or the start of a plateau.
``'peak'`` chooses the smoothed maximum.

The diagnosis says when the curve cannot support the choice. The thresholds were
set on simulated curves of known shape: a peak, a fast or slow plateau, a
plateau that declines or drifts up, an early collapse, a curve still rising when
training ends, and one that never rises, with and without early stopping.

How precisely the held-out rows determine the estimate is measured at the top of the curve. An epoch whose
smoothed held-out value lies within ``band_within_se`` standard errors of the curve's maximum
(:func:`standard_error` of the maximum on the held-out rows) is one that those rows cannot tell apart from
the top. These epochs are the band (:func:`top_band`). The trainer evaluates the training value at the first
and the last epoch of the band, on the rows on which it evaluates the estimate. It diagnoses a flat top
('flat_top') when the two values differ by more than ``flat_top_change_fraction`` of the estimate.

Every threshold here is a setting of ``Evaluation(...)``, with its default in
:data:`neural_mi.defaults.BASE_PARAMS_SCHEMA`.
"""
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from neural_mi.data.grid import same_number
from neural_mi.defaults import default_of, setting
from neural_mi.messages import user_stacklevel
from neural_mi.places import plain
from neural_mi.training.split import too_few_held_out

EPOCH_RULES = ('plateau_start', 'peak')


def curve_noise(history) -> float:
    """Epoch-to-epoch noise of the raw held-out curve.

    Second differences cancel a smooth trend, so a steep rise or fall does not
    count as noise, and the median ignores the few epochs where the curve turns
    sharply. For white noise of standard deviation sigma the second differences
    have standard deviation sqrt(6) sigma. A curve of fewer than three epochs has
    no measurable noise and returns 0.
    """
    d = np.diff(np.asarray(history, dtype=float), 2)
    d = d[np.isfinite(d)]
    return float(np.median(np.abs(d)) / (0.6745 * np.sqrt(6))) if len(d) else 0.0


def standard_error(block_values, n_rows: int) -> float:
    """Standard error of an estimate averaged over evaluation blocks: their spread over the root of their
    count, or sqrt(2 I / N) for a single block of N rows that gives I nats."""
    v = np.asarray(block_values, dtype=float)
    return float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float(np.sqrt(2 * max(v[0], 0.0) / n_rows))


def stands_above_zero(test_mi: Optional[float], n_rows: Optional[int],
                      above_zero_se: float = default_of('above_zero_se')) -> bool:
    """Whether a network's held-out value, in nats on ``n_rows`` rows, stands clearly above zero: by more than
    ``above_zero_se`` of its standard errors (:func:`standard_error`), that is above 2 above_zero_se^2 / n_rows nats. The
    held-out value of a network that learned nothing lies within that of zero. Without a row count, any value above zero counts."""
    if test_mi is None or not np.isfinite(test_mi) or test_mi <= 0:
        return False
    if not n_rows:
        return True
    return bool(test_mi > above_zero_se * standard_error([test_mi], int(n_rows)))


def choose_epoch(history, smoothed, rule: str, reach: Optional[int],
                 ran_to_limit: bool, n_rows: Optional[int] = None, *,
                 top_within_noise: float = default_of('top_within_noise'),
                 plateau_start_within_noise: float = default_of('plateau_start_within_noise'),
                 resolved_above_noise: float = default_of('resolved_above_noise'),
                 too_fast_fall_epochs: int = default_of('too_fast_fall_epochs'),
                 too_fast_fall_noise: float = default_of('too_fast_fall_noise'),
                 above_zero_se: float = default_of('above_zero_se'),
                 still_rising_epochs: int = default_of('still_rising_epochs'),
                 still_rising_noise: float = default_of('still_rising_noise')) -> Tuple[int, int, str, int]:
    """The chosen epoch, the epoch of the smoothed maximum, the diagnosis of the curve and the epoch at which its
    plateau starts.

    ``history`` is the raw held-out curve and ``smoothed`` the smoothed one, in
    nats. ``reach`` is how many epochs the smoothing looks ahead, None when
    unknown (a custom smoothing function). ``ran_to_limit`` is whether training
    used every epoch it was allowed. ``n_rows`` is the number of held-out rows
    every epoch scores, None when unknown. The diagnosis is one of:

    - ``'ok'``.
    - ``'not_resolved'``: the top does not stand clearly above the curve's noise:
      ``resolved_above_noise`` times its epoch-to-epoch noise, or zero by ``above_zero_se``
      standard errors of its held-out rows (:func:`stands_above_zero`). Every
      epoch scores the same rows, so their sampling error moves the whole curve
      together and never shows in its epoch-to-epoch noise.
    - ``'still_rising'``: training ran to its limit while the curve rose by more
      than ``still_rising_noise`` noise units over its last ``still_rising_epochs`` epochs.
    - ``'too_fast'``: the curve reached its top within the smoothing's reach of
      the start and fell by more than ``too_fast_fall_noise`` noise units within
      ``too_fast_fall_epochs`` epochs after, so the start of the curve placed it.

    The level of the top is the median of the smoothed values within
    ``top_within_noise`` noise units of the maximum, and the plateau starts at the first
    epoch within ``plateau_start_within_noise`` noise units of that level.

    The trainer adds ``'flat_top'`` when the estimate at the two ends of the
    band differs by more than ``flat_top_change_fraction`` of the estimate (see the module
    docstring).
    """
    s = np.asarray(smoothed, dtype=float)
    peak = int(np.nanargmax(s))
    noise = curve_noise(np.asarray(history, dtype=float)[:peak + (reach or 0) + 1])
    level = float(np.median(s[s >= s[peak] - top_within_noise * noise]))
    start = int(np.flatnonzero(s >= level - plateau_start_within_noise * noise)[0])
    epoch = start if rule == 'plateau_start' else peak
    diagnosis = _diagnose(s, start, level, noise, reach, ran_to_limit, n_rows, resolved_above_noise=resolved_above_noise,
                          too_fast_fall_epochs=too_fast_fall_epochs, too_fast_fall_noise=too_fast_fall_noise, above_zero_se=above_zero_se,
                          still_rising_epochs=still_rising_epochs, still_rising_noise=still_rising_noise)
    return epoch, peak, diagnosis, start


def conservative_epoch(smoothed, peak: int, best: int, peak_fraction: float) -> int:
    """The epoch at which ``Evaluation(peak_fraction=...)`` below 1 takes the estimate: the first whose smoothed
    held-out value reaches ``peak_fraction`` of the value at the epoch ``peak`` of the smoothed maximum. It is the
    chosen epoch ``best`` when that one comes earlier or when the maximum does not lie above zero."""
    s = np.asarray(smoothed, dtype=float)
    return min(best, int(np.flatnonzero(s >= peak_fraction * s[peak])[0])) if s[peak] > 0 else best


def band_floor(top: float, n_rows: Optional[int], band_within_se: float = default_of('band_within_se')) -> float:
    """The lowest smoothed held-out value, in nats, that lies within ``band_within_se`` standard errors of a top of
    ``top`` on ``n_rows`` held-out rows (:func:`standard_error`). Without a row count it is the top itself."""
    return top - band_within_se * (standard_error([top], int(n_rows)) if n_rows else 0.0)


def top_band(smoothed, n_rows: Optional[int], band_within_se: float = default_of('band_within_se')) -> Tuple[int, int]:
    """The first and the last epoch of the band: the epochs whose smoothed held-out value, in nats, lies within
    ``band_within_se`` standard errors of the curve's maximum. The standard error is that of the maximum on ``n_rows``
    held-out rows (:func:`band_floor`). Without a row count the band is the maximum alone.

    The first epoch of the band beats every epoch before it, and the last comes at or after the maximum, so
    the trainer keeps the networks at both (``Trainer.train``)."""
    s = np.asarray(smoothed, dtype=float)
    inside = np.flatnonzero(s >= band_floor(float(np.nanmax(s)), n_rows, band_within_se))
    return int(inside[0]), int(inside[-1])


def _diagnose(s, start, level, noise, reach, ran_to_limit, n_rows, *, resolved_above_noise, too_fast_fall_epochs, too_fast_fall_noise,
              above_zero_se, still_rising_epochs, still_rising_noise) -> str:
    if n_rows and not stands_above_zero(level, n_rows, above_zero_se):
        return 'not_resolved'
    if noise > 0 and level < resolved_above_noise * noise:
        return 'not_resolved'
    # The noise is 0 where the curve has too few values up to its top to measure it (curve_noise). Any rise counts then
    # for a curve that ends at its top, as a rising curve of two epochs does. A curve that ends below its top fell.
    before, last = s[max(0, len(s) - 1 - still_rising_epochs)], s[-1]
    rises = last - before > still_rising_noise * noise and not same_number(before, last)
    if ran_to_limit and rises and (noise > 0 or last == np.nanmax(s)):
        return 'still_rising'
    if not noise > 0:
        return 'ok'
    drop = np.flatnonzero(s[start:] < level - too_fast_fall_noise * noise)
    if reach is not None and start < reach and len(drop) and drop[0] <= too_fast_fall_epochs:
        return 'too_fast'
    return 'ok'


def _values_read(values: Optional[Tuple[float, float, float]], units: str) -> str:
    """The sentence that gives the estimate and the held-out value of the network at the chosen epoch, from ``values``:
    the reported estimate, the measured one and the held-out value, in ``units``."""
    if values is None:
        return ""
    reported, measured, held = values
    estimate = (f"{reported:.4f} {units}" if reported == measured
                else f"{reported:.4f} {units} (measured as {measured:.4f} {units})")
    return (f" At the chosen epoch, the estimate is {estimate} and the held-out MI of the same network is "
            f"{held:.4f} {units}. Only the held-out value is measured on rows that the network did not train on.")


def more_rows_advice(scored: int, rows: int, side: str = 'held-out', where: str = '') -> str:
    """The sentences of a message that say what gives an evaluation more rows of one side of the split, ``'held-out'``
    or ``'training'``. The ceiling of the side is the logarithm of the rows that one evaluation scores, so more of
    them raise it. ``scored`` is the number of rows that one evaluation scores and ``rows`` the number that the side
    has. A larger ``Evaluation(max_eval_rows=...)`` helps only when an evaluation leaves out some of them. ``where``
    names the network among several, such as ``' at gamma=2'``."""
    if rows > scored:
        own = 'test_eval_rows' if side == 'held-out' else 'train_eval_rows'
        return (f"Each evaluation{where} scores {scored} of the {rows} {side} rows. Raising "
                f"Evaluation(max_eval_rows=...) (and Evaluation({own}=...), if set) scores more of them.")
    return (f"Every {side} row{where} is scored already. More data or a split with more {side} rows, as with a "
            f"{'lower' if side == 'held-out' else 'larger'} Split(train_fraction=...), gives more of them.")


def _few_held_out(rows: 'EvalRows', log_n_ceiling: bool) -> str:
    """The sentence of a message about the held-out curve when the curve scores fewer held-out rows than one training
    batch (``split.too_few_held_out``), else an empty text. For an estimator with ``log_n_ceiling`` it also names the
    ceiling that so few rows give."""
    if not too_few_held_out(rows.test_eval_rows, rows.batch_size):
        return ""
    ceiling = f" and its ceiling of log({rows.test_block_size}) low" if log_n_ceiling else ""
    return (f" The curve scores only {rows.test_eval_rows} held-out rows, fewer than one training batch, so its noise "
            f"is large{ceiling}.")


def warn_about_curve(diagnosis: str, plateau_start: int, reach: Optional[int], max_epochs: int,
                     units: str = default_of('units'), note: str = '',
                     values: Optional[Tuple[float, float, float]] = None,
                     band: Optional[Tuple[int, int, float, float]] = None, *,
                     resolved_above_noise: float = default_of('resolved_above_noise'), above_zero_se: float = default_of('above_zero_se'),
                     still_rising_noise: float = default_of('still_rising_noise'), still_rising_epochs: int = default_of('still_rising_epochs'),
                     too_fast_fall_noise: float = default_of('too_fast_fall_noise'), too_fast_fall_epochs: int = default_of('too_fast_fall_epochs'),
                     band_within_se: float = default_of('band_within_se'), flat_top_change_fraction: float = default_of('flat_top_change_fraction'),
                     ran_to_limit: bool = True, moved: bool = False) -> None:
    """Warn when the diagnosis is not 'ok'. The texts differ between networks only in their numbers, so the
    library shows each kind once per call and counts the rest.
    ``plateau_start`` is the epoch at which the plateau of the curve starts
    (:func:`choose_epoch`). The 'too_fast' message states this epoch.
    ``note`` ends each message, with the sentences on a curve that scores few held-out rows
    (:func:`_few_held_out`). ``values`` are the reported
    estimate, the measured one and the held-out value of the network at the chosen epoch, in ``units``. The
    'not_resolved' message states all of them and the 'flat_top' message the measured one. ``band`` is the band's
    first and last epoch and the estimate at each, in ``units`` (:func:`top_band`). ``ran_to_limit`` is whether
    training ran to ``max_epochs``. More
    epochs are suggested only then, since a run that stopped earlier had stopped improving. Each message names
    the settings that determined its diagnosis."""
    if diagnosis == 'not_resolved':
        remedy = ("More data, more epochs or another network may resolve it." if ran_to_limit else
                  f"More data or another network may resolve it. Training stopped before max_epochs={max_epochs} "
                  f"because the curve had stopped improving, so more epochs would not change it.")
        if moved:
            remedy += (" The training rows moved by an offset at each epoch (Training(use_random_window_offset=True)). "
                       "Windows that must keep their place, such as trials without a gap between them, need "
                       "Training(use_random_window_offset=False).")
        warnings.warn(
            f"The held-out MI curve does not rise clearly above its own noise. Its top lies less than "
            f"Evaluation(resolved_above_noise={resolved_above_noise:g}) times its epoch-to-epoch noise above zero, or less than "
            f"Evaluation(above_zero_se={above_zero_se:g}) standard errors of its held-out rows, so the data determine neither "
            f"the epoch at which the estimate is taken nor the estimate. Check the curve with result.plot(). "
            f"{remedy}{_values_read(values, units)}{note}",
            UserWarning, stacklevel=user_stacklevel())
    elif diagnosis == 'still_rising':
        # A shorter training is compared with its first epoch (_diagnose).
        span = (f"over its last Evaluation(still_rising_epochs={still_rising_epochs}) epochs"
                if max_epochs > still_rising_epochs else "since its first epoch")
        rise = (f"by more than Evaluation(still_rising_noise={still_rising_noise:g}) noise units {span}"
                if max_epochs > 2 else
                "from its first epoch to its second, and two epochs do not show the noise of the curve")
        warnings.warn(
            f"The held-out MI was still rising when training reached Training(max_epochs={max_epochs}). It rose "
            f"{rise}. The estimate may then come from a network that has not finished training. Raise "
            f"Training(max_epochs=...), or Training(learning_rate=...) so that each epoch goes further.{note}",
            UserWarning, stacklevel=user_stacklevel())
    elif diagnosis == 'too_fast':
        warnings.warn(
            f"The held-out MI reached its top at epoch {plateau_start} and fell clearly soon after, by more than "
            f"Evaluation(too_fast_fall_noise={too_fast_fall_noise:g}) noise units within Evaluation(too_fast_fall_epochs={too_fast_fall_epochs}) epochs. "
            f"A top this early lies "
            f"within the {reach} epochs over which the curve is smoothed, so the start of the curve determined it. Lower "
            f"Training(learning_rate=...) to spread the rise over more epochs.{note}", UserWarning,
            stacklevel=user_stacklevel())
    elif diagnosis == 'flat_top':
        first, last, at_first, at_last = band
        warnings.warn(
            f"The held-out MI stays within Evaluation(band_within_se={band_within_se:g}) standard errors of its top from epoch "
            f"{first} to epoch {last}, so the held-out rows cannot tell these epochs apart. The estimate is "
            f"{at_first:.4f} {units} at the first of these epochs and {at_last:.4f} {units} at the last. The "
            f"difference is more than Evaluation(flat_top_change_fraction={flat_top_change_fraction:g}) of the estimate of {values[1]:.4f} "
            f"{units}. The held-out rows support every value in this range equally well. Another configuration "
            f"may determine the estimate more precisely, or the data may not allow a finer estimate. Check the "
            f"curve with result.plot().{note}", UserWarning, stacklevel=user_stacklevel())


def held_out_falls_short(trained: float, held: Optional[float], share: float) -> bool:
    """Whether the held-out value ``held`` falls short of a positive training value ``trained`` by more than
    ``share`` of it. The check of the network at the chosen epoch (:func:`falls_short`) and the check of the
    reference networks of ``dimensionality()`` both use it."""
    return held is not None and bool(np.isfinite(held)) and trained > 0 and held < (1 - share) * trained


def falls_short(estimate: float, held: Optional[float], estimate_se: float, n_rows: Optional[int],
                warn_held_out_shortfall_above: float = default_of('warn_held_out_shortfall_above'), above_zero_se: float = default_of('above_zero_se')) -> bool:
    """Whether the held-out value of the network at the chosen epoch, ``held``, falls short of its estimate, both in nats:
    by more than ``warn_held_out_shortfall_above`` of a positive estimate (:func:`held_out_falls_short`) and by more
    than ``above_zero_se`` standard errors of their difference.
    The estimate's standard error is ``estimate_se``, and the held-out value's is that of one block of
    ``n_rows`` rows (:func:`standard_error`). The ratio of the two values is free of scale, and the standard
    errors keep a small estimate on few rows from counting a gap that noise alone makes."""
    if not held_out_falls_short(estimate, held, warn_held_out_shortfall_above):
        return False
    held_se = standard_error([max(held, 0.0)], int(n_rows)) if n_rows else 0.0
    return bool(estimate - held > above_zero_se * float(np.hypot(estimate_se, held_se)))


def warn_about_gap(estimate: float, held: float, units: str = default_of('units'), warn_held_out_shortfall_above: float = default_of('warn_held_out_shortfall_above'),
                   above_zero_se: float = default_of('above_zero_se'), *, is_lower_bound: bool) -> None:
    """The warning for a held-out value that falls short of the estimate (:func:`falls_short`), both in
    ``units``. ``is_lower_bound`` says whether a held-out value is on average at most the information."""
    warnings.warn(
        f"At the chosen epoch, the held-out MI of the network ({held:.4f} {units}) falls short of the estimate "
        f"({estimate:.4f} {units}) by more than Evaluation(warn_held_out_shortfall_above={warn_held_out_shortfall_above:g}) "
        f"of it. The difference is more than "
        f"Evaluation(above_zero_se={above_zero_se:g}) of its standard errors. The estimate is measured on the rows that the "
        f"network trained on, so it exceeds the information when the network fits those rows beyond what "
        f"generalises to new rows. {'The held-out value is a lower bound in expectation. ' if is_lower_bound else ''}"
        f"The rest of the estimate may be "
        f"information that the network has not yet learned to generalise, or detail of its training rows that "
        f"it memorised. This run cannot show which. More rows narrow the difference. Check the curves with "
        f"result.plot(). Output(track_train_mi=True) adds the training curve.",
        UserWarning, stacklevel=user_stacklevel())


def warn_about_ceiling(estimate: float, held: Optional[float], train_ceiling: Optional[float],
                       test_ceiling: Optional[float], train_rows: Optional[int], test_rows: Optional[int],
                       held_out_rows: int, units: str = default_of('units'),
                       warn_ceiling_fraction_above: float = default_of('warn_ceiling_fraction_above')) -> Optional[str]:
    """Warn when a value of the network at the chosen epoch lies above ``warn_ceiling_fraction_above`` of the InfoNCE ceiling of its
    side, the log of the rows that each evaluation of that side scores (``train_rows``, ``test_rows``). The
    values and the ceilings are in ``units``, and ``held_out_rows`` counts every held-out row of the split.
    A held-out value near its ceiling means that the true MI may be higher. An estimate near its ceiling while
    the held-out value is not may lie far above the true MI, because a network can come that close to the
    ceiling on its training rows by memorising each row as well as by learning the information. Returns the side that
    warned, 'held-out' or 'training', or None."""
    if test_ceiling is not None and held is not None and held > warn_ceiling_fraction_above * test_ceiling:
        warnings.warn(
            f"The held-out MI ({held:.4f} {units}) is near its ceiling of log({test_rows}) = {test_ceiling:.4f} "
            f"{units}. InfoNCE cannot give more than this when each evaluation scores {test_rows} held-out rows. "
            f"The value is above Evaluation(warn_ceiling_fraction_above={warn_ceiling_fraction_above:g}) of the ceiling, so the true MI may "
            f"be higher. {more_rows_advice(test_rows, held_out_rows)} nmi.Estimator('smile') has no log(n) ceiling.",
            UserWarning, stacklevel=user_stacklevel())
        return 'held-out'
    if train_ceiling is not None and estimate > warn_ceiling_fraction_above * train_ceiling:
        held_text = f", while the held-out MI of the same network is {held:.4f} {units}" if held is not None else ""
        warnings.warn(
            f"The estimate ({estimate:.4f} {units}) is near its ceiling of log({train_rows}) = "
            f"{train_ceiling:.4f} {units}{held_text}. InfoNCE cannot give more than this ceiling when each "
            f"evaluation scores {train_rows} training rows. The estimate is above Evaluation(warn_ceiling_fraction_above="
            f"{warn_ceiling_fraction_above:g}) of it. A network can come this close to the ceiling on its training rows by "
            f"memorising each row as well as by learning the information, so the estimate may lie far above the "
            f"true MI. The held-out value is a lower bound in expectation. Check the curves with result.plot(). "
            f"Output(track_train_mi=True) adds the training curve.",
            UserWarning, stacklevel=user_stacklevel())
        return 'training'
    return None


@dataclass
class Reading:
    """What a training run measured for the diagnosis of its held-out curve (:func:`diagnose`), in nats.

    ``history`` is the held-out value of every epoch and ``smoothed`` the curve smoothed after training.
    ``best_epoch``, ``peak_epoch``, ``diagnosis`` and ``plateau_start`` come from :func:`choose_epoch`. ``band``
    holds the first and the last epoch of the band (:func:`top_band`), and ``band_values`` the training-side values
    of the networks at these two epochs. ``test_mi`` and ``train_mi`` are the held-out and the training-side value
    of the network at the best epoch, and ``train_se`` the standard error of the training-side value. With
    ``peak_fraction`` below 1 the run also reads a conservative epoch: ``conservative_epoch``, the training-side
    value of its network and that value's standard error, which is ``None`` when the conservative epoch is the best
    epoch.
    ``reach`` is the number of epochs that the smoothing reaches, and ``max_epochs`` the most epochs allowed.
    """
    history: List[float]
    smoothed: np.ndarray
    best_epoch: int
    peak_epoch: int
    diagnosis: str
    band: Tuple[int, int]
    band_values: Tuple[float, float]
    test_mi: float
    train_mi: float
    train_se: float
    max_epochs: int
    reach: Optional[int] = None
    conservative_epoch: Optional[int] = None
    conservative_train_mi: Optional[float] = None
    conservative_se: Optional[float] = None
    plateau_start: Optional[int] = None


@dataclass
class EvalRows:
    """The rows on which a run evaluates its networks: ``test_eval_rows`` held-out rows in ``test_blocks`` blocks of
    at most ``test_block_size`` rows, ``train_size`` training rows behind the estimate in ``train_blocks`` blocks
    of at most ``train_block_size`` rows, ``n_held_out`` held-out rows and ``n_training`` training rows in all, and the
    ``batch_size`` of training."""
    test_eval_rows: int
    test_blocks: int
    test_block_size: int
    train_size: int
    train_blocks: int
    train_block_size: int
    n_held_out: int
    n_training: int
    batch_size: int
    # Whether the training rows moved by an offset at each epoch (Training(use_random_window_offset=True)).
    moved: bool = False


# The key of the results of a run with its EvalRows. A warning about several networks reads the numbers of their rows
# there, such as the one of dimensionality() on its reference fits. No table of a result has it.
EVAL_ROWS_KEY = '_eval_rows'


def diagnose(r: Reading, rows: EvalRows, settings: Mapping[str, Any], units: str, scale: float,
             estimator: Any) -> Tuple[Dict[str, Any], int]:
    """The values that a run reports and the warnings about them, from what it measured (:class:`Reading`).

    The reported value is the training-side value at the epoch read: the conservative epoch when
    ``peak_fraction`` chose one, else the best epoch. A value below zero is reported as 0, with the measured value
    kept as ``train_mi_raw``. The ceilings are the logarithms of the rows of one evaluation block of each side.
    The thresholds of the warnings come from ``settings``. ``scale`` converts nats into ``units``, and
    ``estimator`` is the record of the estimator in ``estimators.ESTIMATORS``, or None for a function without one. It
    says whether a value cannot exceed the logarithm of the rows that it scores (``log_n_ceiling``) and whether a
    held-out value is a lower bound (``is_lower_bound``).

    Returns the entries of the result and the epoch read.
    """
    log_n_ceiling = estimator is not None and estimator.log_n_ceiling
    saturated_above_ceiling_fraction = setting(settings, 'saturated_above_ceiling_fraction')
    warn_saturated_epoch_fraction_above = setting(settings, 'warn_saturated_epoch_fraction_above')
    flat_top_change_fraction, above_zero_se = setting(settings, 'flat_top_change_fraction'), setting(settings, 'above_zero_se')
    band_within_se = setting(settings, 'band_within_se')
    resolved_above_noise, still_rising_noise = setting(settings, 'resolved_above_noise'), setting(settings, 'still_rising_noise')
    still_rising_epochs, too_fast_fall_noise = setting(settings, 'still_rising_epochs'), setting(settings, 'too_fast_fall_noise')
    too_fast_fall_epochs, warn_ceiling_fraction_above = setting(settings, 'too_fast_fall_epochs'), setting(settings, 'warn_ceiling_fraction_above')
    warn_held_out_shortfall_above = setting(settings, 'warn_held_out_shortfall_above')
    history, smoothed, best_ep, peak_ep = r.history, r.smoothed, r.best_epoch, r.peak_epoch
    # Whether training ran to max_epochs. A run that stopped earlier had stopped improving, so the messages
    # suggest more epochs only when it did not.
    ran_to_limit = len(history) == r.max_epochs

    # Ceiling diagnostics, for every estimator: even one without a hard ceiling is informative about its distance
    # from log(n_eval). `test_eval_rows` is the held-out sample count, and `train_eval_rows` the count behind the
    # reported estimate (`train_mi`). They can differ, so each has its own name and ceiling. Each side evaluates
    # every row of its subset, in blocks of at most max_eval_rows rows when the subset is larger. Each block's
    # rows are its own negatives, so the rows of one block set the ceiling.
    test_eval_rows = rows.test_eval_rows if rows.test_eval_rows > 0 else None
    train_eval_rows = rows.train_size if rows.train_size > 0 else None
    test_ceiling = (np.log(rows.test_block_size) * scale
                    if rows.test_block_size >= 2 else None)
    train_ceiling = (np.log(rows.train_block_size) * scale
                     if rows.train_block_size >= 2 else None)
    test_ceiling_fraction = (r.test_mi * scale / test_ceiling) if test_ceiling else None
    # The last sentences of the messages about the held-out curve when its rows do not fill a batch.
    few_held_out = _few_held_out(rows, log_n_ceiling)
    note = f"{few_held_out} {more_rows_advice(rows.test_eval_rows, rows.n_held_out)}" if few_held_out else ""

    # Does peak-epoch selection distinguish epochs at all? When the smoothed test trace rides near its ceiling for
    # most of training, the argmax is close to a coin flip over flat noise, and the reported best_epoch is
    # arbitrary.
    trace_saturated = None
    if test_ceiling is not None and smoothed.size > 0:
        valid = smoothed[~np.isnan(smoothed)]
        if valid.size > 0:
            trace_saturated = float(np.mean((valid * scale) > saturated_above_ceiling_fraction * test_ceiling))
            # The warning is for a bound that cannot exceed its ceiling, as the two warnings of the ceiling below.
            if log_n_ceiling and trace_saturated > warn_saturated_epoch_fraction_above:
                warnings.warn(
                    f"The chosen epoch may be unreliable. "
                    f"{trace_saturated:.0%} of the epochs of the smoothed held-out "
                    f"curve lie above Evaluation(saturated_above_ceiling_fraction={saturated_above_ceiling_fraction:g}) of its "
                    f"ceiling ({test_ceiling:.3f} {units}). That share is above "
                    f"Evaluation(warn_saturated_epoch_fraction_above={warn_saturated_epoch_fraction_above:g}). With so much of "
                    f"the curve near its ceiling, the epoch that Evaluation(epoch_selection_method=...) chooses is "
                    f"close to arbitrary. {more_rows_advice(rows.test_block_size, rows.n_held_out)} "
                    f"Evaluation(peak_fraction=...) below 1 takes the value at an earlier epoch, before the curve "
                    f"reaches its ceiling.{few_held_out}",
                    UserWarning, stacklevel=user_stacklevel()
                )

    # All-negative flag (from test MI history; the warning comes once train_mi_raw is set).
    valid_history = [v for v in history if not np.isnan(v)]
    all_negative = bool(valid_history and max(valid_history) <= 0)
    band = r.band_values

    # The value at the conservative epoch, when peak_fraction chose one, replaces the value at the best epoch.
    if r.conservative_train_mi is not None:
        final_train_mi = train_mi_raw = r.conservative_train_mi
    else:
        final_train_mi = train_mi_raw = r.train_mi

    # What the held-out curve says about the epoch read: its shape, and whether the estimate read at the band's
    # two ends differs by more than flat_top_change_fraction of the estimate. A curve that never rose above zero has its own
    # message below, and so does a reading at or below zero.
    read_ep = best_ep if r.conservative_epoch is None else r.conservative_epoch
    # The standard error of the estimate read: at the conservative epoch when peak_fraction chose one.
    read_se = r.train_se if r.conservative_se is None else r.conservative_se
    diagnosis = r.diagnosis
    if diagnosis == 'ok' and train_mi_raw > 0 and abs(band[1] - band[0]) > flat_top_change_fraction * train_mi_raw:
        diagnosis = 'flat_top'
    # The held-out value of the network read: the curve at the epoch read, on the rows every epoch scores.
    held_at_read = r.test_mi if read_ep == best_ep else history[read_ep]

    # All-negative warning and zeroing (now that train_mi_raw is set)
    if all_negative:
        overfitting = " and most likely reflects overfitting" if train_mi_raw > 0 else ""
        warnings.warn(
            f"Every held-out MI of the training history is at most 0 "
            f"(the largest is {max(valid_history) * scale:.4f} {units} at epoch {int(np.nanargmax(history))}). "
            f"The network learned no representation that generalises. This usually "
            f"means {'too few epochs, ' if ran_to_limit else ''}too high a learning rate or degenerate data. "
            f"The training MI is reported as 0 {units}. The raw training MI was "
            f"{train_mi_raw * scale:.4f} {units}{overfitting}. "
            f"{'Raise Training(max_epochs=...), lower' if ran_to_limit else 'Lower'} Training(learning_rate=...) "
            f"or inspect the data.{note}",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
        final_train_mi = 0.0
    elif final_train_mi is not None and final_train_mi < 0:
        # The training-side value at the reported epoch came out below zero. MI cannot be negative, so it is
        # reported as 0 like the case above, with the measured value kept as train_mi_raw. Whether the network
        # learned something decides what that means: a network that learned nothing gives a held-out value within
        # noise of zero, and a held-out value clearly above zero contradicts the negative training value
        # (stands_above_zero, the rule that combining terms follows too).
        if stands_above_zero(held_at_read, test_eval_rows, above_zero_se):
            warnings.warn(
                f"The training MI at the reported epoch is negative "
                f"({final_train_mi * scale:.4f} {units}) while the held-out MI "
                f"({held_at_read * scale:.4f} {units}) stands more than Evaluation(above_zero_se={above_zero_se:g}) standard "
                f"errors above zero on its {test_eval_rows} rows. The two values of the network "
                f"contradict each other, and MI cannot be negative. The training MI is reported as 0 "
                f"{units} and the measured value is kept as train_mi_raw. This usually means "
                f"{'too few epochs or ' if ran_to_limit else ''}too few samples for the network to learn the "
                f"dependence. Data far from unit scale can also cause it when the encoders do not scale "
                f"their input.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        else:
            warnings.warn(
                f"The training MI at the reported epoch is negative "
                f"({final_train_mi * scale:.4f} {units}) while the held-out MI "
                f"({held_at_read * scale:.4f} {units}) is within Evaluation(above_zero_se={above_zero_se:g}) standard errors "
                f"of zero on its {test_eval_rows} rows. The network learned nothing distinguishable "
                f"from zero. A dependence of zero gives the same result. The training MI is reported as "
                f"0 {units} and the measured value is kept as train_mi_raw. When the data should "
                f"hold a dependence, {'more epochs or samples' if ran_to_limit else 'more samples'} may "
                f"resolve it.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        final_train_mi = 0.0

    # The warnings about the value the run reports, now that it is final: the curve's (which states the values when
    # the curve did not resolve), each side's ceiling, and a held-out value far below the estimate. A curve that
    # never rose above zero has had its own message.
    if not (diagnosis == 'not_resolved' and all_negative):
        warn_about_curve(diagnosis, r.plateau_start, r.reach, r.max_epochs, units, note=note,
                         values=(final_train_mi * scale, train_mi_raw * scale, held_at_read * scale),
                         band=(r.band[0], r.band[1], band[0] * scale, band[1] * scale),
                         resolved_above_noise=resolved_above_noise, above_zero_se=above_zero_se, still_rising_noise=still_rising_noise,
                         still_rising_epochs=still_rising_epochs, too_fast_fall_noise=too_fast_fall_noise, too_fast_fall_epochs=too_fast_fall_epochs,
                         band_within_se=band_within_se, flat_top_change_fraction=flat_top_change_fraction, ran_to_limit=ran_to_limit,
                         moved=rows.moved)
    train_ceiling_fraction = (final_train_mi * scale / train_ceiling) if train_ceiling else None
    ceiling_side = None
    if log_n_ceiling and final_train_mi > 0:
        ceiling_side = warn_about_ceiling(
            final_train_mi * scale, held_at_read * scale, train_ceiling, test_ceiling,
            rows.train_block_size, rows.test_block_size, rows.n_held_out, units, warn_ceiling_fraction_above)
    if (diagnosis != 'not_resolved' and ceiling_side != 'training'
            and falls_short(final_train_mi, held_at_read, read_se, test_eval_rows, warn_held_out_shortfall_above, above_zero_se)):
        warn_about_gap(final_train_mi * scale, held_at_read * scale, units, warn_held_out_shortfall_above,
                       above_zero_se, is_lower_bound=estimator is not None and estimator.is_lower_bound)

    out = {
        'train_mi': final_train_mi,
        'train_mi_raw': train_mi_raw,
        'test_mi': r.test_mi,
        'best_epoch': best_ep,
        'peak_epoch': peak_ep,
        'curve_diagnosis': diagnosis,
        'band_first_epoch': r.band[0],
        'band_last_epoch': r.band[1],
        'band_train_mi_low': min(band),
        'band_train_mi_high': max(band),
        'test_mi_history': history,
        'is_all_negative': all_negative,
        EVAL_ROWS_KEY: rows,
    }
    if test_eval_rows is not None:
        # test_eval_rows, the held-out rows every evaluation scores. Its ceiling is log(rows per block), not
        # log(batch_size).
        out.update(test_eval_rows=test_eval_rows, n_test_eval_blocks=rows.test_blocks, test_mi_ceiling=test_ceiling,
                   test_ceiling_fraction=test_ceiling_fraction)
    if train_eval_rows is not None:
        # train_eval_rows, the sample count behind the reported estimate (train_mi). It can exceed test_eval_rows, and
        # it is the ceiling that applies to the number the caller is shown.
        out.update(train_eval_rows=train_eval_rows, n_train_eval_blocks=rows.train_blocks,
                   train_mi_ceiling=train_ceiling, train_ceiling_fraction=train_ceiling_fraction)
    if trace_saturated is not None:
        out['saturated_epoch_fraction'] = trace_saturated
    if r.conservative_epoch is not None:
        out['conservative_epoch'] = r.conservative_epoch
        out['train_mi_at_peak'] = r.train_mi
    return out, read_ep


def check_custom_smoothing(function) -> None:
    """Refuse a smoothing function of the caller (``Evaluation(custom_smoothing_fn=...)``) that is not callable or
    that does not return one finite value for each epoch, before any work. The check gives it the held-out values
    of three epochs. The trainer calls the function after every epoch and reads its last value, so the check also gives
    it the values of the first epoch and of the first two."""
    if not callable(function):
        raise TypeError(f"Evaluation(custom_smoothing_fn=...) must be a function. It is {function!r}.")
    for history, epochs in (([0.1], 'one epoch'), ([0.1, 0.3], 'two epochs'), ([0.1, 0.3, 0.2], 'three epochs')):
        try:
            returned = function(list(history))
        except Exception as exc:
            raise ValueError(f"Evaluation(custom_smoothing_fn=...) stops on the held-out values {history} of {epochs} "
                             f"with {type(exc).__name__}: {exc}. The training calls the function after every epoch, "
                             f"with the held-out values up to that epoch.") from exc
        try:
            smoothed = np.asarray(returned, dtype=float)
        except (TypeError, ValueError):
            smoothed = np.empty(0)
        if smoothed.ndim != 1 or not len(smoothed) or len(history) == 3 and not (
                len(smoothed) == 3 and np.all(np.isfinite(smoothed))):
            # The values of an array or of a Series of pandas stand in the message as a list.
            shown = smoothed.tolist() if smoothed.ndim and smoothed.size else plain(returned)
            raise ValueError(f"Evaluation(custom_smoothing_fn=...) must return one finite value for each epoch. On the "
                             f"held-out values {history} of {epochs} it returns {shown!r}.")
