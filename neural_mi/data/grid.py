# neural_mi/data/grid.py
"""How a duration of a recording becomes a number of samples.

A window contains every sample whose time stamp falls inside it. A window of 0.5 s that starts on a
sample of 25 Hz data holds the samples at 0 s, 0.04 s and so on up to 0.48 s. These are 13 samples.
Every conversion of a window, a step or a span of rows into samples calls `samples_in`, so the two
routes of a row plan, the processors and the permutation test cut the same windows.

The module also holds the two refusals of streams that cannot share a call: rows built already beside a signal
that a window cuts (`refuse_mixed_streams`), and streams of rows whose counts differ (`rows_line_up`). The
dataset of rows reads `rows_line_up`. The plan imports that dataset, so this refusal cannot sit in the plan.
"""
import math
from typing import Dict, Optional, Tuple

import numpy as np

from neural_mi.defaults import PROCESSOR_DEFAULTS
from neural_mi.exceptions import DataShapeError
from neural_mi.messages import signal_name, streams_of_each_signal
from neural_mi.places import listed_as

# A duration within this share of a period of a whole number of periods counts as that number of periods.
WHOLE_TOLERANCE = 1e-2

# Two numbers that differ by no more than this share count as one number. A product or a quotient of floats can miss
# the exact value by its rounding, as 0.07 * 100 is 7.000000000000001.
ROUNDING = 1e-9


def same_number(a: float, b: float) -> bool:
    """Whether two numbers differ by no more than the share :data:`ROUNDING` of the larger one, or of 1 when both are
    smaller, so that they count as one number."""
    return abs(a - b) <= ROUNDING * max(1.0, abs(a), abs(b))


def samples_in(duration: float, period: float) -> int:
    """The samples stamped inside a window of ``duration`` that starts on a sample, for one sample every
    ``period``. The result is at least 1.

    A duration that is not a whole number of periods rounds up, so 0.5 s at 25 Hz spans 12.5 samples and
    holds 13. A ratio within a hundredth of a sample, or within the share ``ROUNDING``, of a whole number counts as
    that number, because a period is often measured. The period of real time stamps at 30 Hz is
    0.03333333333333144, so 1 s is 30.000000000001705 such periods and holds 30 samples. The relative part
    keeps the 108000 samples of an hour of such a recording. The hundredth of a sample keeps the count of a
    clock whose stamps jitter, whose period is measured from them (:func:`sample_clock`).
    """
    ratio = duration / period
    nearest = whole_number(ratio)
    if nearest is not None and nearest >= 1:
        return nearest
    return max(1, math.ceil(ratio))


def shorter_than_a_period(window_size: float, period: float) -> bool:
    """Whether a window is shorter than one ``period`` of a stream. A window within a hundredth of a period of one
    period counts as one period, as in :func:`samples_in`."""
    return window_size < (1.0 - WHOLE_TOLERANCE) * period


def common_period(periods) -> Optional[float]:
    """The shortest time that is a whole number of every one of ``periods``, among the first thousand multiples of
    the longest period, or None. A whole number is judged as :func:`samples_in` judges it (:func:`whole_number`)."""
    longest = max(periods)
    for multiple in range(1, 1001):
        time = multiple * longest
        if all(whole_number(time / period) is not None for period in periods):
            return time
    return None


def offsets_inside(unit: float, step: float) -> list:
    """The offsets that a plan draws: the whole multiples of ``unit`` that lie inside one ``step``, from 0. Their number
    is the number of samples that a window of one ``step`` contains (:func:`samples_in`)."""
    return [k * unit for k in range(samples_in(step, unit))]


def whole_at_least(value: float) -> int:
    """The least whole number at or above ``value``: the count that honours a fraction of a count. A value within the
    share ``ROUNDING`` of a whole number counts as that number."""
    nearest = round(value)
    if abs(value - nearest) <= ROUNDING * max(1.0, abs(nearest)):
        return int(nearest)
    return int(math.ceil(value))


def whole_number(ratio: float) -> Optional[int]:
    """The whole number that ``ratio`` periods count as, or None. A ratio within a hundredth, or within the share
    ``ROUNDING``, of a whole number counts as that number (:func:`samples_in`)."""
    nearest = round(ratio)
    if abs(ratio - nearest) <= max(WHOLE_TOLERANCE, ROUNDING * abs(nearest)):
        return int(nearest)
    return None


# The tolerance of a comparison of two times, as a share of a period or of a window (time_tolerance).
PAUSE_TOLERANCE = 1e-6

# Two float numbers near a time t lie np.spacing(t) apart, 2.4e-7 s at 1.7e9 s (Unix time). A time stamp and a
# time that the library computes for the same instant, such as the start of a window, can differ by a few such
# steps. The tolerance of a comparison of two times is at least this many of them (time_tolerance).
ROUNDING_STEPS = 4


def time_tolerance(scale: float, times) -> np.ndarray:
    """How far apart two times may lie and still count as one time, for a comparison at each time of ``times``: a
    millionth of ``scale``, the period, the bin or the window of the comparison, and at least ``ROUNDING_STEPS`` steps
    between two float numbers at that time. Every comparison of two times allows this distance: whether a pause is
    longer than ``gap_factor`` periods, which of two samples lies nearer to the start of a window, which slot a label
    falls in and on which side of the edge of a bin a spike lies. The rounding of a time stamp then does not decide, so
    a recording whose signals all move by one time keeps its rows. A millionth of a period of 0.01 s is 1e-8 s. That is
    less than the rounding of a time stamp in Unix time, so the first part alone would not be enough. The tolerance
    depends on the time of the comparison, so a chunk of a plan reads each window with the tolerance of the whole
    plan."""
    return np.maximum(PAUSE_TOLERANCE * scale, ROUNDING_STEPS * np.spacing(np.abs(np.asarray(times, dtype=float))))


def time_text(time: float, step: float) -> str:
    """The text of a time of a recording in a message, with the digits that tell it from a time one hundredth of
    ``step`` later. ``step`` is the step of the windows or of the grid. The text has at least six digits. A time in Unix
    seconds needs more of them: 1700000000.25 and 1700000060.25 both read 1.7e+09 with six."""
    digits = math.ceil(math.log10(max(abs(time), 1e-300) / step)) + 2 if step > 0 and math.isfinite(time) else 0
    return f"{time:.{min(17, max(6, digits))}g}"


# One missing sample makes a pause of two periods. A pause longer than this many periods holds a missing sample.
# A window that gap_factor lets reach across such a pause takes a later sample in place of the missing one.
ONE_MISSING = 1.5


def longer_pauses(stamps: np.ndarray, periods: float, period: float) -> np.ndarray:
    """Whether each pause between two samples that follow each other is longer than ``periods`` periods. A pause that
    is longer only by the rounding of its two time stamps does not count (:func:`time_tolerance`)."""
    stamps = np.asarray(stamps, dtype=float)
    return np.diff(stamps) > periods * period + time_tolerance(period, stamps[1:])


def sample_clock(n_samples: int, time=None, sample_rate: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """The time stamp of each sample of a stream and the period of its clock.

    The stamps are ``time`` when the stream has time stamps, ``i / sample_rate`` when it has a sample rate,
    and the sample numbers otherwise. The period is ``1 / sample_rate`` when the rate is given. Otherwise the
    median interval of the stamps finds the intervals of one period, those longer than half the median and no
    longer than 1.5 medians, and the period is their mean. The median of stamps with jitter is off by up to a
    few parts in ten thousand, which turns a window of 50 periods into 51 samples. The mean of the intervals of
    one period is off by the jitter of the first and the last stamp only. A stream of fewer than two samples
    has the period 1.
    """
    if time is not None:
        stamps = np.asarray(time, dtype=float)
    elif sample_rate:
        stamps = np.arange(n_samples) / float(sample_rate)
    else:
        stamps = np.arange(n_samples, dtype=float)
    if sample_rate:
        return stamps, 1.0 / sample_rate
    intervals = np.diff(stamps)
    if not len(intervals):
        return stamps, 1.0
    median = float(np.median(intervals))
    one = intervals[(intervals > 0.5 * median) & ~longer_pauses(stamps, ONE_MISSING, median)]
    return stamps, float(one.mean()) if len(one) else median


def stretch_of_samples(stamps: np.ndarray, period: float) -> Tuple[float, float]:
    """The stretch of time that the samples of a stream cover: from the first one to the end of the period of the last
    one, where a window that starts on the last sample still has it."""
    return float(stamps[0]), float(stamps[-1]) + period


class WindowManager:
    """The windows of one stream of a plan: their size and, once the plan attaches its grid of starts
    (:func:`neural_mi.data.shifters.attach`), the start of each."""

    def __init__(self, window_size, keep_every_window=False, in_single_precision=True):
        self.window_size = window_size
        # A plan that keeps every window of its grid (RowPlan(keep_every_window=True)) asks its windowers to keep
        # every window. A continuous windower marks a window without a sample of its own as missing.
        self.keep_every_window = keep_every_window
        # The windows of a continuous stream are floats of 32 bits. The grid of a quantity over time
        # (RowPlan(in_single_precision=False)) asks its continuous windowers for the type that keeps every value of
        # the caller.
        self.in_single_precision = in_single_precision
        # The plan attaches its grid of window starts (data.shifters.attach).
        self.window_times = None
        self.valid_windows = None
        self.n_windows = 0


def one_grid(params):
    """``(window_size, step)`` of the one grid the streams with ``params`` share, the step as a distance in
    the unit of the window.

    The grid's window and step are those of the first stream that names a
    ``window_size``. Its step is its ``step_size``, its ``step_fraction`` of the
    window, or one window when it names neither
    (:func:`resolve_step_size`). The window of a call reaches every stream that
    it cuts, so every stream that names a window names this one.
    """
    owner = next((name for name, prm in params.items() if (prm or {}).get('window_size') is not None), None)
    if owner is None:
        return None, None
    window_size = params[owner]['window_size']
    step = resolve_step_size(window_size, params[owner].get('step_size'), params[owner].get('step_fraction'))
    return window_size, step


def resolve_step_size(window_size: float, step_size: Optional[float] = None,
                      step_fraction: Optional[float] = None) -> float:
    """The step between the starts of two windows, in the unit of ``window_size``.

    ``step_size`` is that distance, for every value above 0. ``step_fraction`` writes the step as a fraction
    of ``window_size``, so ``step_fraction=0.25`` is an overlap of 75% at every window size. A fraction above
    1 leaves samples between two windows unread. When neither is set, the step is one window and the windows
    tile the recording. Both settings write the same step, so a call that sets both is refused.
    """
    if step_size is not None and step_fraction is not None:
        raise ValueError(f"step_size={step_size:g} and step_fraction={step_fraction:g} both write the step "
                         f"between two windows. Pass one of them.")
    if step_fraction is not None:
        return float(step_fraction) * float(window_size)
    if step_size is None:
        return float(window_size)
    return float(step_size)


def first_sample_from(stamps: np.ndarray, time: float, period: float) -> int:
    """The first sample of a stream at or after ``time``, or its last sample when every sample lies before ``time``.
    The grid of a plan starts at such a sample. A sample whose time stamp lies before ``time`` only by its rounding
    counts (:func:`time_tolerance`)."""
    stamps = np.asarray(stamps, dtype=float)
    at = int(np.searchsorted(stamps, time - float(time_tolerance(period, time))))
    return min(at, len(stamps) - 1)


# A categorical stream has no gap_factor. A pause longer than this many periods, the default gap_factor of a
# continuous stream, ends a stretch of its labels.
LABEL_GAP = PROCESSOR_DEFAULTS['continuous']['gap_factor']


def stretches(stamps: np.ndarray, period: float, gap_factor: float) -> np.ndarray:
    """The stretch of each sample of a stream: a number that rises by one after every hole. A hole is a pause
    between two samples that follow each other longer than ``gap_factor`` periods."""
    return np.concatenate([[0], np.cumsum(longer_pauses(stamps, gap_factor, period))]).astype(np.int64)


def fitted_clock(stamps: np.ndarray, stretch: np.ndarray, period: float) -> np.ndarray:
    """The time of each sample on the clock fitted to its stretch: the least-squares line of the stamps of the
    stretch against their slots. The line removes the jitter of the stamps without the drift that a clock
    extrapolated from one sample would collect. The slot of a sample counts the periods since the first sample
    of its stretch, with each pause rounded to whole periods, so a sample that is missing inside a stretch
    (``gap_factor`` above 1.5) keeps the line on the stamps. The sums are taken about the means of the
    stretch, from the stamps less the first stamp of the stretch, so stamps far from zero, such as Unix time,
    keep their precision. A stretch of one sample keeps its stamp."""
    stamps, stretch = np.asarray(stamps, dtype=float), np.asarray(stretch)
    if not len(stamps):
        return stamps
    steps = np.maximum(np.rint(np.diff(stamps) / period), 1.0)
    slots = np.concatenate([[0.0], np.cumsum(np.where(stretch[1:] == stretch[:-1], steps, 0.0))])
    count = np.bincount(stretch).astype(float)
    first = stamps[np.searchsorted(stretch, np.arange(len(count)), side='left').clip(0, len(stamps) - 1)]
    since = stamps - first[stretch]
    mean_k = np.bincount(stretch, slots) / np.maximum(count, 1.0)
    mean_t = np.bincount(stretch, since) / np.maximum(count, 1.0)
    dk, dt = slots - mean_k[stretch], since - mean_t[stretch]
    spread = np.bincount(stretch, dk * dk)
    slope = np.where(spread > 0, np.bincount(stretch, dk * dt) / np.where(spread > 0, spread, 1.0), period)
    return first[stretch] + (mean_t[stretch] + slope[stretch] * dk)


# A time between two samples that lie one period apart reads the earlier one up to this share of the period after it
# (last_time_of).
EARLIER_UP_TO = 0.55
# The rest of that period. It is written as a number of its own, because 1 - 0.55 is 0.44999999999999996.
LATER_BELOW = 0.45
# A sample that is stamped this share of a period or more off the clock of its stretch counts at its own time stamp
# (off_the_clock).
OFF_THE_CLOCK_FROM = 0.25


def nearest_index(time: float, first: float, period: float) -> int:
    """The number of the sample that ``time`` reads on a regular clock whose sample 0 lies at ``first``, by the rule of
    :func:`nearest_samples`: the nearest sample, the earlier one within a twentieth of a period of the middle. A time
    2.5 periods after the first sample reads sample 2, and a time 2.5 periods before it reads sample -3."""
    position = (time - first) / period
    tolerance = float(time_tolerance(period, max(abs(time), abs(first)))) / period
    below = math.floor(position + tolerance)
    return int(below + (1 if position - below > EARLIER_UP_TO + tolerance else 0))


def off_the_clock(stamps: np.ndarray, clock: np.ndarray, period: float) -> np.ndarray:
    """Whether each sample is stamped a quarter of a period or more off the clock of its stretch
    (:func:`fitted_clock`). The stamps of a regular clock lie closer to it. Farther away the stamps follow no regular
    clock, as when the rate of a recording drifts, so the sample counts at its own time stamp."""
    return np.abs(stamps - clock) >= OFF_THE_CLOCK_FROM * period


def _time_of_each_sample(stamps: np.ndarray, clock: np.ndarray, period: float) -> np.ndarray:
    """The time at which each sample counts: its time on the clock of its stretch, or its time stamp where this lies
    off the clock (:func:`off_the_clock`)."""
    return np.where(off_the_clock(stamps, clock, period), stamps, clock)


def last_time_of(stamps: np.ndarray, clock: np.ndarray, stretch: np.ndarray, period: float, at) -> np.ndarray:
    """The last time that reads each of the samples ``at`` of a stream (:func:`nearest_samples`). Between two samples of
    one stretch it lies a twentieth of a period after the middle between their times on the clock of the stretch, also
    in a pause of several periods that ``gap_factor`` lets a window cross. Where one of the two samples is stamped off
    the clock (:func:`off_the_clock`), it lies at 0.55 of the pause between their two time stamps. The last sample of a
    stretch is read up to 0.55 periods after its own time."""
    at = np.asarray(at)
    after = np.minimum(at + 1, len(stamps) - 1)
    follows = (after > at) & (stretch[after] == stretch[at])
    off = off_the_clock(stamps, clock, period)
    by_stamp = off[at] | (follows & off[after])
    here, following = (np.where(by_stamp, stamps[sample], clock[sample]) for sample in (at, after))
    periods = np.where(by_stamp, 1.0, np.maximum(np.rint((following - here) / period), 1.0))
    share = 0.5 + (EARLIER_UP_TO - 0.5) / periods
    return here + np.where(follows, share * (following - here), EARLIER_UP_TO * period)


def nearest_samples(stamps: np.ndarray, times: np.ndarray, period: float, stretch: Optional[np.ndarray] = None,
                    clock: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The sample of a stream that each of ``times`` reads, and whether the time lies on the recording. A
    continuous window and a categorical window (:func:`slotted_samples`) both start with the sample that their
    start reads.

    A time between two samples of one stretch reads the sample whose time on the clock of the stretch is
    nearest, the earlier one within a twentieth of a period of the middle. The clock of a stretch is the
    least-squares line of its stamps against their slots (``stretch`` gives the stretch of each sample,
    :func:`stretches`, and :func:`fitted_clock` the line). ``clock`` gives the time of each sample on that line
    when it is known already, as for a part of a longer stream. A stream half a period off the times therefore keeps
    one alignment, also when its stamps jitter, and the reading of a part of the times does not depend on where
    the part starts. Where one of the two samples is stamped off the clock (:func:`off_the_clock`), the time stamps
    of both take the place of their times on the clock (:func:`last_time_of`). A time after the last sample of a
    stretch reads it up to 0.55 periods after it. A time before the first sample reads it when it lies less than
    0.45 periods before it. An end sample that is stamped off the clock counts at its time stamp there as well. A
    time farther away, in a hole or outside the recording, does not lie on the recording.
    """
    stamps, times = np.asarray(stamps, dtype=float), np.asarray(times, dtype=float)
    last, tolerance = len(stamps) - 1, time_tolerance(period, times)
    stretch = np.zeros(len(stamps), dtype=np.int64) if stretch is None else np.asarray(stretch)
    left = np.searchsorted(stamps, times, side='right') - 1
    right = left + 1
    left_at, right_at = np.clip(left, 0, last), np.clip(right, 0, last)
    within = (left >= 0) & (right <= last) & (stretch[left_at] == stretch[right_at])
    clock = fitted_clock(stamps, stretch, period) if clock is None else np.asarray(clock, dtype=float)
    on_left = (left >= 0) & (times <= last_time_of(stamps, clock, stretch, period, left_at) + tolerance)
    time_of_right = _time_of_each_sample(stamps, clock, period)[right_at]
    before_right = (right <= last) & (time_of_right - times < LATER_BELOW * period - tolerance)
    return np.where(on_left, left, right), within | on_left | before_right


def samples_moved(stamps: np.ndarray, clock: np.ndarray, stretch: np.ndarray, period: float, times: np.ndarray,
                  lag: float) -> Optional[int]:
    """The number of samples by which ``lag`` moves the sample that each of ``times`` reads (:func:`nearest_samples`),
    counted in periods on the clock of the stream, so that a hole changes no number. None when the number differs
    between the times, or when no time lies on the recording with and without the lag."""
    times = np.asarray(times, dtype=float)
    at, on = nearest_samples(stamps, times, period, stretch, clock)
    later, still_on = nearest_samples(stamps, times + lag, period, stretch, clock)
    both, time_of = on & still_on, _time_of_each_sample(stamps, clock, period)
    moves = np.unique(np.rint((time_of[later[both]] - time_of[at[both]]) / period))
    return int(moves[0]) if len(moves) == 1 else None


def times_that_read(stamps: np.ndarray, clock: np.ndarray, stretch: np.ndarray, period: float,
                    sample: int) -> Tuple[float, float]:
    """The earliest and the latest time that reads one of the samples of a stream up to its sample number ``sample``
    (:func:`nearest_samples`). The earliest time lies less than 0.45 periods before the first sample."""
    first = float(_time_of_each_sample(stamps, clock, period)[0]) - LATER_BELOW * period
    last = float(last_time_of(stamps, clock, stretch, period, sample))
    return first + float(time_tolerance(period, first)), last + float(time_tolerance(period, last))


def owned_samples(stamps: np.ndarray, times: np.ndarray, period: float, stretch: np.ndarray,
                  first: np.ndarray, found: np.ndarray, clock: Optional[np.ndarray] = None) -> np.ndarray:
    """Whether each of ``times`` owns the sample ``first`` that it reads (:func:`nearest_samples`, whose
    ``found`` says which times lie on the recording). ``clock`` is the clock of the stretches, as for
    :func:`nearest_samples`.

    A sample belongs to one time only, the time nearest to it on the clock of its stretch, or nearest to its time
    stamp where it is stamped off the clock (:func:`off_the_clock`). A sample midway
    between two times belongs to the later one, as a time midway between two samples reads the earlier one.
    The times of a grid that is faster than a stream therefore share its samples out, and every sample is
    read once. Two distances that differ only by the rounding of the times count as equal (:func:`time_tolerance`).
    ``times`` are in time order.
    """
    times = np.asarray(times, dtype=float)
    candidates = np.flatnonzero(np.asarray(found, dtype=bool))
    owned = np.zeros(len(times), dtype=bool)
    if not len(candidates):
        return owned
    stamps = np.asarray(stamps, dtype=float)
    clock = fitted_clock(stamps, np.asarray(stretch), period) if clock is None else np.asarray(clock, dtype=float)
    sample, asked = np.asarray(first)[candidates], times[candidates]
    # The times that read one sample follow each other. The nearest of them is the last time up to the sample or the
    # first time after it.
    begins = np.flatnonzero(np.r_[True, sample[1:] != sample[:-1]])
    ends = np.r_[begins[1:], len(sample)]
    at = _time_of_each_sample(stamps, clock, period)[sample]
    up_to = np.add.reduceat((asked <= at).astype(np.int64), begins)
    before, after = begins + np.maximum(up_to - 1, 0), np.minimum(begins + up_to, ends - 1)
    at = at[begins]
    nearer = np.abs(asked[after] - at) <= np.abs(at - asked[before]) + time_tolerance(period, at)
    owned[candidates[np.where(nearer, after, before)]] = True
    return owned


def slotted_samples(stamps: np.ndarray, starts: np.ndarray, n_slots: int, period: float,
                    stretch: Optional[np.ndarray] = None, clock: Optional[np.ndarray] = None, *,
                    window_size: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The sample in each slot of each window of a categorical stream, as three arrays ``(window, slot, sample)``,
    one entry for each slot that a sample fills.

    A window that starts at ``s`` has ``n_slots`` slots. Slot k starts at ``s + k * period``. A window holds the
    samples that a continuous window with the same start holds. Its first slot holds the sample that its start reads
    (:func:`nearest_samples`). The next slots hold the samples that follow that sample in its stretch. Where the
    stretch ends inside the window, the next slot whose start reads a later sample holds that sample. The slots after
    it hold the samples that follow it in its own stretch. A slot without a sample stays empty, so a sample after a
    hole keeps its place in time. ``stretch`` gives the stretch of each sample (:func:`stretches`). Without it a
    pause longer than 1.5 periods starts a new stretch, as at the default ``gap_factor`` of a continuous stream.
    ``clock`` is the clock of the stretches, as for :func:`nearest_samples`. ``stamps`` are in time order. The
    entries come window by window, and slot by slot within a window.

    A window of ``window_size`` that is shorter than one period has one slot. The slot holds the sample that the
    start of the window reads only when that sample lies at most 0.55 windows before the start or less than 0.45
    windows after it, on the clock of its stretch, or by its time stamp where it is stamped off the clock
    (:func:`off_the_clock`). These are the bounds of :func:`nearest_samples` with the window in the place of the
    period. A sample on a bound belongs to the later window, also when the rounding of its time stamp puts it beside
    the bound (:func:`time_tolerance`). With a step as long as the window, each sample of
    a stream on a regular clock that is slower than the window is then held by the one window whose start is nearest
    to it. Two samples can lie nearest to one window where one of them is stamped off the clock. The window then
    holds one of the two. A window within a hundredth of a period of one period counts as one period, as in
    :func:`samples_in`. A row plan sends such a stream to the grid in time (``RowPlan.route``), because the route by
    sample number reads no bound.
    """
    stamps, starts = np.asarray(stamps, dtype=float), np.asarray(starts, dtype=float)
    none = (np.zeros(0, dtype=np.int64),) * 3
    if not len(stamps) or not len(starts):
        return none
    stretch = stretches(stamps, period, LABEL_GAP) if stretch is None else np.asarray(stretch)
    clock = fitted_clock(stamps, stretch, period) if clock is None else np.asarray(clock, dtype=float)
    shorter = shorter_than_a_period(window_size, period)
    time_of = _time_of_each_sample(stamps, clock, period)

    def read(times):
        """The sample that each of ``times`` reads, and whether the slot that starts there holds it."""
        at, hit = nearest_samples(stamps, times, period, stretch, clock)
        if shorter:
            since, tolerance = time_of[np.clip(at, 0, len(stamps) - 1)] - times, time_tolerance(window_size, times)
            hit = hit & (since >= -EARLIER_UP_TO * window_size - tolerance) \
                & (since < LATER_BELOW * window_size - tolerance)
        return at, hit

    stretch_end = np.searchsorted(stretch, stretch, side='right') - 1     # the last sample of the stretch of each sample
    slots = np.arange(n_slots)
    sample = np.full((len(starts), n_slots), -1, dtype=np.int64)
    last = np.full(len(starts), -1, dtype=np.int64)                       # the last sample that a window holds so far
    free = np.zeros(len(starts), dtype=np.int64)                          # its first slot after that sample

    def fill(windows, at, head):
        """Put ``head`` into the slot ``at`` of each of ``windows`` and the samples that follow it in its stretch
        into the slots after it."""
        length = np.minimum(stretch_end[head] - head + 1, n_slots - at)
        follows = slots[None, :] - at[:, None]
        sample[windows] = np.where((follows >= 0) & (follows < length[:, None]), head[:, None] + follows,
                                   sample[windows])
        last[windows], free[windows] = head + length - 1, at + length

    head, found = read(starts)
    fill(np.flatnonzero(found), np.zeros(int(found.sum()), dtype=np.int64), head[found])
    # A window whose start reads no sample, or whose stretch ends inside it, reads the starts of its other slots.
    windows = np.flatnonzero(free < n_slots)
    if len(windows):
        times = starts[windows, None] + slots[None, :] * period
        sample_at, hit = read(times.ravel())
        sample_at, hit = sample_at.reshape(times.shape), hit.reshape(times.shape)
        open_ = np.ones(len(windows), dtype=bool)
        while open_.any():
            fresh = hit & (sample_at > last[windows, None]) & (slots[None, :] >= free[windows, None]) & open_[:, None]
            open_ &= fresh.any(axis=1)
            at = fresh.argmax(axis=1)
            fill(windows[open_], at[open_], sample_at[open_, at[open_]])
            open_ &= free[windows] < n_slots
    window, slot = np.nonzero(sample >= 0)
    return window, slot, sample[window, slot]


def stamped_samples(stamps: np.ndarray, starts: np.ndarray, n_slots: int, period: float, *,
                    window_size: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The samples of a categorical stream that is read at its time stamps, as three arrays ``(window, slot,
    sample)``, one entry for each sample that a window holds.

    A window that starts at ``s`` holds every sample stamped at or after ``s`` and before ``s + window_size``. A stamp
    that lies before an edge by no more than the tolerance of a comparison of two times lies on the edge
    (:func:`time_tolerance`). Such a sample belongs to the window that starts there. Slot k of a window starts at
    ``s + k * period``. A sample goes into the slot that its stamp falls in, with the same tolerance. A sample beyond
    the last slot goes into the last slot. Several samples can fall into one slot. No clock is fitted. ``stamps``
    are in time order. The entries come window by window, and in time order within a window.
    """
    stamps, starts = np.asarray(stamps, dtype=float), np.asarray(starts, dtype=float)
    if not len(stamps) or not len(starts):
        return (np.zeros(0, dtype=np.int64),) * 3
    ends = starts + window_size
    first = np.searchsorted(stamps, starts - time_tolerance(window_size, starts), side='left')
    counts = np.searchsorted(stamps, ends - time_tolerance(window_size, ends), side='left') - first
    window = np.repeat(np.arange(len(starts), dtype=np.int64), counts)
    sample = np.repeat(first, counts) + np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    since = stamps[sample] - starts[window]
    slot = np.floor((since + time_tolerance(period, stamps[sample])) / period)
    return window, np.clip(slot, 0, n_slots - 1).astype(np.int64), sample.astype(np.int64)


def stream_period(proc_params, timestamps):
    """Seconds per sample for one stream, or ``None`` if the route that windows by sample number (``unfold``)
    cannot serve it.

    This route converts a window into a sample count once and then finds every sample by its number. The time stamps of
    a stream that has them must therefore lie on one regular clock. Each interval is then one period
    (:func:`sample_clock`), and each stamp lies where its number puts it, within the hundredth of a period of
    :func:`samples_in`. The stamps of a stream with a hole, of a stream whose stamps jitter and of a stream that runs
    slightly faster or slower than its ``sample_rate`` lie on no such clock. Such a stream belongs on the grid route,
    where a window reads the samples at their times and a window that would reach across a hole is dropped. A stream
    without time stamps lies on the clock of its ``sample_rate``. A stream with neither is already in raw sample units,
    period 1.
    """
    stamps = None if timestamps is None else np.asarray(timestamps, dtype=float).ravel()
    stamps, period = sample_clock(0 if stamps is None else len(stamps), stamps, (proc_params or {}).get('sample_rate'))
    if len(stamps) < 2:
        return period
    tolerance = time_tolerance(period, stamps)
    if period <= 0 or np.any(np.abs(np.diff(stamps) - period) > tolerance[1:]):
        return None
    by_number = stamps[0] + np.arange(len(stamps)) * period
    return period if np.all(np.abs(stamps - by_number) <= np.maximum(WHOLE_TOLERANCE * period, tolerance)) else None


def as_rows_too(built, raw) -> str:
    """The sentences that say how the raw signals ``raw`` join the signals ``built`` of a call, whose rows are built
    already. Both are names of streams."""
    raw, built = (listed_as([signal_name(name) for name in streams_of_each_signal(names)]) for names in (raw, built))
    return (f"pass {raw} as rows as well, one for each row of {built}. nmi.data.create_dataset() builds the rows of "
            f"raw signals on one grid, as in nmi.data.create_dataset(signal, window_size=...).x_data for one signal.")


def refuse_mixed_streams(built, windowed) -> None:
    """Refuse streams given as rows built already beside streams a processor windows, the one rule for
    every stream of a call, of create_dataset and of the row plan."""
    if built and windowed:
        built, windowed = sorted(built), sorted(windowed)
        raise ValueError(
            f"A signal given as rows built already cannot share a call with a signal that a window cuts. "
            f"{_the_signals(built)} built already. {_the_signals(windowed)} cut by a window. Rows built already "
            f"have no time axis to align windows against. Pass every signal so that the window of the call cuts "
            f"it, or {as_rows_too(built, windowed)}"
        )


def _the_signals(names) -> str:
    """The start of a sentence about the signals of the streams ``names``, in the words of the call. A signal that
    several streams read (:func:`neural_mi.messages.streams_of_each_signal`) is named once."""
    signals = [signal_name(name) for name in streams_of_each_signal(names)]
    return f"The signal {listed_as(signals)} is" if len(signals) == 1 else f"The signals {listed_as(signals)} are"


def rows_line_up(counts: Dict[str, int]) -> int:
    """The one count of the rows of streams built already, or a refusal when their counts differ. The refusal gives
    the count of a signal that several streams read once (:func:`neural_mi.messages.streams_of_each_signal`)."""
    if len(set(counts.values())) > 1:
        each = listed_as([f"{signal_name(name)} has {counts[name]}" for name in streams_of_each_signal(counts)])
        raise DataShapeError(
            f"The signals given as rows built already differ in their number of rows. {each}. Rows built "
            f"before the call must come one per row of every other signal. Pass the signals raw, as records or "
            f"with a window of the call, to put them on one grid."
        )
    return next(iter(counts.values()))
