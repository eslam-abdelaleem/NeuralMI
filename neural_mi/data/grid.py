# neural_mi/data/grid.py
"""How a duration of a recording becomes a number of samples.

A window contains every sample whose time stamp falls inside it. A window of 0.5 s that starts on a
sample of 25 Hz data holds the samples at 0 s, 0.04 s and so on up to 0.48 s. These are 13 samples.
Every conversion of a window, a step or a span of rows into samples calls `samples_in`, so the two
routes of a row plan, the processors and the permutation test cut the same windows.
"""
import math
from typing import Dict, Optional, Tuple

import numpy as np

from neural_mi.exceptions import DataShapeError


def samples_in(duration: float, period: float) -> int:
    """The samples stamped inside a window of ``duration`` that starts on a sample, for one sample every
    ``period``. The result is at least 1.

    A duration that is not a whole number of periods rounds up, so 0.5 s at 25 Hz spans 12.5 samples and
    holds 13. A ratio within a hundredth of a sample, or within a relative 1e-9, of a whole number counts as
    that number, because a period is often measured. The period of a real 30 Hz time vector is
    0.03333333333333144, so 1 s is 30.000000000001705 such periods and holds 30 samples. The relative part
    keeps the 108000 samples of an hour of such a recording. The hundredth of a sample keeps the count of a
    clock whose stamps jitter, whose period is measured from them (:func:`sample_clock`).
    """
    ratio = duration / period
    nearest = round(ratio)
    if nearest >= 1 and abs(ratio - nearest) <= max(1e-2, 1e-9 * nearest):
        return int(nearest)
    return max(1, math.ceil(ratio))


def sample_clock(n_samples: int, time=None, sample_rate: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """The time stamp of each sample of a stream and the period of its clock.

    The stamps are ``time`` when the stream has a time vector, ``i / sample_rate`` when it has a sample rate,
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
    one = intervals[(intervals > 0.5 * median) & (intervals <= (1.5 + _PAUSE_TOLERANCE) * median)]
    return stamps, float(one.mean()) if len(one) else median


class WindowManager:
    """Centralized manager for creating and aligning temporal windows."""

    def __init__(self, window_size, t_start=None, t_end=None, step_size=None, keep_every_window=False):
        self.window_size = window_size
        self.step_size = step_size  # None = step of one whole window, so windows tile
        # A plan that keeps every window of its grid (RowPlan(keep_every_window=True)) asks its windowers to keep
        # every window. A continuous windower marks a window without a sample of its own as missing.
        self.keep_every_window = keep_every_window
        self.t_start = t_start
        self.t_end = t_end
        self.window_times = None
        self.valid_windows = None
        self.n_windows = 0
        if t_start is not None and t_end is not None:
            self.create_windows()
        
    def resolve_step(self):
        """The step between two window starts in time units: ``step_size`` as given, or one window when it
        is ``None`` (:func:`resolve_step_size`)."""
        return resolve_step_size(self.window_size, self.step_size)

    def create_windows(self):
        """Create window times for a given temporal range."""
        if self.t_start is None or self.t_end is None:
            raise RuntimeError("t_start and t_end parameters need to be set to create windows")
        step = self.resolve_step()
        self.window_times = np.arange(self.t_start, self.t_end, step)
        self.n_windows = len(self.window_times)
        # Initialize all windows as valid - will be updated by datasets
        self.valid_windows = np.full(self.window_times.size, True, dtype=bool)

    def __len__(self):
        """len() will return however many valid windows there are"""
        return self.n_windows


def _written_step(prm) -> Optional[str]:
    """The step that the settings ``prm`` of one stream write, as they write it, or ``None``."""
    for key in ('step_size', 'step_fraction'):
        if prm.get(key) is not None:
            return f"{key}={prm[key]}"
    return None


def one_grid(params):
    """``(window_size, step)`` of the one grid the streams with ``params`` share, the step as a distance in
    the unit of the window.

    The grid's window and step are those of the first stream that names a
    ``window_size``. Its step is its ``step_size``, its ``step_fraction`` of the
    window, or one window when it names neither
    (:func:`resolve_step_size`). A stream asking
    for another window, or for a step that comes to another distance on that
    window, is refused, because one grid has one window and one step. A stream
    cut otherwise would sit on rows of its own. A step written as a distance and
    a step written as a fraction that come to one distance share the grid.
    """
    named = [(name, prm or {}) for name, prm in params.items()]
    owner = next((name for name, prm in named if prm.get('window_size') is not None), None)
    if owner is None:
        return None, None
    window_size = params[owner]['window_size']
    step = resolve_step_size(window_size, params[owner].get('step_size'), params[owner].get('step_fraction'))
    for name, prm in named:
        if name == owner:
            continue
        clash = None
        if prm.get('window_size') is not None and prm['window_size'] != window_size:
            clash = (f"window_size={prm['window_size']}", f"window_size={window_size}")
        elif _written_step(prm) is not None and abs(
                resolve_step_size(window_size, prm.get('step_size'), prm.get('step_fraction')) - step
        ) > 1e-12 * max(1.0, step):
            clash = (_written_step(prm), _written_step(params[owner]) or f"a step of one window ({step:g})")
        if clash is not None:
            asked, current = clash
            raise ValueError(
                f"Stream {name!r} asks for {asked} and stream {owner!r} for "
                f"{current}. The streams of one quantity share one grid, with one "
                f"window and one step. Set them equal, or place the stream yourself with "
                f"nmi.offset_quantity, whose spec says where each group of rows sits."
            )
    return window_size, step


def resolve_step_size(window_size: float, step_size: Optional[float] = None,
                      step_fraction: Optional[float] = None) -> float:
    """The step between the starts of two windows, in the unit of ``window_size``.

    ``step_size`` is that distance, for every value above 0. ``step_fraction`` writes the step as a fraction
    of ``window_size``, so ``step_fraction=0.25`` is an overlap of 75 % at every window size. A fraction above
    1 leaves samples between two windows unread. When neither is set, the step is one window and the windows
    tile the recording. Both settings write the same step, so a call that sets both is refused.
    """
    if step_size is not None and step_fraction is not None:
        raise ValueError(f"step_size={step_size:g} and step_fraction={step_fraction:g} both write the step "
                         f"between two windows. Pass one of them.")
    if step_fraction is not None:
        if step_fraction <= 0:
            raise ValueError(f"step_fraction must be > 0, got {step_fraction}")
        return float(step_fraction) * float(window_size)
    if step_size is None:
        return float(window_size)
    if step_size <= 0:
        raise ValueError(f"step_size must be > 0, got {step_size}")
    return float(step_size)


# A pause counts as a hole only when it is longer than gap_multiple periods by more than this share of a period,
# so that the rounding of a stamp does not decide.
_PAUSE_TOLERANCE = 1e-6


def stretches(stamps: np.ndarray, period: float, gap_multiple: float) -> np.ndarray:
    """The stretch of each sample of a stream: a number that rises by one after every hole. A hole is a pause
    between two samples that follow each other longer than ``gap_multiple`` periods."""
    pauses = np.diff(np.asarray(stamps, dtype=float))
    holes = pauses > (gap_multiple + _PAUSE_TOLERANCE) * period
    return np.concatenate([[0], np.cumsum(holes)]).astype(np.int64)


def _fitted_clock(stamps: np.ndarray, stretch: np.ndarray, period: float) -> np.ndarray:
    """The time of each sample on the clock fitted to its stretch: the least-squares line of the stamps of the
    stretch against their slots. The line removes the jitter of the stamps without the drift that a clock
    extrapolated from one sample would collect. The slot of a sample counts the periods since the first sample
    of its stretch, with each pause rounded to whole periods, so a sample that is missing inside a stretch
    (``gap_multiple`` above 1.5) keeps the line on the stamps. The sums are taken about the means of the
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


def nearest_samples(stamps: np.ndarray, times: np.ndarray, period: float,
                    stretch: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The sample of a stream that each of ``times`` reads, and whether the time lies on the recording.

    A time between two samples of one stretch reads the sample whose time on the clock of the stretch is
    nearest, the earlier one within a twentieth of a period of the middle. The clock of a stretch is the
    least-squares line of its stamps against their slots (``stretch`` gives the stretch of each sample,
    :func:`stretches`, and :func:`_fitted_clock` the line). A stream half a period off the times therefore keeps
    one alignment, also when its stamps jitter, and the reading of a part of the times does not depend on where
    the part starts. The ends of a stretch follow the same rule. A time after the last sample of a stretch reads
    it up to 0.55 periods after it, and a time before the first sample reads it from 0.45 periods before it. A
    time farther away, in a hole or outside the recording, does not lie on the recording.
    """
    stamps, times = np.asarray(stamps, dtype=float), np.asarray(times, dtype=float)
    last = len(stamps) - 1
    stretch = np.zeros(len(stamps), dtype=np.int64) if stretch is None else np.asarray(stretch)
    left = np.searchsorted(stamps, times, side='right') - 1
    right = left + 1
    left_at, right_at = np.clip(left, 0, last), np.clip(right, 0, last)
    within = (left >= 0) & (right <= last) & (stretch[left_at] == stretch[right_at])
    clock = _fitted_clock(stamps, stretch, period)
    span = np.where(within, clock[right_at] - clock[left_at], 1.0)
    share = np.where(within, (times - clock[left_at]) / np.where(span > 0, span, 1.0), 0.0)
    after_left = ~within & (left >= 0) & (times - clock[left_at] <= (0.55 + _PAUSE_TOLERANCE) * period)
    before_right = ~within & (right <= last) & (clock[right_at] - times < 0.45 * period)
    on_left = np.where(within, share <= 0.55, after_left)
    return np.where(on_left, left, right), within | after_left | before_right


def owned_samples(stamps: np.ndarray, times: np.ndarray, period: float, stretch: np.ndarray,
                  first: np.ndarray, found: np.ndarray) -> np.ndarray:
    """Whether each of ``times`` owns the sample ``first`` that it reads (:func:`nearest_samples`, whose
    ``found`` says which times lie on the recording).

    A sample belongs to one time only, the time nearest to it on the clock of its stretch. A sample midway
    between two times belongs to the later one, as a time midway between two samples reads the earlier one.
    The times of a grid that is faster than a stream therefore share its samples out, and every sample is
    read once. Distances within a millionth of a period count as equal.
    """
    times = np.asarray(times, dtype=float)
    first = np.asarray(first)
    candidates = np.flatnonzero(np.asarray(found, dtype=bool))
    owned = np.zeros(len(times), dtype=bool)
    if not len(candidates):
        return owned
    clock = _fitted_clock(np.asarray(stamps, dtype=float), np.asarray(stretch), period)
    sample = first[candidates]
    distance = np.round(np.abs(times[candidates] - clock[sample]) / (1e-6 * period))
    order = np.lexsort((-candidates, distance, sample))
    ranked = sample[order]
    owners = candidates[order][np.r_[True, ranked[1:] != ranked[:-1]]]
    owned[owners] = True
    return owned


def stream_period(proc_params, time_vector):
    """Seconds per sample for one stream, or ``None`` if the reslice route
    cannot serve it.

    ``sample_rate`` states the period outright, as long as the time vector of
    the stream, when it has one, misses no sample. A time vector states it too,
    as long as the clock is regular: this route indexes a raw array by sample
    number and converts a window size into a sample count once, up front, so a
    clock with a gap in it has no single period that holds across the
    recording. Such a stream belongs on the grid route, where each window reads
    the samples of one stretch and a window that would reach across a hole is
    dropped. A stream with neither is already in raw sample units, period 1.
    """
    rate = (proc_params or {}).get('sample_rate')
    stamps = None if time_vector is None else np.asarray(time_vector, dtype=float).ravel()
    stamps, period = sample_clock(0 if stamps is None else len(stamps), stamps, rate)
    if len(stamps) < 2:
        return period
    steps = np.diff(stamps)
    if rate:
        # The stamps of a stream with a rate decide its route too. A missing sample sends it to the grid in time,
        # whatever gap_multiple allows, because only the grid counts the windows that reach across one.
        return None if np.any(steps > (1.5 + _PAUSE_TOLERANCE) * period) else period
    if period <= 0 or not np.all(np.abs(steps - period) <= 1e-6 * period):
        return None
    return period


def refuse_mixed_streams(built, windowed) -> None:
    """Refuse streams given as rows built already beside streams a processor windows, the one rule for
    every stream in run(), create_dataset and the row plan."""
    if built and windowed:
        built, windowed = sorted(built), sorted(windowed)
        raise ValueError(
            f"A stream given as rows built already (no processor) cannot share a call with a windowed one. "
            f"{built} {'is' if len(built) == 1 else 'are'} built already and {windowed} "
            f"{'is' if len(windowed) == 1 else 'are'} windowed. Rows built already have no time axis to align "
            f"windows against. Give every stream a processor, or build every stream's rows (create_dataset "
            f"builds them on one grid) and pass them all without one."
        )


def rows_line_up(counts: Dict[str, int]) -> int:
    """The one count of the rows of streams built already, or a refusal when their counts differ."""
    if len(set(counts.values())) > 1:
        raise DataShapeError(
            f"The streams' rows do not line up: {dict(counts)}. Rows built before the call must come one per row "
            f"of every other stream. Pass the streams raw, with a processor, to put them on one grid."
        )
    return next(iter(counts.values()))
