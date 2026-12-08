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
    holds 13. A ratio within a relative 1e-9 of a whole number counts as that number, because a period is
    often measured. The median interval of a real 30 Hz time vector is 0.03333333333333144, so 1 s is
    30.000000000001705 such periods and holds 30 samples. The tolerance is relative, so that an hour of
    such a recording keeps its 108000 samples as well.
    """
    ratio = duration / period
    nearest = round(ratio)
    if nearest >= 1 and abs(ratio - nearest) <= 1e-9 * nearest:
        return int(nearest)
    return max(1, math.ceil(ratio))


def sample_clock(n_samples: int, time=None, sample_rate: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """The time stamp of each sample of a stream and the period of its clock.

    The stamps are ``time`` when the stream has a time vector, ``i / sample_rate`` when it has a sample rate,
    and the sample numbers otherwise. The period is ``1 / sample_rate`` when the rate is given. Otherwise it
    is the median interval of the stamps, or 1 for a stream of fewer than two samples.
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
    return stamps, float(np.median(intervals)) if len(intervals) > 0 else 1.0


class WindowManager:
    """Centralized manager for creating and aligning temporal windows."""

    def __init__(self, window_size, t_start=None, t_end=None, step_size=None):
        self.window_size = window_size
        self.step_size = step_size  # None = step of one whole window, so windows tile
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


def stream_period(proc_params, time_vector):
    """Seconds per sample for one stream, or ``None`` if the reslice route
    cannot serve it.

    ``sample_rate`` states the period outright. A time vector states it too,
    as long as the clock is regular: this route indexes a raw array by sample
    number and converts a window size into a sample count once, up front, so a
    clock with a gap in it has no single period that holds across the
    recording. Such a stream belongs on the eager route, where each window's
    coverage is checked against the timestamps themselves and the ones that
    straddle a gap are dropped. A stream with neither is already in raw sample
    units, period 1.
    """
    rate = (proc_params or {}).get('sample_rate')
    stamps = None if time_vector is None else np.asarray(time_vector, dtype=float).ravel()
    stamps, period = sample_clock(0 if stamps is None else len(stamps), stamps, rate)
    if rate or len(stamps) < 2:
        return period
    steps = np.diff(stamps)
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
