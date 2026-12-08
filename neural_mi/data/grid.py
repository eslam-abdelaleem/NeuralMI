# neural_mi/data/grid.py
"""How a duration of a recording becomes a number of samples.

A window contains every sample whose time stamp falls inside it. A window of 0.5 s that starts on a
sample of 25 Hz data holds the samples at 0 s, 0.04 s and so on up to 0.48 s. These are 13 samples.
Every conversion of a window, a step or a span of rows into samples calls `samples_in`, so the two
routes of a row plan, the processors and the permutation test cut the same windows.
"""
import math
from typing import Optional, Tuple

import numpy as np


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
