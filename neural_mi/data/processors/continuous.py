# neural_mi/data/processors/continuous.py
"""The processor of a continuous stream: windows of the recorded samples of a signal on a regular clock, or of
the values that an interpolation reads between them."""
import functools
import warnings
from typing import Optional

import numpy as np
import torch

from neural_mi.data.arrays import float_type_of, not_finite, not_finite_text
from neural_mi.data.grid import (ONE_MISSING, PAUSE_TOLERANCE, nearest_samples, owned_samples, sample_clock,
                                 samples_in, stretches)
from neural_mi.data.processors.base import TemporalWindowDataset, SampledStream
from neural_mi.messages import user_stacklevel

# The sinc kernel reaches this many periods to each side of a value.
SINC_HALF_WIDTH = 16


def linear(timestamps, values, target_times):
    """The value on the line between the two samples around each target time."""
    if len(timestamps) < 2:
        return np.repeat(values[:1], len(target_times), axis=0)
    j = np.clip(np.searchsorted(timestamps, target_times, side='right') - 1, 0, len(timestamps) - 2)
    f = ((target_times - timestamps[j]) / (timestamps[j + 1] - timestamps[j]))[:, None]
    return (1.0 - f) * values[j] + f * values[j + 1]


def previous(timestamps, values, target_times):
    """The last sample at or before each target time."""
    return values[np.clip(np.searchsorted(timestamps, target_times, side='right') - 1, 0, len(timestamps) - 1)]


def sinc(timestamps, values, target_times, half_window_x: int = SINC_HALF_WIDTH, period: Optional[float] = None):
    """A weighted sum of the ``2 * half_window_x`` samples around each target time. The weights are a sinc
    function under a Lanczos window that reaches ``half_window_x`` periods to each side, on the clock of the
    period of the stream, so the stamps must lie on a regular clock. A dataset passes the period of the whole
    stream (``period``), so a part of a recording reads the clock of the whole. Without it the period is measured on
    ``timestamps`` (:func:`neural_mi.data.grid.sample_clock`)."""
    if period is None:
        period = sample_clock(len(timestamps), timestamps)[1]
    first = np.searchsorted(timestamps, target_times, side='right') - half_window_x
    if first.min() < 0 or first.max() + 2 * half_window_x > len(timestamps):
        raise ValueError(f"The sinc kernel needs {half_window_x} samples on each side of every target time.")
    total, weight_sum = 0.0, 0.0
    for step in range(2 * half_window_x):
        d = (target_times - timestamps[first + step]) / period
        w = np.where(np.abs(d) < half_window_x, np.sinc(d) * np.sinc(d / half_window_x), 0.0)[:, None]
        total, weight_sum = total + w * values[first + step], weight_sum + w
    return total / weight_sum


# The kinds of interpolation that the library offers by name, and how far each reaches beyond the slots of a
# window, in periods: the samples that it reads before the first slot and after the last one.
KINDS = {'linear': linear, 'previous': previous, 'sinc': sinc}
REACH = {'linear': 1.0, 'previous': 1.0, 'sinc': 2.0 * SINC_HALF_WIDTH}
# How many periods the samples that a kind reads for one value lie from the time of the value: before it and after it.
AROUND = {'linear': (1, 1), 'previous': (1, 0), 'sinc': (SINC_HALF_WIDTH, SINC_HALF_WIDTH)}


def interpolation_kind(method):
    """The function of ``interpolation_method``: ``None`` for the default reading, a kind of the library by
    its name, or the user's own function ``f(timestamps, values, target_times)``."""
    if method is None or callable(method):
        return method
    return KINDS[method]


def check_interpolation(method, gap_factor: float) -> None:
    """Refuse an interpolation that the windower cannot read: a name that is no kind of the library
    (:func:`interpolation_kind`), and ``'sinc'`` with a ``gap_factor`` of 2 or more, because its kernel cannot
    read around a missing sample. A call checks it where it resolves the settings of a stream."""
    interpolation_kind(method)
    if method == 'sinc' and gap_factor >= 2:
        raise ValueError(
            f"nmi.Continuous(interpolation_method='sinc') cannot read around a missing sample, because its kernel "
            f"weighs {SINC_HALF_WIDTH} samples on each side of a value as samples of a regular clock. "
            f"nmi.Continuous(gap_factor={gap_factor:g}) lets a value lie in a pause of {gap_factor:g} periods. "
            f"nmi.Continuous(interpolation_method='linear') fills missing samples. With 'sinc', keep gap_factor "
            f"below 2.")


def interpolation_reach(method, period: float) -> float:
    """How far a window of a stream read with ``method`` reaches beyond its slots, in the unit of ``period``. The
    library cannot know the reach of a function of the user's own and counts none."""
    return REACH.get(method, 0.0) * period if isinstance(method, str) else 0.0


class ContinuousWindowDataset(SampledStream, TemporalWindowDataset):
    """Windows of the recorded samples of a continuous stream.

    The period of the stream is ``1 / sample_rate``, or else the mean of the intervals of one period of its time
    stamps (:func:`neural_mi.data.grid.sample_clock`). A pause longer
    than ``gap_factor`` periods is a hole, and a stretch is a run of samples without a hole
    (:func:`neural_mi.data.grid.stretches`). A window of n values holds n samples of one stretch that follow
    each other, from the sample nearest to its start (:func:`neural_mi.data.grid.nearest_samples`). A window
    that its stretch cannot fill is invalid, and so is a window whose start lies in a hole or outside the
    recording. No value of a window is created. A plan that keeps every window of its grid, as the rows of a
    quantity over time need, keeps the invalid windows as missing. ``missing`` marks them, and their values
    are NaN.

    With ``interpolation_method`` the n values of a window are read at the times of its slots, one period
    apart from its start, between the samples of one stretch (:func:`interpolation_kind`). A window with a slot
    in a hole, before the first sample or after the last one is invalid. ``'sinc'`` also needs
    ``SINC_HALF_WIDTH`` samples of the stretch on each side of a value. ``created_values`` counts the values of
    each window that are no recorded sample, and ``filled_values`` those that lie in a pause longer than 1.5
    periods.

    ``outside`` marks the invalid windows that reach outside the recording. The other invalid windows meet a
    hole. ``common_hole`` is the most frequent length of a hole in whole periods and ``longest_pause`` the
    longest pause, both ``None`` for a stream without a hole. :meth:`remedy` gives the windows that
    ``'linear'`` keeps with a ``gap_factor`` half a period above the most frequent hole.
    """

    def __init__(self, stream):
        """
        Parameters
        ----------
        stream : Stream
            The stream with every setting of its processor (:func:`neural_mi.data.plan.resolve_stream`). Its
            data has the shape ``(n_samples, n_channels)``. Arrays with additional trailing dimensions are
            flattened to ``(n_samples, n_channels * ...)``. Its time vector holds the stamp of each sample.
            Without one, the stamps come from ``sample_rate`` or are the sample numbers. The windower reads
            ``sample_rate``, ``warn_period_deviation_above``, ``gap_factor``, ``warn_bridged_fraction_above`` and
            ``interpolation_method`` (``reference/PARAMETERS.md``).
        """
        super().__init__()
        data, settings = stream.data, stream.params
        warn_period_deviation_above = settings['warn_period_deviation_above']

        if isinstance(data, list):
            data = np.array(data)
        elif isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()

        if data.ndim == 1:
            data = np.expand_dims(data, 1)  # (n_samples, 1)
        elif data.ndim >= 3:
            n_samples = data.shape[0]
            data = data.reshape(n_samples, -1)
        self.data_orig = data  # (n_samples, n_channels)

        self.timestamps, self.period = sample_clock(self.data_orig.shape[0], stream.time, settings['sample_rate'])
        # A sample rate beside time stamps sets the period, and the stamps set where the samples lie.
        self.rate_beside_stamps = settings['sample_rate'] if stream.time is not None else None
        self.warn_period_deviation_above = warn_period_deviation_above
        self.gap_factor, self.warn_bridged_fraction_above = settings['gap_factor'], settings['warn_bridged_fraction_above']
        diffs = np.diff(self.timestamps)
        # A part of a longer stream reads the period of the longer stream, so its first interval is no edge of the
        # recording.
        if len(diffs) > 1 and stream.clock is None:
            median = float(np.median(diffs))
            first_two = float(diffs[0])
            if not np.isclose(first_two, median, rtol=warn_period_deviation_above):
                warnings.warn(
                    f"The first inter-sample interval "
                    f"({first_two:.6g}) differs from the median ({median:.6g}) by more "
                    f"than nmi.Continuous(warn_period_deviation_above={warn_period_deviation_above:g}) of the median. The windows read "
                    f"the period {self.period:.6g}, the mean of the intervals of one period. Check your time vector for "
                    f"boundary artifacts.",
                    UserWarning, stacklevel=user_stacklevel()
                )

        if len(self.timestamps) != self.data_orig.shape[0]:
            raise ValueError(
                f"The signal has {self.data_orig.shape[0]} samples and {len(self.timestamps)} timestamps. "
                f"Give one time stamp for each sample."
            )
        self.interpolation_method = settings['interpolation_method']
        check_interpolation(self.interpolation_method, self.gap_factor)
        self._kind = interpolation_kind(self.interpolation_method)
        self._set_clock(stream, self.gap_factor)
        if self.interpolation_method == 'sinc':
            # The kernel reads the clock of the whole stream, also in a part of a recording.
            self._kind = functools.partial(sinc, period=self.period)
        pauses = np.diff(self.timestamps) / self.period
        holes = pauses[pauses > self.gap_factor + PAUSE_TOLERANCE]
        self.common_hole = self.longest_pause = None
        if len(holes):
            lengths, counts = np.unique(np.round(holes), return_counts=True)
            self.common_hole, self.longest_pause = float(lengths[np.argmax(counts)]), float(pauses.max())
        if self.interpolation_method == 'sinc' and len(self.timestamps) > 1:
            off = float(np.max(np.abs(self.timestamps - self.clock))) / self.period
            if off > 0.1:
                warnings.warn(
                    f"nmi.Continuous(interpolation_method='sinc') reads a signal whose time stamps lie up to {off:.2g} "
                    f"periods off a "
                    f"regular clock. The kernel weighs the samples as samples of a regular clock. Up to a tenth of a "
                    f"period off that clock it reads as on a regular clock. With stamps 0.25 periods off, the error "
                    f"of a value is up to 1.5 times that of a recorded sample. "
                    f"nmi.Continuous(interpolation_method='linear') tolerates a clock with jitter.",
                    UserWarning, stacklevel=user_stacklevel())
        self._valid = self._first_sample = None
        self.missing = self.outside = self.slipped = self.unowned = None
        self.created_values = self.filled_values = None
        self.start_distance, self.slipped_windows = 0.0, 0


    def window_starts_end(self, window_size: float) -> float:
        """A window starts no later than half a period after the sample from which the stream still holds a full
        window of samples. On a regular clock this is one window before the end of the extent. The end is the same
        with an interpolation, so a call that asks for one builds the windows of the default reading. A window
        whose last slot then lies after the last sample reaches outside the recording."""
        n = samples_in(window_size, self.period)
        if n > len(self.timestamps):
            return -np.inf
        return float(self.timestamps[len(self.timestamps) - n]) + 0.5 * self.period

    def _float_type(self) -> type:
        """The type of the values of the windows: floats of 32 bits, or the type that keeps every value of the
        data on a plan that asks for it (``in_single_precision`` of the window manager)."""
        if getattr(self.window_manager, 'in_single_precision', True):
            return np.float32
        return float_type_of(self.data_orig)

    def move_data_to_windows(self):
        """The windows of the stream, of shape ``(n_windows, n_channels, n)``, read at the starts of the window
        manager. Requires an attached window manager.

        A plan that keeps every window of its grid (``keep_every_window`` of the window manager) keeps the
        invalid windows as missing. Each sample then starts one window at most, the window whose start is
        nearest to it (:func:`neural_mi.data.grid.owned_samples`), so the rows of a grid that is faster than
        the stream share its samples out. A window that starts with no sample of its own is missing as well.
        """
        self._require_grid()
        starts = np.asarray(self.window_manager.window_times, dtype=float)
        if self._kind is not None:
            self._move_with_kind(starts)
            return
        n, size = self.max_samples_per_window, len(self.timestamps)
        first, found = nearest_samples(self.timestamps, starts, self.period, self._stretch, self.clock)
        last = first + n - 1
        inside = found & (first >= 0) & (last < size)
        first_at = np.clip(first, 0, size - 1)
        last_at = np.clip(last, 0, size - 1)
        valid = inside & (self._stretch[last_at] == self._stretch[first_at])
        reach = (0.5 + PAUSE_TOLERANCE) * self.period
        self.outside = ~valid & ((starts < self.timestamps[0] - reach) | (last > size - 1)
                                 | (starts > self.timestamps[-1] + reach))
        self._first_sample = np.clip(first, 0, max(size - n, 0))
        rows = np.clip(self._first_sample[:, None] + np.arange(n)[None, :], 0, size - 1)
        data = np.ascontiguousarray(self.data_orig[rows].transpose(0, 2, 1)).astype(self._float_type())
        if getattr(self.window_manager, 'keep_every_window', False):
            # A window whose first sample belongs to another window lies between the samples of a stream that is
            # slower than the grid (unowned). Such a window lies in no hole.
            owned = owned_samples(self.timestamps, starts, self.period, self._stretch, first_at, found, self.clock)
            self.unowned = valid & ~owned
            valid &= owned
            data[~valid] = np.nan
            self.missing, self._valid = ~valid, np.ones(len(starts), dtype=bool)
        else:
            self.missing, self._valid, self.unowned = None, valid, None
        self.data = torch.tensor(data)
        # How far the first sample of a kept window lies from its start, and how many kept windows reach across
        # a missing sample because gap_factor lets them (their later values are one slot early).
        self.start_distance = float(np.max(np.abs(self.timestamps[first_at] - starts)[valid])) if valid.any() \
            else 0.0
        if self.gap_factor > ONE_MISSING:
            skipped = np.diff(self.timestamps) > (ONE_MISSING + PAUSE_TOLERANCE) * self.period
            count = np.concatenate([[0], np.cumsum(skipped)])
            self.slipped = valid & (count[last_at] > count[first_at])
        else:
            self.slipped = np.zeros(len(starts), dtype=bool)
        self.slipped_windows = int(self.slipped.sum())

    def stamps_held(self, window: np.ndarray, place: np.ndarray) -> Optional[np.ndarray]:
        """The time stamp of the sample that each of the windows ``window`` holds at ``place``, counted in samples
        from the first sample of the window. The plan asks for kept windows only, so every place lies inside the
        window. ``None`` for a stream that is read with an interpolation, because its windows hold values at the
        times of their slots."""
        if self._kind is not None or self._first_sample is None:
            return None
        return self.timestamps[np.clip(self._first_sample[window] + place, 0, len(self.timestamps) - 1)]

    def _slot_reading(self, starts: np.ndarray, stretch: np.ndarray, method) -> dict:
        """Where the slots of the windows at ``starts`` lie for a reading with the interpolation ``method`` over
        the stretches ``stretch``. Returns the ``valid`` windows, the invalid windows that reach ``outside`` the
        recording, the time of each slot, whether it lies ``on_sample``, the samples before (``left_at``) and
        after it (``right_at``) and the stretch of each slot of each window."""
        stamps, period, n = self.timestamps, self.period, self.max_samples_per_window
        last = len(stamps) - 1
        slots = (starts[:, None] + np.arange(n)[None, :] * period).ravel()
        tolerance = PAUSE_TOLERANCE * period
        left = np.searchsorted(stamps, slots + tolerance, side='right') - 1
        left_at, right_at = np.clip(left, 0, last), np.clip(left + 1, 0, last)
        on_sample = (left >= 0) & (np.abs(slots - stamps[left_at]) <= tolerance)
        inside = on_sample | ((left >= 0) & (left < last) & (stretch[left_at] == stretch[right_at]))
        outside = (left < 0) | ((left >= last) & ~on_sample)
        slot_stretch = stretch[left_at]
        if method == 'sinc':
            # The kernel reads SINC_HALF_WIDTH samples of the stretch on each side of a value.
            begins = np.searchsorted(stretch, np.arange(stretch[-1] + 1), side='left')
            ends = np.searchsorted(stretch, np.arange(stretch[-1] + 1), side='right') - 1
            before, after = left_at - (SINC_HALF_WIDTH - 1), left_at + SINC_HALF_WIDTH
            inside &= (before >= begins[slot_stretch]) & (after <= ends[slot_stretch])
            outside |= (before < 0) | (after > last)
        shape = (len(starts), n)
        inside, slot_stretch = inside.reshape(shape), slot_stretch.reshape(shape)
        valid = inside.all(axis=1) & (slot_stretch == slot_stretch[:, :1]).all(axis=1)
        return {'valid': valid, 'outside': ~valid & outside.reshape(shape).any(axis=1), 'slots': slots,
                'on_sample': on_sample, 'left_at': left_at, 'right_at': right_at, 'stretch': slot_stretch}

    def remedy(self):
        """The interpolation that fills the most frequent hole of the stream: ``(gap_factor, valid)``, where
        ``'linear'`` with that ``gap_factor``, half a period above the hole, keeps the windows ``valid`` at the
        current starts. ``None`` for a stream without a hole. It reads the time stamps only."""
        if self.common_hole is None or self.window_manager is None:
            return None
        gap = self.common_hole + 0.5
        starts = np.asarray(self.window_manager.window_times, dtype=float)
        return gap, self._slot_reading(starts, stretches(self.timestamps, self.period, gap), 'linear')['valid']

    def linear_reading(self):
        """The windows that ``'linear'`` keeps at the current starts, with the ``gap_factor`` of the stream: the
        reading of a call that asks for it. ``None`` for a stream whose windows each have a sample of their own.
        It reads the time stamps only. A window after the last sample of the stream has no sample after it, so
        ``'linear'`` leaves it missing, also when the default reading gives it the last sample."""
        if self.window_manager is None or self.unowned is None or not self.unowned.any():
            return None
        starts = np.asarray(self.window_manager.window_times, dtype=float)
        return self._slot_reading(starts, self._stretch, 'linear')['valid']

    def _move_with_kind(self, starts: np.ndarray):
        """The windows read with the kind of ``interpolation_method`` at the times of their slots. The kind is
        called once for each stretch, with the slots of the valid windows of that stretch. A slot that lies on a
        sample, within the tolerance of the stretches, reads at the time of that sample."""
        stamps, period, n = self.timestamps, self.period, self.max_samples_per_window
        n_windows, channels = len(starts), self.data_orig.shape[1]
        reading = self._slot_reading(starts, self._stretch, self.interpolation_method)
        valid, on_sample, stretch = reading['valid'], reading['on_sample'], reading['stretch']
        left_at, right_at = reading['left_at'], reading['right_at']
        self.outside = reading['outside']
        times = np.where(on_sample, stamps[left_at], reading['slots']).reshape(n_windows, n)
        data = np.full((n_windows, channels, n), np.nan, dtype=self._float_type())
        # The samples of each stretch are one slice, because the stretch of a sample never falls. The valid
        # windows are grouped by their stretch once, so the reading costs time in proportion to the recording.
        number = np.arange(self._stretch[-1] + 1)
        begins = np.searchsorted(self._stretch, number, side='left')
        ends = np.searchsorted(self._stretch, number, side='right')
        kept = np.flatnonzero(valid)
        kept = kept[np.argsort(stretch[kept, 0], kind='stable')]
        groups, at = np.unique(stretch[kept, 0], return_index=True)
        bounds = np.append(at, len(kept))
        for g, s in enumerate(groups):
            rows = kept[bounds[g]:bounds[g + 1]]
            members = slice(begins[s], ends[s])
            targets = times[rows].ravel()
            values = np.asarray(self._kind(stamps[members], self.data_orig[members].astype(float), targets),
                                dtype=float)
            if values.shape != (len(targets), channels):
                raise ValueError(
                    f"nmi.Continuous(interpolation_method={self.interpolation_method!r}) returned an array of shape "
                    f"{values.shape}. The call needs an array of shape {(len(targets), channels)}, with one row for "
                    f"each target time and one column for each channel.")
            count, where = not_finite(values)
            if count:
                raise ValueError(
                    f"nmi.Continuous(interpolation_method={self.interpolation_method!r}) returned "
                    f"{not_finite_text(count, where)}. The call needs a finite value for each target time and each "
                    f"channel.")
            data[rows] = values.reshape(len(rows), n, channels).transpose(0, 2, 1)
        pause = stamps[right_at] - stamps[left_at]
        self.created_values = (~on_sample).reshape(n_windows, n).sum(axis=1)
        self.filled_values = (~on_sample & (pause > (ONE_MISSING + PAUSE_TOLERANCE) * period)).reshape(
            n_windows, n).sum(axis=1)
        if getattr(self.window_manager, 'keep_every_window', False):
            self.missing, self._valid = ~valid, np.ones(n_windows, dtype=bool)
        else:
            self.missing, self._valid = None, valid
        self.unowned = np.zeros(n_windows, dtype=bool)
        self.data = torch.tensor(data)
        self.start_distance, self.slipped_windows = 0.0, 0
        self.slipped = np.zeros(n_windows, dtype=bool)

    def validate_window_coverage(self):
        """Which windows their stretch fills, from a start within half a period of a sample."""
        if self.window_manager is None:
            return None
        return self._valid
