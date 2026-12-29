# neural_mi/data/processors/base.py
"""What the processors share: the base class of the datasets that cut windows, and the extent of a stream
sampled on a regular clock."""
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np

from neural_mi.data.grid import (fitted_clock, samples_in, samples_moved, stretch_of_samples, stretches,
                                 time_tolerance, times_that_read)


class TemporalWindowDataset(ABC):
    """
    Base class for all temporal window datasets.

    Keeps 2 versions of main data
    1. data_orig: The data before the windows, assigned in child classes: a numpy array (n_samples, n_channels), or a
       list with the spike times of each neuron
    2. data: The data moved to windows (n_windows, n_channels, n_values_in_window)
    """
    
    def __init__(self):
        """The windows are cut once a plan attaches its grid (:meth:`set_window_manager`). They are stored on the
        CPU, so that large windowed arrays live in pageable system RAM and the OS can reclaim memory freely
        between training tasks."""
        self.window_manager = None
        self.data = None         # Allocated when moving to windows

    # ------ Window handling
    def set_window_manager(self, window_manager):
        """Attach window manager and compute max samples/spikes per window."""
        self.window_manager = window_manager
        self._compute_max_samples_per_window()

    def _compute_max_samples_per_window(self):
        """Compute maximum samples that fit in a window."""
        pass
    
    def _require_grid(self) -> None:
        """Refuse to cut windows before a plan attaches its grid (:meth:`set_window_manager`)."""
        if self.window_manager is None:
            raise RuntimeError("The windows of a signal are cut once a plan attaches its grid. This signal has no "
                               "grid yet.")

    @abstractmethod
    def move_data_to_windows(self):
        """Process raw data into windowed format."""
        pass

    @abstractmethod
    def validate_window_coverage(self):
        """Check which windows have sufficient data coverage."""
        pass

    def remove_invalid_windows(self):
        """Trim data to only valid windows."""
        self.data = self.data[self.window_manager.valid_windows, :, :]

    @abstractmethod
    def get_temporal_extent(self):
        """Return (t_start, t_end) of the data."""
        pass

    def window_starts(self, window_size: float, extent: Tuple[float, float]) -> Tuple[float, float]:
        """The earliest and the latest start of a window of this stream. The recording of the stream covers
        ``extent``, and a window lies inside it. The tolerance of a comparison of two times
        (:func:`neural_mi.data.grid.time_tolerance`) keeps the first and the last start when the times carry
        rounding."""
        begin, end = extent
        return (begin - float(time_tolerance(window_size, begin)),
                end - window_size + float(time_tolerance(window_size, end)))


class SampledStream:
    """A stream sampled on a regular clock (continuous, categorical): its samples cover a stretch of time, one period
    each. A window starts with the sample that its start reads (:func:`neural_mi.data.grid.nearest_samples`) and ends
    inside the stretch (``window_starts`` of each dataset). The row plan's unfold route
    (data.shifters.safe_n_windows) cuts the same windows, so every route cuts the same rows from the same samples. A
    plan whose rows move can have one more row there, because that route leaves one step less one sample at the end of
    each stream and the grid in time leaves one step. A hole inside the stretch drops a window of a continuous stream,
    and min_coverage_fraction judges it for a categorical stream."""

    def _set_clock(self, stream, gap_factor: float) -> None:
        """Set the stretch of each sample (:func:`neural_mi.data.grid.stretches`, with holes longer than
        ``gap_factor`` periods) and the time of each sample on the clock fitted to its stretch. A part of a
        longer stream (``stream.clock``, :class:`neural_mi.data.plan.Stream`) takes the period and the clock of
        the longer stream, so its windows hold the samples that the same windows of the longer stream hold."""
        if stream.clock is not None:
            self.period = float(stream.clock[0])
        self._stretch = stretches(self.timestamps, self.period, gap_factor)
        self.clock = (np.asarray(stream.clock[1], dtype=float) if stream.clock is not None
                      else fitted_clock(self.timestamps, self._stretch, self.period))

    def _compute_max_samples_per_window(self):
        """How many samples a window of ``window_size`` holds: every sample stamped inside it
        (:func:`neural_mi.data.grid.samples_in`)."""
        self.max_samples_per_window = samples_in(self.window_manager.window_size, self.period)

    def get_temporal_extent(self):
        """The stretch of time that the samples cover (:func:`neural_mi.data.grid.stretch_of_samples`)."""
        return stretch_of_samples(self.timestamps, self.period)

    def samples_moved(self, starts, lag: float) -> Optional[int]:
        """The number of samples by which ``lag`` moves each window that starts at one of ``starts``
        (:func:`neural_mi.data.grid.samples_moved`), or None when the windows move by different numbers."""
        return samples_moved(self.timestamps, self.clock, self._stretch, self.period, starts, lag)

    def _starts_up_to(self, sample: int) -> Tuple[float, float]:
        """The earliest and the latest start of a window whose first sample is one of the samples of the stream up to
        the number ``sample`` (:func:`neural_mi.data.grid.times_that_read`)."""
        return times_that_read(self.timestamps, self.clock, self._stretch, self.period, sample)
