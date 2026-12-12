# neural_mi/data/processors/base.py
"""What the processors share: the base class of the datasets that cut windows, and the extent of a stream
sampled on a regular clock."""
from abc import ABC, abstractmethod

import numpy as np
from torch.utils.data import Dataset

from neural_mi.data.arrays import storage_device
from neural_mi.data.grid import _fitted_clock, stretches
from neural_mi.devices import get_device


class TemporalWindowDataset(Dataset, ABC):
    """
    Base class for all temporal window datasets.

    Keeps 2 versions of main data
    1. data_orig: A numpy master matching the original (n_timepoints, n_channels), assigned in child classes
    2. data: The data moved to windows (n_windows, n_timepoints_in_window, n_channels)
    """
    
    def __init__(self, window_manager=None, device=None, data_device='cpu'):
        """
        Parameters
        ----------
        window_manager : WindowManager, optional
            External window manager for alignment.
        device : str, optional
            Compute device used by the model. The data is stored on it only with ``data_device='auto'``.
        data_device : str, optional
            Device on which ``self.data`` tensors are stored.  Defaults to
            ``'cpu'`` so that large windowed arrays live in pageable system RAM
            and the OS can reclaim memory freely between training tasks.  Pass
            ``'auto'`` to co-locate data with the compute device.
        """
        self.window_manager = window_manager
        self.device = get_device(device)
        self.data_device = storage_device(device, data_device)
        self.data = None         # Allocated when moving to windows

    # ------ Window handling
    def set_window_manager(self, window_manager):
        """Attach window manager and compute max samples/spikes per window."""
        self.window_manager = window_manager
        self._compute_max_samples_per_window()

    def _compute_max_samples_per_window(self):
        """Compute maximum samples that fit in a window."""
        pass
    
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
        if self.window_manager is not None and self.data is not None:
            self.data = self.data[self.window_manager.valid_windows, :, :]
    
    # ------ Size and indexing
    @abstractmethod
    def __getitem__(self, idx):
        """Return data at index."""
        pass
    
    def __len__(self):
        if self.window_manager:
            return self.window_manager.n_windows
        else:
            return 0
    
    @abstractmethod
    def get_temporal_extent(self):
        """Return (t_start, t_end) of the data."""
        pass

    def window_starts_end(self, window_size: float) -> float:
        """Before what time this stream's windows start: before the end of its extent. A stream sampled
        on a regular clock narrows it so that its windows also end within its samples
        (:class:`_SampledStream`)."""
        return self.get_temporal_extent()[1]


class _SampledStream:
    """A stream sampled on a regular clock (continuous, categorical): its samples cover a stretch of
    time, one period each, and a window of it lies within that stretch. The row plan's unfold route
    (data.shifters.safe_n_windows) cuts the same windows, so every route cuts the same rows from
    the same samples. A hole inside the stretch drops a window of a continuous stream, and
    min_coverage_fraction judges it for a categorical stream."""

    def _set_clock(self, stream, gap_factor: float) -> None:
        """Set the stretch of each sample (:func:`neural_mi.data.grid.stretches`, with holes longer than
        ``gap_factor`` periods) and the time of each sample on the clock fitted to its stretch. A part of a
        longer stream (``stream.clock``, :class:`neural_mi.data.plan.Stream`) takes the period and the clock of
        the longer stream, so its windows hold the samples that the same windows of the longer stream hold."""
        if stream.clock is not None:
            self.period = float(stream.clock[0])
        self._stretch = stretches(self.time_vector, self.period, gap_factor)
        self.clock = (np.asarray(stream.clock[1], dtype=float) if stream.clock is not None
                      else _fitted_clock(self.time_vector, self._stretch, self.period))

    def get_temporal_extent(self):
        """From the first sample to the end of the last one's period, where a window that starts on the
        last sample still has it."""
        return self.time_vector[0], self.time_vector[-1] + self.period

    def window_starts_end(self, window_size: float) -> float:
        """A window starts no later than one window before the end of the extent. Half a period of slack
        keeps that last start when the times carry rounding."""
        return self.get_temporal_extent()[1] - window_size + 0.5 * self.period
