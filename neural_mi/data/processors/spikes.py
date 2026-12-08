# neural_mi/data/processors/spikes.py
"""The processor of spike times without bins: a window holds the time of each spike since its start."""
import warnings

import numpy as np
import torch

from neural_mi.data.processors.base import TemporalWindowDataset
from neural_mi.messages import logger, user_stacklevel


def max_events_in_window(event_times: np.ndarray, window_size: float) -> int:
    """
    Find the maximum number of events that can fit in a window of given size.
    
    Parameters
    ----------
    event_times : np.array
        Array of event timestamps
    window_size : float
        Length of the time window in seconds/time units
        
    Returns
    -------
    int
        Maximum number of events that fit in any window of the given size. Returns 1 if
        no spikes are found to ensure a valid tensor shape.
    """
    times = np.array(event_times)    
    max_count = 0
    left = 0
    for right in range(len(times)):
        # Slide left pointer forward until window contains times[right] - window_size
        while times[right] - times[left] > window_size:
            left += 1
        # Update max_count if current window is larger
        max_count = max(max_count, right - left + 1)
    
    return max(1, max_count)


def spikes_in_windows(spikes: np.ndarray, starts: np.ndarray, window_size: float, cap=None):
    """The spikes of one neuron in each window ``[start, start + window_size)``, as three flat arrays: the
    window of each spike, its place among the spikes of its window and its time since the start of the
    window. Windows may overlap, so a spike can fall in more than one window. With ``cap`` a window keeps
    its first ``cap`` spikes. ``spikes`` and ``starts`` are sorted."""
    none = (np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp), np.zeros(0, dtype=float))
    if len(spikes) == 0 or len(starts) == 0:
        return none
    spikes = spikes[(spikes >= starts[0]) & (spikes < starts[-1] + window_size)]
    if len(spikes) == 0:
        return none
    # A spike belongs to window w when starts[w] <= spike < starts[w] + window_size. Both bounds are sorted,
    # so two searches give the first spike and the end of the spikes of every window.
    first = np.searchsorted(spikes, starts, side='left')
    counts = np.searchsorted(spikes, starts + window_size, side='left') - first
    if cap is not None:
        counts = np.minimum(counts, cap)
    window = np.repeat(np.arange(len(starts)), counts)
    place = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    return window, place, spikes[np.repeat(first, counts) + place] - starts[window]


class SpikeWindowDataset(TemporalWindowDataset):
    """Dataset for spike train data."""
    
    def __init__(self, spike_times,
                 window_manager=None,
                 no_spike_value=0.0, device=None,
                 exclude_bursty_neurons: bool = False,
                 burst_threshold_multiplier: float = 5.0,
                 data_device='cpu',
                 max_spikes_per_window=None,
                 n_seconds=None,
                 drop_empty_windows: bool = True):
        """
        Parameters
        ----------
        spike_times : list of np.ndarray
            One array of spike timestamps per neuron/channel.
        window_manager : WindowManager, optional
            External window manager for temporal alignment.
        no_spike_value : float, optional
            Placeholder value for empty spike-time slots.  Defaults to 0.0.
        device : str, optional
            Compute device. The data is stored on it only with ``data_device='auto'``.
        exclude_bursty_neurons : bool, optional
            If True, neurons with a peak spike count exceeding
            ``burst_threshold_multiplier`` times the median are excluded.
        burst_threshold_multiplier : float, optional
            Threshold multiplier for bursty-neuron exclusion.  Defaults to 5.0.
        data_device : str, optional
            Device for storing ``self.data``.  Defaults to ``'cpu'``.
        max_spikes_per_window : int, optional
            Hard cap on the number of spike-time slots allocated per window.
            Reduces memory use when a small number of neurons burst
            occasionally.  The data tensor is always large enough to hold at
            least one spike; any spikes beyond the cap within a window are
            silently dropped.
        n_seconds : float, optional
            Explicit recording duration in seconds.  When provided, this is
            used as the temporal end-point by ``get_temporal_extent()``
            instead of the last observed spike time.  Useful when the
            recording extends beyond the final spike.
        """
        super().__init__(window_manager, device, data_device)

        self.data_orig = [np.array(st) for st in spike_times]
        for i, st in enumerate(self.data_orig):
            if len(st) > 1 and not np.all(st[:-1] <= st[1:]):
                logger.debug(
                    f"SpikeWindowDataset: neuron {i} spike times are not sorted. "
                    "Sorting automatically."
                )
                self.data_orig[i] = np.sort(st)
        self.drop_empty_windows = drop_empty_windows
        self.no_spike_value = no_spike_value
        self.exclude_bursty_neurons = exclude_bursty_neurons
        self.burst_threshold_multiplier = burst_threshold_multiplier
        self._excluded_neurons = []
        self._max_spikes_cap = max_spikes_per_window
        self._n_seconds = n_seconds

        if window_manager is not None:
            self.set_window_manager(window_manager)
            self.move_data_to_windows()
        else:
            self.window_manager = None
    
    def _compute_max_samples_per_window(self):
        per_neuron_max = np.array([
            max_events_in_window(x, self.window_manager.window_size)
            for x in self.data_orig
        ])
        median_max = np.median(per_neuron_max)

        if self.exclude_bursty_neurons and median_max > 0:
            threshold = self.burst_threshold_multiplier * median_max
            bursty = np.where(per_neuron_max > threshold)[0]
            if len(bursty) > 0:
                self._excluded_neurons = bursty.tolist()
                logger.info(
                    f"Excluding {len(bursty)} bursty neuron(s) "
                    f"(indices: {bursty.tolist()}) whose peak spike count "
                    f"exceeds {self.burst_threshold_multiplier}x the median "
                    f"({median_max:.1f}). Remaining neurons: "
                    f"{len(self.data_orig) - len(bursty)}."
                )
                # Filter data_orig in-place for this instance
                self.data_orig = [st for i, st in enumerate(self.data_orig)
                                if i not in set(bursty)]
                per_neuron_max = np.delete(per_neuron_max, bursty)

        self.max_samples_per_window = int(np.max(per_neuron_max)) if len(per_neuron_max) > 0 else 1

        # Apply user-specified cap on allocated spike slots.
        if self._max_spikes_cap is not None:
            capped = max(1, int(self._max_spikes_cap))
            if self.max_samples_per_window > capped:
                warnings.warn(
                    f"SpikeWindowDataset: max_spikes_per_window cap applied "
                    f"({self.max_samples_per_window} → {capped} slots). "
                    "Spikes beyond the cap within any window will be dropped.",
                    UserWarning, stacklevel=user_stacklevel()
                )
            self.max_samples_per_window = min(self.max_samples_per_window, capped)

        if median_max > 0 and self.max_samples_per_window > self.burst_threshold_multiplier * median_max:
            worst_neuron = int(np.argmax(per_neuron_max))
            warnings.warn(
                f"Spike tensor allocation dominated by burst: neuron {worst_neuron} "
                f"has peak {self.max_samples_per_window} spikes per window against a median of "
                f"{median_max:.1f}. Consider exclude_bursty_neurons=True.",
                UserWarning, stacklevel=user_stacklevel()
            )

    def get_temporal_extent(self):
        """Return (t_start, t_end) of the spike data.

        When ``n_seconds`` was specified at construction, it is used as
        ``t_end`` instead of the time of the last observed spike, allowing
        the window manager to cover the full recording even if the recording
        extends beyond the final spike.
        """
        valid_trains = [st for st in self.data_orig if len(st) > 0]
        if not valid_trains:
            t_start = 0.0
        else:
            t_start = min(st[0] for st in valid_trains)

        if self._n_seconds is not None:
            t_end = float(self._n_seconds)
        elif valid_trains:
            t_end = max(st[-1] for st in valid_trains)
        else:
            t_end = 0.0

        return t_start, t_end
    
    def move_data_to_windows(self):
        """
        Convert spike times into windowed format.
        Spike data of form [(n_channels, n_spikes)] is reshaped to
        (n_windows, n_channels, n_timepoints_in_window).

        Supports both non-overlapping and overlapping windows (step_size < window_size).
        Each spike is assigned to every window whose time range contains it.

        Requires an attached window manager.
        """
        if self.window_manager is None:
            raise RuntimeError("Cannot move data to windows: Window manager not initialized")

        wt = self.window_manager.window_times   # sorted window start times
        ws = self.window_manager.window_size
        n_windows = self.window_manager.n_windows

        # Preallocate
        data_shape = (n_windows, len(self.data_orig), self.max_samples_per_window)
        data = np.full(data_shape, self.no_spike_value, dtype=np.float32)
        self._cached_window_inds = []

        for i, spikes in enumerate(self.data_orig):
            window, place, since_start = spikes_in_windows(spikes, wt, ws, cap=self.max_samples_per_window)
            data[window, i, place] = since_start
            self._cached_window_inds.append(np.unique(window))

        # Convert to tensor on data_device.
        self.data = torch.tensor(data, device=self.data_device)

    def validate_window_coverage(self):
        """Which windows contain at least one spike. Assumes window manager attached.

        With ``drop_empty_windows=False`` every window is reported valid, so a
        silent window survives as data. See the parameter's documentation for
        why that changes the estimand instead of merely relaxing a filter.
        """
        if not getattr(self, 'drop_empty_windows', True):
            return np.ones(self.window_manager.window_times.shape, dtype=bool)
        windows_with_spikes = np.unique(np.concatenate(self._cached_window_inds)) \
            if any(len(w) > 0 for w in self._cached_window_inds) else np.array([], dtype=np.intp)
        valid = np.full(self.window_manager.window_times.shape, False, bool)
        valid[windows_with_spikes] = True
        return valid
    
    def __getitem__(self, idx):
        return self.data[idx]
