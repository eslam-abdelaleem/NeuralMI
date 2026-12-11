# neural_mi/data/processors/spikes.py
"""The processor of spike times without bins: a window holds the time of each spike since its start."""
import warnings

import numpy as np
import torch

from neural_mi.data.grid import _PAUSE_TOLERANCE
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


def spikes_in_windows(spikes: np.ndarray, starts: np.ndarray, window_size: float, cap=None,
                      tolerance: float = 0.0):
    """The spikes of one neuron in each window ``[start, start + window_size)``, as three flat arrays: the
    window of each spike, its place among the spikes of its window and its time since the start of the
    window. Windows may overlap, so a spike can fall in more than one window. With ``cap`` a window keeps
    its first ``cap`` spikes. ``spikes`` and ``starts`` are sorted. A spike less than ``tolerance`` seconds
    before an edge of a window lies on the edge, so that the rounding of a time does not decide. It belongs
    to the window that starts there, and its time since the start is 0."""
    none = (np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp), np.zeros(0, dtype=float))
    if len(spikes) == 0 or len(starts) == 0:
        return none
    spikes = spikes[(spikes >= starts[0] - tolerance) & (spikes < starts[-1] + window_size - tolerance)]
    if len(spikes) == 0:
        return none
    # A spike belongs to window w when starts[w] - tolerance <= spike < starts[w] + window_size - tolerance. Both
    # bounds are sorted, so two searches give the first spike and the end of the spikes of every window.
    first = np.searchsorted(spikes, starts - tolerance, side='left')
    counts = np.searchsorted(spikes, starts + window_size - tolerance, side='left') - first
    if cap is not None:
        counts = np.minimum(counts, cap)
    window = np.repeat(np.arange(len(starts)), counts)
    place = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    since_start = spikes[np.repeat(first, counts) + place] - starts[window]
    return window, place, np.maximum(since_start, 0.0)


class SpikeWindowDataset(TemporalWindowDataset):
    """Dataset for spike train data."""
    
    def __init__(self, stream, window_manager=None, device=None, data_device='cpu'):
        """
        Parameters
        ----------
        stream : Stream
            The stream with every setting of its processor (:func:`neural_mi.data.plan.resolve_stream`). Its
            data holds one array of spike times for each neuron. The windower reads ``padding_value``,
            ``drop_bursty_neurons``, ``burst_factor``, ``max_spikes_per_window``,
            ``duration``, ``drop_empty_windows`` and ``start_pad_fraction`` (``reference/PARAMETERS.md``).
            A slot holds the time of its spike since the start of the window plus ``start_pad_fraction``
            of the window. A slot without a spike holds ``padding_value``.
        window_manager : WindowManager, optional
            External window manager for temporal alignment.
        device : str, optional
            Compute device. The data is stored on it only with ``data_device='auto'``.
        data_device : str, optional
            Device for storing ``self.data``.  Defaults to ``'cpu'``.
        """
        super().__init__(window_manager, device, data_device)
        spike_times, settings = stream.data, stream.params
        self.data_orig = [np.array(st) for st in spike_times]
        for i, st in enumerate(self.data_orig):
            if len(st) > 1 and not np.all(st[:-1] <= st[1:]):
                logger.debug(
                    f"SpikeWindowDataset: neuron {i} spike times are not sorted. "
                    "Sorting automatically."
                )
                self.data_orig[i] = np.sort(st)
        self.drop_empty_windows = settings['drop_empty_windows']
        self.padding_value = settings['padding_value']
        self.drop_bursty_neurons = settings['drop_bursty_neurons']
        self.burst_factor = settings['burst_factor']
        self._excluded_neurons = []
        self._max_spikes_cap = settings['max_spikes_per_window']
        self._n_seconds = settings['duration']
        self.start_pad_fraction = settings['start_pad_fraction']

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

        if self.drop_bursty_neurons and median_max > 0:
            threshold = self.burst_factor * median_max
            bursty = np.where(per_neuron_max > threshold)[0]
            if len(bursty) > 0:
                self._excluded_neurons = bursty.tolist()
                logger.info(
                    f"Excluding {len(bursty)} bursty neuron(s) "
                    f"(indices: {bursty.tolist()}) whose peak spike count "
                    f"exceeds {self.burst_factor}x the median "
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

        if median_max > 0 and self.max_samples_per_window > self.burst_factor * median_max:
            worst_neuron = int(np.argmax(per_neuron_max))
            warnings.warn(
                f"Spike tensor allocation dominated by burst: neuron {worst_neuron} "
                f"has peak {self.max_samples_per_window} spikes per window against a median of "
                f"{median_max:.1f}. Consider drop_bursty_neurons=True.",
                UserWarning, stacklevel=user_stacklevel()
            )

    def get_temporal_extent(self):
        """Return (t_start, t_end) of the spike data.

        When ``duration`` was specified at construction, it is used as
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
        data = np.full(data_shape, self.padding_value, dtype=np.float32)
        self._cached_window_inds = []
        # The stored spikes of each window, and those of them that equal the padding value: a spike at the
        # start of its window without a pad, which the estimate reads as no spike.
        self._stored_per_window = np.zeros(n_windows, dtype=np.int64)
        self._empty_per_window = np.zeros(n_windows, dtype=np.int64)
        pad = self.start_pad_fraction * ws

        for i, spikes in enumerate(self.data_orig):
            window, place, since_start = spikes_in_windows(spikes, wt, ws, cap=self.max_samples_per_window,
                                                           tolerance=_PAUSE_TOLERANCE * ws)
            stored = (since_start + pad).astype(np.float32)
            data[window, i, place] = stored
            np.add.at(self._stored_per_window, window, 1)
            np.add.at(self._empty_per_window, window[stored == np.float32(self.padding_value)], 1)
            self._cached_window_inds.append(np.unique(window))

        # Convert to tensor on data_device.
        self.data = torch.tensor(data, device=self.data_device)

    def remove_invalid_windows(self):
        """Keep the windows that every stream is valid on, with their counts of stored spikes."""
        if self.window_manager is not None and self.data is not None:
            kept = self.window_manager.valid_windows
            self._stored_per_window = self._stored_per_window[kept]
            self._empty_per_window = self._empty_per_window[kept]
        super().remove_invalid_windows()

    def spikes_at_window_start(self):
        """``(read as empty, stored)``: the stored spikes of the windows that equal the padding value, and
        all stored spikes. A spike in two overlapping windows counts once for each."""
        return int(self._empty_per_window.sum()), int(self._stored_per_window.sum())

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
