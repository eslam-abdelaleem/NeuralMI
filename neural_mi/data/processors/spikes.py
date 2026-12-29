# neural_mi/data/processors/spikes.py
"""The processor of spike times without bins: a window holds the time of each spike since its start."""
import warnings
from typing import Optional, Tuple

import numpy as np
import torch

from neural_mi.data.grid import time_tolerance
from neural_mi.data.processors.base import TemporalWindowDataset
from neural_mi.messages import logger, user_stacklevel


def max_events_in_window(event_times: np.ndarray, window_size: float) -> int:
    """
    Find the maximum number of events that can fit in a window of given size. Two events that lie one window apart up to
    the rounding of their times count as one window apart (:func:`neural_mi.data.grid.time_tolerance`), so the number
    does not depend on where the recording lies in time.

    Parameters
    ----------
    event_times : np.array
        Array of the time stamps of the events
    window_size : float
        Length of the time window in seconds/time units
        
    Returns
    -------
    int
        Maximum number of events that fit in any window of the given size. Returns 1 if
        no spikes are found to ensure a valid tensor shape.
    """
    times = np.array(event_times)
    longest = window_size + time_tolerance(window_size, times)
    max_count = 0
    left = 0
    for right in range(len(times)):
        # Move the left end forward until the window contains both events.
        while times[right] - times[left] > longest[right]:
            left += 1
        # Update max_count if current window is larger
        max_count = max(max_count, right - left + 1)
    
    return max(1, max_count)


def spike_population_extent(spikes, duration: Optional[float] = None) -> Tuple[Optional[float], Optional[float]]:
    """``(t_start, t_end)`` of a population of spike trains: ``t_start`` is the earliest spike of any neuron, and
    ``t_end`` is ``duration`` when the record of the spikes sets it (a recording can extend past its last spike),
    otherwise the latest spike of any neuron. A spike time can have any sign. A population without a spike has no
    time of its own, so its ``t_start`` is None and its ``t_end`` is ``duration``, or None without it. The plan gives
    it a start (:meth:`neural_mi.data.plan.RowPlan.latest_start`)."""
    valid = [np.asarray(st) for st in spikes if len(st) > 0]
    # The trains of a caller come in any order, so the extent reads the smallest and the largest time of each.
    t_start = min((float(st.min()) for st in valid), default=None)
    t_end = float(duration) if duration is not None else max((float(st.max()) for st in valid), default=None)
    return t_start, t_end


def trains_until(spikes, end: Optional[float]) -> list:
    """The spikes of each neuron up to the time ``end``, the ``duration`` of the record, or all of them without one. The
    windows of a call read no spike after ``duration`` (reference/PARAMETERS.md). What a call derives from the spikes
    beside the windows, such as the slots of a window and a shuffled population, reads these spikes too."""
    trains = [np.asarray(train, dtype=float) for train in spikes]
    return trains if end is None else [train[train <= end] for train in trains]


def spikes_in_windows(spikes: np.ndarray, starts: np.ndarray, window_size: float, cap=None,
                      tolerance=0.0):
    """The spikes of one neuron in each window ``[start, start + window_size)``, as three flat arrays: the
    window of each spike, its place among the spikes of its window and its time since the start of the
    window. Windows may overlap, so a spike can fall in more than one window. With ``cap`` a window keeps
    its first ``cap`` spikes. ``spikes`` and ``starts`` are sorted. A spike less than ``tolerance`` seconds
    before an edge of a window lies on the edge, so that the rounding of a time does not decide. It belongs
    to the window that starts there. Its time since the start is 0. ``tolerance`` is one number or one for each
    window, which then holds for both edges of that window."""
    none = (np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp), np.zeros(0, dtype=float))
    if len(spikes) == 0 or len(starts) == 0:
        return none
    tolerance = np.broadcast_to(np.asarray(tolerance, dtype=float), np.shape(starts))
    spikes = spikes[(spikes >= starts[0] - tolerance[0]) & (spikes < starts[-1] + window_size - tolerance[-1])]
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


def is_sorted(train: np.ndarray) -> bool:
    """Whether the spike times of one neuron are in the order of time."""
    return len(train) < 2 or bool(np.all(train[:-1] <= train[1:]))


def sorted_trains(spike_times) -> list:
    """One array of spike times for each neuron, in the order of time. The log of the call names the neurons whose
    times are not in this order (:func:`neural_mi.data.plan.resolve_streams`). Every reader of spike times searches the
    trains in this order: the two datasets of spike times (:class:`SpikeTrains`) and the cut of a plan
    (:func:`neural_mi.data.plan._cut_in_time`)."""
    trains = [np.array(train) for train in spike_times]
    return [train if is_sorted(train) else np.sort(train) for train in trains]


class SpikeTrains:
    """What the two datasets of spike times share (:class:`SpikeWindowDataset`, and ``BinnedSpikeDataset`` of
    binned.py): the sorted trains, the extent of the population and the windows that hold a spike. Each of them says
    which windows contain a spike of which neuron (``windows_of_each_neuron``)."""

    def _set_trains(self, stream) -> None:
        """One sorted array of spike times for each neuron of ``stream`` (:func:`sorted_trains`). ``signal`` is the
        signal of the stream in a message."""
        self.signal = stream.signal
        self.data_orig = sorted_trains(stream.data)

    def get_temporal_extent(self):
        """``(t_start, t_end)`` of the spikes (:func:`spike_population_extent`). With ``duration`` the extent ends
        there, so that the windows cover the whole recording when it extends beyond the last spike. No window reaches
        beyond the end (``window_starts``)."""
        return spike_population_extent(self.data_orig, self.duration)

    def validate_window_coverage(self):
        """Which windows contain a spike of any neuron (``windows_of_each_neuron`` of each dataset). With
        ``drop_empty_windows=False`` every window is valid, so a silent window survives as data. The documentation
        of the setting says why that changes the estimand instead of merely relaxing a filter."""
        if not self.drop_empty_windows:
            return np.ones(len(self.window_manager.window_times), dtype=bool)
        return self.windows_of_each_neuron().any(axis=1)


class SpikeWindowDataset(SpikeTrains, TemporalWindowDataset):
    """Dataset for spike train data."""
    
    def __init__(self, stream):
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
        """
        super().__init__()
        settings = stream.params
        self._set_trains(stream)
        self.drop_empty_windows = settings['drop_empty_windows']
        self.padding_value = settings['padding_value']
        self.drop_bursty_neurons = settings['drop_bursty_neurons']
        self.burst_factor = settings['burst_factor']
        self._excluded_neurons = []
        self._max_spikes_cap = settings['max_spikes_per_window']
        self.duration = settings['duration']
        self.start_pad_fraction = settings['start_pad_fraction']
        # A stream cut from a longer one keeps the width of the rows of the longer stream (RowPlan.cut).
        self._given_width = getattr(stream, 'width', None)
        # The slots that the fullest window needs, where max_spikes_per_window keeps fewer (spikes_beyond_the_cap).
        self._slots_needed = None

    def width(self) -> dict:
        """What fixes the width of the rows of this stream: the slots of a neuron in a window and the neurons
        that ``drop_bursty_neurons`` leaves out, by their place in the data of the call."""
        return {'slots': self.max_samples_per_window, 'left_out': list(self._excluded_neurons)}

    def _compute_max_samples_per_window(self):
        if self._given_width is not None:
            # A cut of a longer stream keeps its slots and leaves out the neurons that the longer stream left
            # out, so that a row of the cut is as wide as a row of the longer stream. The longer stream gave the
            # messages about them.
            left_out = set(self._given_width['left_out'])
            self._excluded_neurons = sorted(left_out)
            self.data_orig = [st for i, st in enumerate(self.data_orig) if i not in left_out]
            self.max_samples_per_window = self._given_width['slots']
            return
        per_neuron_max = np.array([
            max_events_in_window(train, self.window_manager.window_size)
            for train in trains_until(self.data_orig, self.duration)
        ])
        median_max = np.median(per_neuron_max)

        if self.drop_bursty_neurons and median_max > 0:
            threshold = self.burst_factor * median_max
            bursty = np.where(per_neuron_max > threshold)[0]
            if len(bursty) > 0:
                self._excluded_neurons = bursty.tolist()
                logger.info(
                    f"nmi.Spikes(drop_bursty_neurons=True) leaves out {len(bursty)} "
                    f"{'neuron' if len(bursty) == 1 else 'neurons'} of {self.signal} (indices {bursty.tolist()}). "
                    f"The fullest window of each holds more than nmi.Spikes(burst_factor={self.burst_factor:g}) times "
                    f"the median of {median_max:.1f} spikes over the neurons. The signal keeps "
                    f"{len(self.data_orig) - len(bursty)} of its {len(self.data_orig)} neurons."
                )
                # Filter data_orig in-place for this instance
                self.data_orig = [st for i, st in enumerate(self.data_orig)
                                if i not in set(bursty)]
                per_neuron_max = np.delete(per_neuron_max, bursty)

        self.max_samples_per_window = int(np.max(per_neuron_max)) if len(per_neuron_max) > 0 else 1

        # Apply user-specified cap on allocated spike slots. The plan counts the spikes that the cap drops once the
        # windows are cut (data.plan.warn_spikes_beyond_the_cap).
        if self._max_spikes_cap is not None:
            capped = max(1, int(self._max_spikes_cap))
            if self.max_samples_per_window > capped:
                self._slots_needed = self.max_samples_per_window
            self.max_samples_per_window = min(self.max_samples_per_window, capped)

        if median_max > 0 and self.max_samples_per_window > self.burst_factor * median_max:
            worst_neuron = int(np.argmax(per_neuron_max))
            warnings.warn(
                f"Neuron {worst_neuron} of {self.signal} sets the width of the rows. The rows give every neuron "
                f"{self.max_samples_per_window} slots in a window, more than nmi.Spikes(burst_factor="
                f"{self.burst_factor:g}) times the median of {median_max:.1f} spikes that the neurons reach in "
                f"their fullest window. nmi.Spikes(drop_bursty_neurons=True) leaves such neurons out.",
                UserWarning, stacklevel=user_stacklevel()
            )

    def move_data_to_windows(self):
        """
        Convert spike times into windowed format.
        Spike data of form [(n_channels, n_spikes)] is reshaped to
        (n_windows, n_channels, n_samples_in_window).

        Supports both non-overlapping and overlapping windows (step_size < window_size).
        Each spike is assigned to every window whose time range contains it.

        Requires an attached window manager.
        """
        self._require_grid()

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
        # The spikes that each window holds and those of them beyond the cap of max_spikes_per_window.
        self._held_per_window = np.zeros(n_windows, dtype=np.int64)
        self._beyond_per_window = np.zeros(n_windows, dtype=np.int64)
        pad = self.start_pad_fraction * ws
        tolerance = time_tolerance(ws, wt)
        edges = np.broadcast_to(np.asarray(tolerance, dtype=float), np.shape(wt))

        for i, spikes in enumerate(self.data_orig):
            window, place, since_start = spikes_in_windows(spikes, wt, ws, cap=self.max_samples_per_window,
                                                           tolerance=tolerance)
            stored = (since_start + pad).astype(np.float32)
            data[window, i, place] = stored
            np.add.at(self._stored_per_window, window, 1)
            np.add.at(self._empty_per_window, window[stored == np.float32(self.padding_value)], 1)
            self._cached_window_inds.append(np.unique(window))
            if self._slots_needed is not None and len(spikes) and n_windows:
                # The spikes of each window, counted with the bounds of spikes_in_windows.
                held = (np.searchsorted(spikes, wt + ws - edges, side='left')
                        - np.searchsorted(spikes, wt - edges, side='left'))
                self._held_per_window += held
                self._beyond_per_window += np.maximum(held - self.max_samples_per_window, 0)

        self.data = torch.tensor(data)

    def remove_invalid_windows(self):
        """Keep the windows that every stream is valid on, with their counts of stored spikes."""
        kept = self.window_manager.valid_windows
        self._stored_per_window = self._stored_per_window[kept]
        self._empty_per_window = self._empty_per_window[kept]
        self._held_per_window = self._held_per_window[kept]
        self._beyond_per_window = self._beyond_per_window[kept]
        super().remove_invalid_windows()

    def spikes_beyond_the_cap(self, rows=None) -> Optional[Tuple[int, int, int, int]]:
        """``(dropped, held, needed, kept)`` where ``max_spikes_per_window`` keeps fewer slots than the fullest
        window needs, else None: the spikes of the windows beyond the cap, all spikes of the windows, the slots
        that the fullest window needs and the slots that the cap keeps. A spike in two overlapping windows counts
        once for each. ``rows`` marks the windows that are counted. Without it every window is counted."""
        if self._slots_needed is None:
            return None
        rows = slice(None) if rows is None else np.asarray(rows, dtype=bool)
        return (int(self._beyond_per_window[rows].sum()), int(self._held_per_window[rows].sum()),
                int(self._slots_needed), int(self.max_samples_per_window))

    def spikes_at_window_start(self, rows=None):
        """``(read as empty, stored)``: the stored spikes of the windows that equal the padding value, and
        all stored spikes. A spike in two overlapping windows counts once for each. ``rows`` marks the windows that
        are counted. Without it every window is counted."""
        rows = slice(None) if rows is None else np.asarray(rows, dtype=bool)
        return int(self._empty_per_window[rows].sum()), int(self._stored_per_window[rows].sum())

    def windows_of_each_neuron(self) -> np.ndarray:
        """For each window and each neuron of the rows, whether a spike of the neuron fell in the window when the
        windows were cut (:meth:`move_data_to_windows`)."""
        fired = np.zeros((len(self.window_manager.window_times), len(self._cached_window_inds)), dtype=bool)
        for neuron, windows in enumerate(self._cached_window_inds):
            fired[windows, neuron] = True
        return fired
