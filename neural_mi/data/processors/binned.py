# neural_mi/data/processors/binned.py
"""The processor of spike times with ``bin_size``: a window holds the spike counts of its bins."""
import numpy as np
import torch

from neural_mi.data.grid import samples_in, time_tolerance
from neural_mi.data.processors.base import TemporalWindowDataset
from neural_mi.data.processors.spikes import SpikeTrains, spikes_in_windows


class BinnedSpikeDataset(SpikeTrains, TemporalWindowDataset):
    """Spike train dataset of spike counts in bins.

    Parameters
    ----------
    stream : Stream
        The stream with every setting of its processor (:func:`neural_mi.data.plan.resolve_stream`). Its data
        holds one array of spike times for each neuron, in seconds. The windower reads ``bin_size``,
        ``convert_counts_to_rates``, ``drop_empty_windows`` and ``duration`` (``reference/PARAMETERS.md``).
        ``drop_empty_windows=True`` discards a window without spikes, so the estimate is restricted to the
        windows in which the population was active. ``False`` keeps silent windows. The two are different
        quantities, because a shared silence carries information. ``False`` is safe only when the whole
        extent was recorded, because spike times alone cannot tell no spike from no recording.
    """

    def __init__(self, stream):
        super().__init__()
        settings = stream.params
        self.drop_empty_windows = settings['drop_empty_windows']
        self._set_trains(stream)
        self.bin_size = settings['bin_size']
        self.duration = settings['duration']
        self.convert_counts_to_rates = settings['convert_counts_to_rates']

    def _compute_max_samples_per_window(self):
        """The number of bins of a window: window_size / bin_size, rounded up unless it lies within a hundredth of a
        whole number (:func:`~neural_mi.data.grid.samples_in`)."""
        self.max_samples_per_window = samples_in(
            self.window_manager.window_size, self.bin_size)

    def move_data_to_windows(self):
        self._require_grid()

        n_neurons = len(self.data_orig)
        n_windows = self.window_manager.n_windows
        n_bins = self.max_samples_per_window
        wt = self.window_manager.window_times  # (n_windows,)
        ws = self.window_manager.window_size

        data = np.zeros((n_windows, n_neurons, n_bins), dtype=np.float32)
        # Bin indices are assigned via rel_time / ws * n_bins, i.e. bins of
        # width ws/n_bins -- not necessarily self.bin_size, since n_bins is a
        # whole number (samples_in) also when ws isn't an exact multiple of
        # bin_size. Normalizing by the requested bin_size in that case would
        # misreport spikes/second; normalize by the actual bin width used.
        actual_bin_width = ws / n_bins

        for i, spikes in enumerate(self.data_orig):
            # Every spike of a window counts, so no cap. A spike within the tolerance of an edge of a window or of
            # a bin (time_tolerance) lies on the edge and counts in the bin that starts there.
            tolerance = time_tolerance(actual_bin_width, wt)
            window, _, since_start = spikes_in_windows(spikes, wt, ws, tolerance=tolerance)
            if len(window):
                bins = np.clip(np.floor(since_start / ws * n_bins + tolerance[window] / actual_bin_width)
                               .astype(np.int32), 0, n_bins - 1)
                # np.add.at (not plain assignment) since multiple spikes can
                # land in the same (window, bin) pair and must accumulate.
                np.add.at(data[:, i, :], (window, bins), 1.0)

            if self.convert_counts_to_rates:
                data[:, i, :] /= actual_bin_width

        self.data = torch.tensor(data)

    def windows_of_each_neuron(self) -> np.ndarray:
        """For each window and each neuron, whether a bin of the window counts a spike of the neuron. The counts move
        to the CPU first, because they may lie on an accelerator (``dataset_device``)."""
        return self.data.sum(dim=2).cpu().numpy() > 0
