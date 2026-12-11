# neural_mi/data/processors/binned.py
"""The processor of spike times with ``bin_size``: a window holds the spike counts of its bins."""
import numpy as np
import torch

from neural_mi.data.grid import _PAUSE_TOLERANCE, samples_in
from neural_mi.data.processors.base import TemporalWindowDataset
from neural_mi.data.processors.spikes import spikes_in_windows


class BinnedSpikeDataset(TemporalWindowDataset):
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
    window_manager : WindowManager, optional
    device : str or torch.device, optional
    data_device : str, optional
    """

    def __init__(self, stream, window_manager=None, device=None, data_device='cpu'):
        super().__init__(window_manager, device, data_device)
        settings = stream.params
        self.drop_empty_windows = settings['drop_empty_windows']
        self.data_orig = [np.sort(np.array(st)) for st in stream.data]
        self.bin_size = settings['bin_size']
        self._n_seconds = settings['duration']
        self.convert_counts_to_rates = settings['convert_counts_to_rates']
        if window_manager is not None:
            self.set_window_manager(window_manager)
            self.move_data_to_windows()
        else:
            self.window_manager = None

    def _compute_max_samples_per_window(self):
        """Number of bins per window = ceil(window_size / bin_size)."""
        self.max_samples_per_window = samples_in(
            self.window_manager.window_size, self.bin_size)

    def get_temporal_extent(self):
        valid = [st for st in self.data_orig if len(st) > 0]
        if not valid:
            return 0, 0
        t_end = float(self._n_seconds) if self._n_seconds is not None else max(st[-1] for st in valid)
        return min(st[0] for st in valid), t_end

    def move_data_to_windows(self):
        if self.window_manager is None:
            raise RuntimeError("Cannot move data to windows: Window manager not initialized")

        n_neurons = len(self.data_orig)
        n_windows = self.window_manager.n_windows
        n_bins = self.max_samples_per_window
        wt = self.window_manager.window_times  # (n_windows,)
        ws = self.window_manager.window_size

        data = np.zeros((n_windows, n_neurons, n_bins), dtype=np.float32)
        # Bin indices are assigned via rel_time / ws * n_bins, i.e. bins of
        # width ws/n_bins -- not necessarily self.bin_size, since n_bins =
        # ceil(ws/bin_size) rounds up whenever ws isn't an exact multiple of
        # bin_size. Normalizing by the requested bin_size in that case would
        # misreport spikes/second; normalize by the actual bin width used.
        actual_bin_width = ws / n_bins

        for i, spikes in enumerate(self.data_orig):
            # Every spike of a window counts, so no cap. A spike within a millionth of a bin before an edge of a
            # window or of a bin lies on the edge and counts in the bin that starts there.
            window, _, since_start = spikes_in_windows(spikes, wt, ws, tolerance=_PAUSE_TOLERANCE * actual_bin_width)
            if len(window):
                bins = np.clip(np.floor(since_start / ws * n_bins + _PAUSE_TOLERANCE).astype(np.int32), 0, n_bins - 1)
                # np.add.at (not plain assignment) since multiple spikes can
                # land in the same (window, bin) pair and must accumulate.
                np.add.at(data[:, i, :], (window, bins), 1.0)

            if self.convert_counts_to_rates:
                data[:, i, :] /= actual_bin_width

        self.data = torch.tensor(data, device=self.data_device)

    def validate_window_coverage(self):
        """Mark a window valid if at least one neuron fired in it.

        With ``drop_empty_windows=False`` every window is reported valid, so a
        silent bin survives as data. See the parameter's documentation for why
        that changes the estimand instead of merely relaxing a filter.
        """
        if not getattr(self, 'drop_empty_windows', True):
            return np.ones(self.data.shape[0], dtype=bool)
        # Use the filled data tensor: any window with a non-zero bin has data.
        # .cpu() first: self.data may live on an accelerator (dataset_device),
        # and .numpy() requires a CPU tensor.
        return (self.data.sum(dim=(1, 2)).cpu().numpy() > 0)
    
    def __getitem__(self, idx):
        return self.data[idx]
