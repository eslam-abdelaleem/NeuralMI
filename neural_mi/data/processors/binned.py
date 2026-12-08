# neural_mi/data/processors/binned.py
"""The processor of spike times with ``bin_size``: a window holds the spike counts of its bins."""
import numpy as np
import torch

from neural_mi.data.grid import samples_in
from neural_mi.data.processors.base import TemporalWindowDataset
from neural_mi.data.processors.spikes import spikes_in_windows


class BinnedSpikeDataset(TemporalWindowDataset):
    """Spike train dataset using binned firing rates instead of raw spike times.

    Parameters
    ----------
    spike_times : list of np.ndarray
        One array of spike times per neuron, in seconds relative to session start.
    bin_size : float
        Width of each firing rate bin in seconds. Smaller bins preserve more
        temporal precision at the cost of a higher-dimensional input to the critic.
    window_manager : WindowManager, optional
    device : str or torch.device, optional
    normalize_bins : bool, optional
        If True, divide bin counts by bin_size to express as spikes/second.
        Default False, which keeps the counts.
    drop_empty_windows : bool, optional
        Whether a window with no spikes is discarded. Defaults to True, estimating
        the quantity restricted to the active subensemble in bits per *active*
        window. Set False to keep silent windows, which estimates the
        unrestricted quantity in bits per window. The two are different
        estimands, and neither is a corrected version of the other, since
        correlated silence carries real shared information. Only safe when the recorded extent is genuinely
        observed throughout, because no-spikes and not-recorded are
        indistinguishable from spike times alone. A timestamped continuous
        partner supplies that mask via its own coverage rule, which this flag
        leaves untouched.
    n_seconds : float, optional
        Explicit recording duration in seconds, used as the end of the temporal
        extent instead of the last observed spike, as in ``SpikeWindowDataset``.
    """

    def __init__(self, spike_times, bin_size: float,
                 window_manager=None, device=None, normalize_bins: bool = False,
                 data_device='cpu', drop_empty_windows: bool = True,
                 n_seconds=None):
        super().__init__(window_manager, device, data_device)
        self.drop_empty_windows = drop_empty_windows
        self.data_orig = [np.sort(np.array(st)) for st in spike_times]
        self.bin_size = bin_size
        self._n_seconds = n_seconds
        self.normalize_bins = normalize_bins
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
            # Every spike of a window counts, so no cap.
            window, _, since_start = spikes_in_windows(spikes, wt, ws)
            if len(window):
                bins = np.clip(np.floor(since_start / ws * n_bins).astype(np.int32), 0, n_bins - 1)
                # np.add.at (not plain assignment) since multiple spikes can
                # land in the same (window, bin) pair and must accumulate.
                np.add.at(data[:, i, :], (window, bins), 1.0)

            if self.normalize_bins:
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
