# neural_mi/data/processors/continuous.py
"""The processor of a continuous stream: windows of the recorded samples of a signal on a regular clock."""
import warnings

import numpy as np
import torch

from neural_mi.data.grid import nearest_samples, sample_clock, samples_in, stretches
from neural_mi.data.processors.base import TemporalWindowDataset, _SampledStream
from neural_mi.messages import user_stacklevel

# One missing sample makes a pause of two periods. A window that gap_multiple lets reach across a pause longer
# than this many periods takes a later sample in place of the missing one.
_ONE_MISSING = 1.5


class ContinuousWindowDataset(_SampledStream, TemporalWindowDataset):
    """Windows of the recorded samples of a continuous stream.

    The period of the stream is the median interval of its time stamps, or ``1 / sample_rate``. A pause longer
    than ``gap_multiple`` periods is a hole, and a stretch is a run of samples without a hole
    (:func:`neural_mi.data.grid.stretches`). A window of n values holds n samples of one stretch that follow
    each other, from the sample nearest to its start (:func:`neural_mi.data.grid.nearest_samples`). A window
    that its stretch cannot fill is invalid, and so is a window whose start lies in a hole or outside the
    recording. No value of a window is created. A plan that keeps every window of its grid, as the rows of a
    quantity over time need, reads each value on the line between two samples instead, with zeros outside the
    recording.
    """

    def __init__(self, stream, window_manager=None, device=None, data_device='cpu'):
        """
        Parameters
        ----------
        stream : Stream
            The stream with every setting of its processor (:func:`neural_mi.data.plan.resolve_stream`). Its
            data has the shape ``(n_timepoints, n_channels)``. Arrays with additional trailing dimensions are
            flattened to ``(n_timepoints, n_channels * ...)``. Its time vector holds the stamp of each sample.
            Without one, the stamps come from ``sample_rate`` or are the sample numbers. The windower reads
            ``sample_rate``, ``period_tolerance``, ``gap_multiple`` and ``bridged_share``
            (``reference/PARAMETERS.md``).
        window_manager : WindowManager, optional
            External window manager for temporal alignment.
        device : str, optional
            Compute device. The data is stored on it only with ``data_device='auto'``.
        data_device : str, optional
            Device for storing ``self.data``.  Defaults to ``'cpu'``.
        """
        super().__init__(window_manager, device, data_device)
        data, settings = stream.data, stream.params
        period_tolerance = settings['period_tolerance']

        if isinstance(data, list):
            data = np.array(data)
        elif isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()

        if data.ndim == 1:
            data = np.expand_dims(data, 1)  # (n_timepoints, 1)
        elif data.ndim >= 3:
            n_timepoints = data.shape[0]
            data = data.reshape(n_timepoints, -1)
        self.data_orig = data  # (n_timepoints, n_channels)

        self.time_vector, self.period = sample_clock(self.data_orig.shape[0], stream.time, settings['sample_rate'])
        self.period_tolerance = period_tolerance
        self.gap_multiple, self.bridged_share = settings['gap_multiple'], settings['bridged_share']
        diffs = np.diff(self.time_vector)
        if len(diffs) > 1:
            median = float(np.median(diffs))
            first_two = float(diffs[0])
            if not np.isclose(first_two, median, rtol=period_tolerance):
                warnings.warn(
                    f"ContinuousWindowDataset: first inter-sample interval "
                    f"({first_two:.6g}) differs from the median ({median:.6g}) by more "
                    f"than period_tolerance={period_tolerance:g} of the median. The dataset uses the "
                    f"median. Check your time vector for boundary artifacts.",
                    UserWarning, stacklevel=user_stacklevel()
                )

        if len(self.time_vector) != self.data_orig.shape[0]:
            raise ValueError(
                f"time_vector length ({len(self.time_vector)}) must match the number of "
                f"data time points ({self.data_orig.shape[0]})."
            )
        self._stretch = stretches(self.time_vector, self.period, self.gap_multiple)
        self._valid = None
        self.start_distance, self.slipped_windows = 0.0, 0

        if window_manager is not None:
            self.set_window_manager(window_manager)
            self.move_data_to_windows()
        else:
            self.window_manager = None

    def _compute_max_samples_per_window(self):
        """How many samples a window of ``window_size`` holds: every sample stamped inside it
        (:func:`neural_mi.data.grid.samples_in`)."""
        self.max_samples_per_window = samples_in(self.window_manager.window_size, self.period)

    def window_starts_end(self, window_size: float) -> float:
        """A window starts no later than half a period after the sample from which the stream still holds a full
        window of samples. On a regular clock this is one window before the end of the extent."""
        n = samples_in(window_size, self.period)
        if n > len(self.time_vector):
            return -np.inf
        return float(self.time_vector[len(self.time_vector) - n]) + 0.5 * self.period

    def move_data_to_windows(self):
        """The windows of the stream, of shape ``(n_windows, n_channels, n)``, read at the starts of the window
        manager. Requires an attached window manager."""
        if self.window_manager is None:
            raise RuntimeError("Cannot move data to windows: Window manager not initialized")
        if getattr(self.window_manager, 'keep_every_window', False):
            self._move_on_the_line()
            return
        starts = np.asarray(self.window_manager.window_times, dtype=float)
        n, size = self.max_samples_per_window, len(self.time_vector)
        first, found = nearest_samples(self.time_vector, starts, self.period, self._stretch)
        last = first + n - 1
        inside = found & (first >= 0) & (last < size)
        first_at = np.clip(first, 0, size - 1)
        last_at = np.clip(last, 0, size - 1)
        valid = inside & (self._stretch[last_at] == self._stretch[first_at])
        self._valid = valid
        rows = np.clip(np.clip(first, 0, max(size - n, 0))[:, None] + np.arange(n)[None, :], 0, size - 1)
        self.data = torch.tensor(np.ascontiguousarray(self.data_orig[rows].transpose(0, 2, 1)),
                                 dtype=torch.float32, device=self.data_device)
        # How far the first sample of a kept window lies from its start, and how many kept windows reach across
        # a missing sample because gap_multiple lets them (their later values are one slot early).
        self.start_distance = float(np.max(np.abs(self.time_vector[first_at] - starts)[valid])) if valid.any() \
            else 0.0
        if self.gap_multiple > _ONE_MISSING:
            missing = np.diff(self.time_vector) > (_ONE_MISSING + 1e-6) * self.period
            count = np.concatenate([[0], np.cumsum(missing)])
            self.slipped_windows = int(np.sum(valid & (count[last_at] > count[first_at])))
        else:
            self.slipped_windows = 0

    def _move_on_the_line(self):
        """Every window of the grid, each value read on the line between the two samples around its time
        (:func:`numpy.interp`) and zero outside the recording. A plan that keeps every window reads its rows so."""
        n_windows, n = self.window_manager.n_windows, self.max_samples_per_window
        times = (np.asarray(self.window_manager.window_times, dtype=float)[:, None]
                 + np.arange(n)[None, :] * self.period).ravel()
        outside = (times < self.time_vector[0]) | (times > self.time_vector[-1])
        data = np.zeros((n_windows, self.data_orig.shape[1], n), dtype=np.float32)
        for i in range(self.data_orig.shape[1]):
            values = np.interp(times, self.time_vector, self.data_orig[:, i]).astype(np.float32)
            values[outside] = 0.0
            data[:, i, :] = values.reshape(n_windows, n)
        self._valid = np.ones(n_windows, dtype=bool)
        self.data = torch.tensor(data, device=self.data_device)

    def validate_window_coverage(self):
        """Which windows their stretch fills, from a start within half a period of a sample."""
        if self.window_manager is None:
            return None
        return self._valid

    def __getitem__(self, idx):
        return self.data[idx]
