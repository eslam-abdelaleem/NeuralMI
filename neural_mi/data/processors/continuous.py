# neural_mi/data/processors/continuous.py
"""The processor of a continuous stream: windows of the samples of a signal on a regular clock."""
import warnings

import numpy as np
import torch

from neural_mi.data.grid import sample_clock, samples_in
from neural_mi.data.processors.base import TemporalWindowDataset, _SampledStream
from neural_mi.defaults import PROCESSOR_DEFAULTS
from neural_mi.messages import logger, user_stacklevel

_CONTINUOUS = PROCESSOR_DEFAULTS['continuous']


class ContinuousWindowDataset(_SampledStream, TemporalWindowDataset):
    """
    Dataset for continuous time series data.

    Note this class allows for irregular jumps in time between blocks of data,
    but assumes a constant sample rate.

    Notes
    -----
    **What ``min_coverage_fraction`` actually gates.** Coverage is measured purely
    by counting how many *source timestamps* (``self.time_vector`` entries) fall
    inside a window (see :meth:`validate_window_coverage`), it does not inspect
    whether the corresponding data *values* are finite. A window whose timestamps
    are all present but whose values are ``NaN`` is **not** flagged invalid by this
    check; ``np.interp`` has no NaN-awareness and will happily interpolate through
    NaN source values, producing NaN output. If your data has present-but-invalid
    stretches, filter/impute them before construction.

    **What gets zero-padded vs. interpolated.** Within a window, every target time
    is filled by linear interpolation (:func:`numpy.interp`) against the *entire*
    ``time_vector``, regardless of how large any internal gap is, the coverage
    fraction only decides whether the resulting window is later flagged valid or
    invalid; it does not bound how much of the window content is
    interpolation-bridged. Only target times that fall entirely before the first
    or after the last timestamp in ``time_vector`` are zero-padded (see
    :meth:`move_data_to_windows`). A window that straddles a large mid-recording
    gap can therefore still be marked "valid" (if enough raw timestamps happen to
    fall within its span) while most of its content is interpolated across the
    gap. If your data has large mid-recording gaps, consider pre-collapsing them
    (build a reindexed timeline with the gap removed) or raising
    ``min_coverage_fraction`` so gappy windows are excluded outright.
    """
    
    def __init__(self, data, time_vector=None, window_manager=None, device=None,
                 min_coverage_fraction=0.2, data_device='cpu', sample_rate=None,
                 period_tolerance=_CONTINUOUS['period_tolerance'], padded_share=_CONTINUOUS['padded_share'],
                 gap_multiple=_CONTINUOUS['gap_multiple'], bridged_share=_CONTINUOUS['bridged_share']):
        """
        Parameters
        ----------
        data : array-like
            Continuous data of shape ``(n_timepoints, n_channels)``.  Arrays
            with additional trailing dimensions are flattened to
            ``(n_timepoints, n_channels * ...)``.
        time_vector : array-like, optional
            Timestamps for each sample.  If None, integer indices
            ``[0, 1, 2, ...]`` are used.
        window_manager : WindowManager, optional
            External window manager for temporal alignment with another dataset.
        device : str, optional
            Compute device. The data is stored on it only with ``data_device='auto'``.
        min_coverage_fraction : float, optional
            Minimum fraction of a window that must be covered by actual data
            for the window to be considered valid.  Defaults to 0.2.  "Covered"
            means a count of source *timestamps* falling inside the window
            (see :meth:`validate_window_coverage`), not a check that the
            corresponding values are non-NaN, and it does not bound how much
            of a retained window's content is interpolation-bridged across
            internal gaps (see the class-level Notes and
            :meth:`move_data_to_windows`).
        data_device : str, optional
            Device for storing ``self.data``.  Defaults to ``'cpu'``.
        sample_rate : float, optional
            Explicit sample rate in Hz.  When provided, this overrides the
            inter-sample period inferred from ``time_vector``, useful
            when the time vector has floating-point rounding noise or when no
            time vector is supplied.
        period_tolerance : float, optional
            The first interval of ``time_vector`` may differ from the median
            interval by this fraction of it before the dataset warns.
        padded_share : float, optional
            The dataset warns when more than this share of the interpolated
            time points fall outside the recorded range and are filled with zeros.
        gap_multiple : float, optional
            An interval between samples longer than this many median periods
            counts as a gap.
        bridged_share : float, optional
            A retained window with more than this share of its samples
            interpolated across a gap warns.
        """
        super().__init__(window_manager, device, data_device)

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

        self.time_vector, self.period = sample_clock(self.data_orig.shape[0], time_vector, sample_rate)
        self.period_tolerance, self.padded_share = period_tolerance, padded_share
        self.gap_multiple, self.bridged_share = gap_multiple, bridged_share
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

        self.min_coverage_fraction = min_coverage_fraction

        if len(self.time_vector) != self.data_orig.shape[0]:
            raise ValueError(
                f"time_vector length ({len(self.time_vector)}) must match the number of "
                f"data time points ({self.data_orig.shape[0]})."
            )

        if window_manager is not None:
            self.set_window_manager(window_manager)
            self.move_data_to_windows()
        else:
            self.window_manager = None

    def _compute_max_samples_per_window(self):
        """How many sample slots a window of ``window_size`` holds.

        A window covers the half-open interval ``[t, t + window_size)``, so it
        holds ``window_size / period`` slots and consecutive windows at
        ``step_size = window_size`` tile the recording without sharing a
        sample. This matches the spike and categorical processors beside it and
        the shift-based builder in ``data/shift_windowing.py``, which windows
        via ``unfold`` and has always been half-open.

        Assumes a fixed sample rate outside large jumps, for efficiency.
        """
        self.max_samples_per_window = samples_in(
            self.window_manager.window_size, self.period)
    
    def move_data_to_windows(self):
        """
        Convert continuous data into windows.
        Continuous data of shape (n_timepoints, n_channels) is reshaped and interpolated
        to (n_windows, n_channels, n_timepoints_in_window)

        Requires an attached window manager

        Notes
        -----
        Every target sample time within a window is filled via
        :func:`numpy.interp` against the full ``time_vector``: interior gaps
        (target times that fall between two real timestamps, however far
        apart) are linearly interpolated across regardless of gap size. Only
        target times that fall entirely *before the first* or *after the
        last* timestamp in ``time_vector`` are zero-padded. Whether a given
        window is later kept or discarded is decided separately by
        :meth:`validate_window_coverage` and ``min_coverage_fraction``, which
        counts source timestamps per window and does not distinguish
        interpolated content from directly-sampled content.
        """
        if self.window_manager is None:
            raise RuntimeError("Cannot move data to windows: Window manager not initialized")
        
        # Preallocate output
        # max_samples_per_window is roughly window_size / period
        n_channels = self.data_orig.shape[1]
        data_shape = (self.window_manager.n_windows, n_channels, self.max_samples_per_window)
        data = np.full(data_shape, 0.0, dtype=np.float32)

        # Create target time grid for ALL windows: (n_windows, max_samples)
        # target_times[w, t] = window_start[w] + t * period
        time_offsets = np.arange(self.max_samples_per_window) * self.period

        # Use broadcasting to create (n_windows, max_samples) target times
        # Shape: (n_windows, 1) + (max_samples,) -> (n_windows, max_samples)
        target_times = self.window_manager.window_times[:, None] + time_offsets[None, :]

        # Flatten target times to 1D for efficient interpolation
        target_times_flat = target_times.ravel() # (n_windows * max_samples)

        # Mask for out-of-bounds (zero padding)
        # We check if target time is outside the range of actual data timestamps
        # Note: assuming time_vector is sorted
        t_min = self.time_vector[0]
        t_max = self.time_vector[-1]
        out_of_bounds = (target_times_flat < t_min) | (target_times_flat > t_max)
        n_oob = int(out_of_bounds.sum())
        total = len(target_times_flat)
        
        oob_frac = 0.0
        oob_windows = np.array([], dtype=int)
        if n_oob > 0:
            oob_frac = n_oob / total
            # Find which windows are affected
            oob_windows = np.unique(np.where(out_of_bounds.reshape(
                self.window_manager.n_windows, self.max_samples_per_window))[0])
            text = (f"ContinuousWindowDataset: {n_oob}/{total} interpolated time points "
                    f"({oob_frac:.1%}) are zero-padded due to data gaps. Affects {len(oob_windows)} window(s).")
            if oob_frac > self.padded_share:
                warnings.warn(text + f" The zero-padded share is above padded_share={self.padded_share:g}. "
                              f"Consider checking your time vector for large gaps.",
                              UserWarning, stacklevel=user_stacklevel())
            else:
                logger.debug(text)

        # min_coverage_fraction only counts source *timestamps* per window (see
        # validate_window_coverage) -- it says nothing about whether an
        # in-bounds target time is close to a real sample or is being bridged
        # across a large internal gap by np.interp. Track that separately per
        # window here; remove_invalid_windows() below warns about *retained*
        # windows once the final valid set is known.
        if len(self.time_vector) >= 2:
            left_idx = np.clip(
                np.searchsorted(self.time_vector, target_times_flat, side='right') - 1,
                0, len(self.time_vector) - 2,
            )
            local_gap = self.time_vector[left_idx + 1] - self.time_vector[left_idx]
            bridges_large_gap = (~out_of_bounds) & (local_gap > self.gap_multiple * self.period)
            self._interp_gap_fraction = bridges_large_gap.reshape(
                self.window_manager.n_windows, self.max_samples_per_window
            ).mean(axis=1)
        else:
            self._interp_gap_fraction = np.zeros(self.window_manager.n_windows)

        # Interpolate for each channel
        for i in range(n_channels):
            # np.interp expects 1D arrays
            # We interpolate the entire flattened grid at once
            interp_vals = np.interp(
                target_times_flat,
                self.time_vector,
                self.data_orig[:, i]
            ).astype(np.float32)
            # Apply zero padding
            interp_vals[out_of_bounds] = 0.0
            # Reshape back to (n_windows, max_samples) and assign
            data[:, i, :] = interp_vals.reshape(self.window_manager.n_windows, self.max_samples_per_window)

        self.data = torch.tensor(data, device=self.data_device)

    def validate_window_coverage(self):
        """Check which windows have sufficient data coverage.

        Notes
        -----
        "Coverage" here is a count of source **timestamps** from
        ``self.time_vector`` that fall within each window's
        ``[window_start, window_end)`` span (via :func:`numpy.searchsorted`),
        compared against ``min_coverage_fraction * max_samples_per_window``.
        It does *not* inspect the corresponding data values, a window whose
        timestamps are all present but whose values are ``NaN`` passes this
        check. It also does not measure how much of the window's
        *interpolated* content (see :meth:`move_data_to_windows`) spans an
        internal gap; a window can have enough raw timestamps to be marked
        valid while still being mostly gap-bridged by interpolation.
        """
        if self.window_manager is None:
            return None

        window_starts = self.window_manager.window_times
        window_ends = window_starts + self.window_manager.window_size

        # Find index in time_vector
        # Check if window actually contains data points
        start_inds = np.searchsorted(self.time_vector, window_starts, side='left')
        end_inds = np.searchsorted(self.time_vector, window_ends, side='left')

        # Window is valid if it contains at least one data point
        # Or we can be stricter.
        # Original logic was: "windows_with_spikes".
        # For continuous, we want windows that overlap with the time series.
        # But if there are gaps (jumps), start_inds and end_inds will point to the same index (if gap is larger than window).
        actual_counts = end_inds - start_inds
        # Minimum acceptable count based on coverage fraction
        min_count = int(np.ceil(self.min_coverage_fraction * self.max_samples_per_window))
        min_count = max(min_count, 1)  # always require at least 1 point

        valid = actual_counts >= min_count

        # Also enforce strict boundary containment if desired, but "data points check" handles gaps correctly.

        return valid

    def remove_invalid_windows(self):
        """Trim to valid windows, then warn if any *retained* window is mostly
        interpolated across an internal time_vector gap (see the gap-fraction
        computed in move_data_to_windows). min_coverage_fraction alone can't
        catch this. It only counts raw timestamps per window, not how far
        those timestamps are from the target sample times."""
        _gap_frac = getattr(self, '_interp_gap_fraction', None)
        _valid_mask = self.window_manager.valid_windows if self.window_manager is not None else None
        super().remove_invalid_windows()
        if _gap_frac is not None and _valid_mask is not None and len(_gap_frac) == len(_valid_mask):
            _retained_frac = _gap_frac[_valid_mask]
            _flagged = _retained_frac > self.bridged_share
            _n_flagged = int(_flagged.sum())
            if _n_flagged > 0:
                warnings.warn(
                    f"ContinuousWindowDataset: {_n_flagged}/{len(_retained_frac)} retained "
                    f"window(s) have more than bridged_share={self.bridged_share:g} of their samples "
                    f"bridged by interpolation across a gap longer than gap_multiple="
                    f"{self.gap_multiple:g} typical inter-sample periods. These "
                    f"windows passed min_coverage_fraction (enough raw timestamps are "
                    f"nearby) but much of their content may be fabricated by np.interp. "
                    f"Consider raising min_coverage_fraction or pre-collapsing large gaps "
                    f"in your data.",
                    UserWarning, stacklevel=user_stacklevel()
                )

    def __getitem__(self, idx):
        return self.data[idx]
