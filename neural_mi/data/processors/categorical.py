# neural_mi/data/processors/categorical.py
"""The processor of a categorical stream: windows of labels, encoded as one-hot vectors or as shares."""
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from neural_mi.data.grid import sample_clock, samples_in
from neural_mi.data.processors.base import TemporalWindowDataset, _SampledStream
from neural_mi.defaults import PROCESSOR_DEFAULTS
from neural_mi.messages import logger, user_stacklevel

_CATEGORICAL = PROCESSOR_DEFAULTS['categorical']


def relabel_categorical_data(data) -> np.ndarray:
    """Coerce ``data`` to non-negative, consecutive integer category codes.

    Shared by :class:`CategoricalWindowDataset` and the reslice-based
    ``shift_windows`` path (``neural_mi/data/shift_windowing.py``) so
    both apply the exact same auto-relabeling/validation to categorical
    input, regardless of which windowing mechanism ends up used.

    Parameters
    ----------
    data : array-like
        Categorical data of shape ``(n_timepoints, n_channels)`` (or
        ``(n_timepoints,)``, treated as one channel).

    Returns
    -------
    np.ndarray
        ``(n_timepoints, n_channels)`` array of dtype ``int32``.
    """
    arr = np.array(data)
    if arr.ndim == 1:
        arr = np.expand_dims(arr, 1)  # (n_timepoints, 1), mirrors ContinuousWindowDataset
    if not np.issubdtype(arr.dtype, np.integer):
        # return_inverse always returns a flattened array regardless of
        # input shape (both NumPy <2.0 and current behavior) -- reshape
        # back or multi-channel labels get silently collapsed to 1-D.
        original_dtype = arr.dtype
        unique_labels, indices = np.unique(arr, return_inverse=True)
        arr = indices.reshape(arr.shape)
        logger.info(
            f"CategoricalWindowDataset: input data has dtype {original_dtype}, not an "
            f"integer type. Automatically relabeled to consecutive integer category "
            f"codes 0..{len(unique_labels) - 1}, assigned in ascending sorted order of "
            f"the {len(unique_labels)} distinct values found ({unique_labels[:10].tolist()}"
            f"{', ...' if len(unique_labels) > 10 else ''}). Pass already-integer-coded "
            f"data (e.g. `data.astype(int)`) if you need to control the code assignment "
            f"yourself."
        )
    elif arr.size > 0 and arr.min() < 0:
        # Integer-typed input skips the relabeling above, so a negative
        # label would otherwise reach np.bincount downstream (via
        # n_categories = data.max() + 1) and raise an opaque error there.
        raise ValueError(
            f"CategoricalWindowDataset: integer-typed labels must be "
            f"non-negative because they index np.bincount directly. The "
            f"smallest label is {arr.min()}. Non-integer labels (strings or "
            f"floats, for example) are relabelled to consecutive non-negative "
            f"integers automatically. If these values are category codes, "
            f"remap them to [0, n_categories) first."
        )
    return np.asarray(arr, dtype=np.int32)


def warn_if_encoding_is_wide(n_categories: int, samples: int, max_encoding_width: int) -> None:
    """Warn when ``encoding='full_trajectory'`` gives a window more columns than ``max_encoding_width``. The
    window has one column for each category and sample. Both routes of a row plan call it."""
    width = n_categories * samples
    if width > max_encoding_width:
        warnings.warn(
            f"CategoricalWindowDataset: encoding='full_trajectory' will produce "
            f"a {width}-dimensional input per window "
            f"({n_categories} categories × ~{samples} timesteps), which is wider than "
            f"max_encoding_width={max_encoding_width}. "
            f"Consider encoding='majority_vote' for large windows.",
            UserWarning, stacklevel=user_stacklevel()
        )


ENCODINGS = ('majority_vote', 'probability', 'full_trajectory')


def encode_categories(labels: torch.Tensor, n_categories: int, encoding: str) -> torch.Tensor:
    """The rows of a categorical stream from the labels of its windows. Both routes of a row plan call it.

    ``labels`` has the shape ``(n_windows, n_channels, slots)`` and holds -1 where a slot has no sample.
    ``'majority_vote'`` gives the one-hot vector of the most frequent label of a window, the lowest label
    among the most frequent ones. ``'probability'`` gives the share of each label among the samples of a
    window. ``'full_trajectory'`` gives the one-hot vector of each slot, slot after slot, so slot ``p``
    fills the columns ``p * n_categories`` to ``(p + 1) * n_categories``. A window or a slot without a
    sample gives zeros.
    """
    if encoding not in ENCODINGS:
        raise ValueError(f"Unknown encoding '{encoding}'. Expected 'majority_vote', 'probability' or "
                         f"'full_trajectory'.")
    present = labels >= 0
    one_hot = F.one_hot(labels.clamp(min=0).long(), num_classes=n_categories).float() * present.unsqueeze(-1)
    n_windows, n_channels, slots = labels.shape
    if encoding == 'full_trajectory':
        return one_hot.reshape(n_windows, n_channels, slots * n_categories)
    counts = one_hot.sum(dim=2)
    total = present.sum(dim=2, keepdim=True)
    if encoding == 'probability':
        return counts / total.clamp(min=1)
    winner = F.one_hot(counts.argmax(dim=-1), num_classes=n_categories).float()
    return winner * (total > 0)


class CategoricalWindowDataset(_SampledStream, TemporalWindowDataset):
    """Dataset for categorical time series data with one-hot encoding."""
    
    def __init__(self, data, time_vector=None, window_manager=None, device=None,
                 min_coverage_fraction=0.2, encoding: str = 'majority_vote',
                 data_device='cpu', sample_rate=None, max_encoding_width=_CATEGORICAL['max_encoding_width']):
        """
        Parameters
        ----------
        data : array-like
            Categorical data of shape ``(n_timepoints, n_channels)`` with
            integer category labels.  Non-integer arrays are mapped to
            consecutive integers automatically.
        time_vector : array-like, optional
            Timestamps for each sample.  If None, integer indices are used.
        window_manager : WindowManager, optional
            External window manager for temporal alignment.
        device : str, optional
            Compute device. The data is stored on it only with ``data_device='auto'``.
        min_coverage_fraction : float, optional
            Minimum fraction of a window covered by actual data for it to be
            considered valid.  Defaults to 0.2.
        encoding : {'majority_vote', 'probability', 'full_trajectory'}, optional
            Method for encoding categorical data within each window.
        data_device : str, optional
            Device for storing ``self.data``.  Defaults to ``'cpu'``.
        sample_rate : float, optional
            Explicit sample rate in Hz.  Overrides the inter-sample period
            inferred from ``time_vector`` when provided.
        max_encoding_width : int, optional
            ``encoding='full_trajectory'`` warns when a window's input would be
            wider than this.
        """
        super().__init__(window_manager, device, data_device)

        self.data_orig = relabel_categorical_data(data)

        self.time_vector, self.period = sample_clock(self.data_orig.shape[0], time_vector, sample_rate)

        if len(self.time_vector) != self.data_orig.shape[0]:
            raise ValueError(
                f"time_vector must be same length as data. "
                f"Received {len(self.time_vector)} time points and {self.data_orig.shape[0]} data points"
            )
        
        # Total one-hot encoded dimensions. How wide encoding='full_trajectory' makes a window's input is
        # known once a window manager sets the window, so move_data_to_windows checks it.
        self.encoding = encoding
        self.n_categories = self.data_orig.max() + 1
        self.max_encoding_width = max_encoding_width
        self.min_coverage_fraction = min_coverage_fraction

        # Process data if window manager is available
        if window_manager is not None:
            self.set_window_manager(window_manager)
            self.move_data_to_windows()
        else:
            self.window_manager = None
    
    def _compute_max_samples_per_window(self):
        """Compute maximum samples that fit in a window."""
        self.max_samples_per_window = samples_in(
            self.window_manager.window_size, self.period)
    
    def move_data_to_windows(self):
        """The windows of the stream, encoded by ``encoding`` (:func:`encode_categories`): one-hot vectors
        or shares of shape ``(n_windows, n_channels, n_categories)``, or one one-hot vector for each slot
        of a window under ``'full_trajectory'``. Requires an attached window manager."""
        if self.window_manager is None:
            raise RuntimeError("Cannot move data to windows: Window manager not initialized")
        logger.debug(f"CategoricalWindowDataset: using encoding='{self.encoding}'")
        by_slot = self.encoding == 'full_trajectory'
        if by_slot:
            warn_if_encoding_is_wide(self.n_categories, samples_in(self.window_manager.window_size, self.period),
                                     self.max_encoding_width)
        labels, self._window_counts = self._window_labels(by_slot)
        self.data = encode_categories(torch.as_tensor(labels), self.n_categories,
                                      self.encoding).to(self.data_device)

    def _window_labels(self, by_slot: bool):
        """The labels of every window, with -1 where a window has no sample, and the number of samples in
        each window. A window holds the samples whose stamps fall in ``[start, start + window_size)``, so a
        sample belongs to every window that covers it. With ``by_slot`` a window has one slot for each
        period and a sample goes into the slot that its stamp falls in. A period without a sample leaves
        its slot empty, so a sample after a gap keeps its place in time. When two stamps fall into one slot,
        the later sample stays. Without ``by_slot`` a window lists its samples in time order."""
        wt = self.window_manager.window_times
        ws = self.window_manager.window_size
        n_windows, n_channels = self.window_manager.n_windows, self.data_orig.shape[1]
        mask = (self.time_vector >= self.window_manager.t_start) & \
            (self.time_vector < self.window_manager.t_end + ws)
        times_in, data_in = self.time_vector[mask], self.data_orig[mask]
        first = np.searchsorted(times_in, wt, side='left')
        counts = np.searchsorted(times_in, wt + ws, side='left') - first
        window = np.repeat(np.arange(n_windows), counts)
        place = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
        sample = np.repeat(first, counts) + place
        if by_slot:
            width = self.max_samples_per_window
            # The slot of each sample, from its stamp. The small term keeps a sample stamped on a slot's
            # edge, up to rounding, in the slot that it starts.
            place = np.floor((times_in[sample] - wt[window]) / self.period + 1e-6).astype(int)
            # A sample stamped within rounding of the window's end belongs to the next window's first slot.
            inside = place < width
            window, place, sample = window[inside], place[inside], sample[inside]
            # The stamps are in order, so the last sample of a slot is the one before the slot changes.
            last = np.append((window[1:] != window[:-1]) | (place[1:] != place[:-1]), True) if len(window) else \
                np.zeros(0, dtype=bool)
            window, place, sample = window[last], place[last], sample[last]
        else:
            width = int(counts.max()) if n_windows else 0
        labels = np.full((n_windows, n_channels, width), -1, dtype=np.int64)
        labels[window, :, place] = data_in[sample]
        return labels, counts

    def validate_window_coverage(self):
        """Check which windows have sufficient data coverage."""
        if self.window_manager is None:
            return None
        max_samples = self.max_samples_per_window
        min_count = max(1, int(np.ceil(self.min_coverage_fraction * max_samples)))
        return self._window_counts >= min_count
    
    def __getitem__(self, idx):
        """Return one-hot encoded windowed data at index."""
        return self.data[idx]
