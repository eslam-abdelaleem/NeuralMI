# neural_mi/data/processors/categorical.py
"""The processor of a categorical stream: windows of labels, encoded as one-hot vectors or as shares."""
import warnings
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from neural_mi.data.grid import (LABEL_GAP, sample_clock, samples_in, slotted_samples, stamped_samples,
                                 whole_at_least)
from neural_mi.data.processors.base import TemporalWindowDataset, SampledStream
from neural_mi.messages import logger, user_stacklevel

def relabel_categorical_data(data, labels=None, signal: str = 'the signal') -> np.ndarray:
    """Coerce ``data`` to non-negative, consecutive integer category codes.

    Labels that are integers are kept. Other values are numbered 0, 1, 2 and so
    on in their sorted order. ``labels`` are the sorted values of a longer
    stream, so that a part of it takes the codes of the longer stream.
    :class:`CategoricalWindowDataset` and the route that cuts windows by sample
    number (``data.shifters``) both read categorical data with this function.

    Parameters
    ----------
    data : array-like
        Categorical data of shape ``(n_samples, n_channels)`` (or
        ``(n_samples,)``, treated as one channel).
    signal : str, optional
        The signal in a message, as in "the signal `x`".

    Returns
    -------
    np.ndarray
        ``(n_samples, n_channels)`` array of dtype ``int32``.
    """
    arr = np.array(data)
    if arr.ndim == 1:
        arr = np.expand_dims(arr, 1)  # (n_samples, 1), mirrors ContinuousWindowDataset
    if not np.issubdtype(arr.dtype, np.integer) and labels is not None:
        # A stream cut from a longer one takes the codes of the longer stream (RowPlan.cut).
        arr = np.searchsorted(labels, arr)
    elif not np.issubdtype(arr.dtype, np.integer):
        # return_inverse always returns a flattened array regardless of
        # input shape (both NumPy <2.0 and current behavior) -- reshape
        # back or multi-channel labels get silently collapsed to 1-D.
        original_dtype = arr.dtype
        unique_labels, indices = np.unique(arr, return_inverse=True)
        arr = indices.reshape(arr.shape)
        logger.info(
            f"The labels of {signal} have the dtype {original_dtype}, not an "
            f"integer type. The library relabels them to the codes 0..{len(unique_labels) - 1}, "
            f"in the ascending order of the {len(unique_labels)} distinct values ({unique_labels[:10].tolist()}"
            f"{', ...' if len(unique_labels) > 10 else ''}). Pass integer codes, as in "
            f"`data.astype(int)`, to choose the codes yourself."
        )
    elif arr.size > 0 and arr.min() < 0:
        # Integer-typed input skips the relabeling above, so a negative
        # label would otherwise reach np.bincount downstream (via
        # n_categories = data.max() + 1) and raise an opaque error there.
        raise ValueError(
            f"The integer labels of {signal} must not be negative, because each label "
            f"counts as the code of its category. The smallest label is {arr.min()}. Labels that are "
            f"no integers, such as strings or floats, are relabelled to consecutive codes "
            f"automatically. Remap category codes to the range from 0 to the number of categories first."
        )
    return np.asarray(arr, dtype=np.int32)


def category_width(data, codes, width=None) -> Dict[str, Any]:
    """What fixes the width of the rows of categorical ``data`` with the codes ``codes``: the distinct values
    that the codes stand for and the number of categories. Integer labels are their own codes, so their
    distinct values are None.
    A stream cut from a longer one (``width`` given, :meth:`neural_mi.data.plan.RowPlan.cut`) keeps the width of
    the longer stream, so that a row of the cut is as wide as a row of the longer stream."""
    if width is not None:
        return width
    values = np.asarray(data)
    labels = None if np.issubdtype(values.dtype, np.integer) else np.unique(values)
    return {'labels': labels, 'n_categories': int(codes.max()) + 1 if np.size(codes) else 1}


def warn_if_encoding_is_wide(n_categories: int, samples: int, warn_encoding_width_above: int,
                             signal: str = 'the signal') -> None:
    """Warn when ``encoding_method='full_trajectory'`` gives a window more columns than ``warn_encoding_width_above``. The
    window has one column for each category and sample. ``signal`` is the signal in the warning, as in "the signal
    `x`". Both routes of a row plan call it."""
    width = n_categories * samples
    if width > warn_encoding_width_above:
        warnings.warn(
            f"nmi.Categorical(encoding_method='full_trajectory') gives each window of {signal} {width} columns "
            f"({n_categories} categories × about {samples} samples). That is more than "
            f"nmi.Categorical(warn_encoding_width_above={warn_encoding_width_above}). "
            f"nmi.Categorical(encoding_method='majority_vote') gives a long window fewer columns.",
            UserWarning, stacklevel=user_stacklevel()
        )


ENCODINGS = ('majority_vote', 'probability', 'full_trajectory')

# The two readings of a categorical stream. 'clock' reads its labels as samples on a clock, as a continuous window
# reads its samples. 'timestamps' gives a window the labels that are stamped inside it.
READINGS = ('clock', 'timestamps')


def encode_categories(labels: torch.Tensor, n_categories: int, encoding: str) -> torch.Tensor:
    """The rows of a categorical stream from the labels of its windows. Both routes of a row plan call it.

    ``labels`` has the shape ``(n_windows, n_channels, slots)``, one label for each slot, or the shape
    ``(n_windows, n_channels, slots, depth)``, up to ``depth`` labels for each slot. It holds -1 where a slot has
    no label. ``'majority_vote'`` gives the one-hot vector of the most frequent label of a window, the lowest
    label among the most frequent ones. ``'probability'`` gives the share of each label among the labels of a
    window. ``'full_trajectory'`` gives the number of the labels of each category in each slot, slot after slot,
    so slot ``p`` fills the columns ``p * n_categories`` to ``(p + 1) * n_categories``. A slot with one label
    gives the one-hot vector of that label. A window or a slot without a label gives zeros.
    """
    if labels.dim() == 3:
        labels = labels.unsqueeze(-1)
    present = labels >= 0
    one_hot = F.one_hot(labels.clamp(min=0).long(), num_classes=n_categories).float() * present.unsqueeze(-1)
    in_slot = one_hot.sum(dim=3)                                # the labels of each category in each slot
    n_windows, n_channels, slots = in_slot.shape[:3]
    if encoding == 'full_trajectory':
        return in_slot.reshape(n_windows, n_channels, slots * n_categories)
    counts = in_slot.sum(dim=2)
    total = present.sum(dim=(2, 3)).unsqueeze(-1)
    if encoding == 'probability':
        return counts / total.clamp(min=1)
    winner = F.one_hot(counts.argmax(dim=-1), num_classes=n_categories).float()
    return winner * (total > 0)


# A label is far from its slot when it is stamped more than FAR_BEFORE_SLOT slots before the time of the slot or more
# than FAR_AFTER_SLOT slots after it (CategoricalWindowDataset.far_labels).
FAR_BEFORE_SLOT, FAR_AFTER_SLOT = 0.8, 0.7


class CategoricalWindowDataset(SampledStream, TemporalWindowDataset):
    """Dataset of a categorical stream. Its rows are one-hot vectors, shares, or the number of the labels of each
    category in each slot (:func:`encode_categories`)."""

    def __init__(self, stream):
        """
        Parameters
        ----------
        stream : Stream
            The stream with every setting of its processor (:func:`neural_mi.data.plan.resolve_stream`). Its
            data has the shape ``(n_samples, n_channels)`` and holds integer labels. Other values are mapped
            to consecutive integers. Its ``time`` has the time stamp of each sample. Without one, the stamps
            come from ``sample_rate`` or are the sample numbers. The windower reads ``min_coverage_fraction``,
            ``encoding_method``, ``reading_method``, ``sample_rate`` and ``warn_encoding_width_above``
            (``reference/PARAMETERS.md``).
        """
        super().__init__()
        data, settings = stream.data, stream.params
        given = getattr(stream, 'width', None)
        self.signal = stream.signal
        self.data_orig = relabel_categorical_data(data, None if given is None else given['labels'], self.signal)
        self._width = category_width(data, self.data_orig, given)

        self.timestamps, self.period = sample_clock(self.data_orig.shape[0], stream.time, settings['sample_rate'])

        self.reading_method = settings['reading_method']
        if self.reading_method == 'clock':
            self._set_clock(stream, LABEL_GAP)
        else:
            # No clock is fitted for a stream that is read at its time stamps. A part of a longer stream takes
            # the period of the longer stream, so that its slots are the slots of the longer stream.
            if stream.clock is not None:
                self.period = float(stream.clock[0])
            self._stretch, self.clock = None, None

        # Total one-hot encoded dimensions. How wide encoding_method='full_trajectory' makes a window's input is
        # known once a window manager sets the window, so move_data_to_windows checks it.
        self.encoding_method = settings['encoding_method']
        self.n_categories = self._width['n_categories']
        self.warn_encoding_width_above = settings['warn_encoding_width_above']
        self.min_coverage_fraction = settings['min_coverage_fraction']

    def width(self) -> Dict[str, Any]:
        """What fixes the width of the rows of this stream (:func:`category_width`)."""
        return self._width

    def move_data_to_windows(self):
        """The windows of the stream, encoded by ``encoding`` (:func:`encode_categories`): one-hot vectors
        or shares of shape ``(n_windows, n_channels, n_categories)``, or the number of the labels of each
        category in each slot of a window under ``'full_trajectory'``. Requires an attached window manager."""
        self._require_grid()
        logger.debug(f"The labels of {self.signal} are encoded with encoding_method='{self.encoding_method}'.")
        by_slot = self.encoding_method == 'full_trajectory'
        if by_slot:
            warn_if_encoding_is_wide(self.n_categories, samples_in(self.window_manager.window_size, self.period),
                                     self.warn_encoding_width_above, self.signal)
        labels, self.filled_slots = self._window_labels(by_slot)
        self.data = encode_categories(torch.as_tensor(labels), self.n_categories, self.encoding_method)

    def _window_labels(self, by_slot: bool):
        """The labels of every window, with -1 where a window has no label, and the number of the filled slots of
        each window. A window has one slot for each period of the stream.

        Under ``reading_method='clock'`` a window holds the labels of the samples that a continuous window with
        the same start holds (:func:`neural_mi.data.grid.slotted_samples`). A window that is shorter than one
        period holds a label only when the label lies at most 0.55 windows before its start or less than 0.45
        windows after it. Both bounds lie a millionth of a window earlier, so that the rounding of a time stamp
        does not decide. A label that is slower than the window therefore belongs to the window whose start is
        nearest to it. A slot without a sample stays empty, so a sample after a gap keeps its place in time. Each
        slot holds one label at most. ``far_labels`` holds the window, the slot and the sample of each label that
        is stamped more than 0.8 slots before the time of its slot or more than 0.7 slots after it. A slot here is
        one period long and at most as long as the window. The plan leaves a far label out of its warning when every
        other stream on a clock holds a sample with the time stamp of the label at the place of its slot
        (:func:`neural_mi.data.plan._labels_off_clock`, :meth:`stamps_held`).

        Under ``reading_method='timestamps'`` a window holds every label that is stamped inside it, in the slot
        that its stamp falls in (:func:`neural_mi.data.grid.stamped_samples`). A slot can hold several labels.

        With ``by_slot`` each label stays in its slot. The labels of one slot then lie along the last axis. Without
        it a window lists its labels in time order."""
        n_windows, n_channels = self.window_manager.n_windows, self.data_orig.shape[1]
        n_slots, starts = self.max_samples_per_window, np.asarray(self.window_manager.window_times, dtype=float)
        window_size = self.window_manager.window_size
        if self.reading_method == 'clock':
            window, slot, sample = slotted_samples(self.timestamps, starts, n_slots, self.period, self._stretch,
                                                   self.clock, window_size=window_size)
        else:
            window, slot, sample = stamped_samples(self.timestamps, starts, n_slots, self.period,
                                                   window_size=window_size)
        # The entries come window by window and slot by slot, so each run of one slot of one window fills a slot.
        key = window * n_slots + slot
        self.far_labels, self._held = None, None
        if self.reading_method == 'clock':
            away = (self.timestamps[sample] - (starts[window] + slot * self.period)) / min(self.period, window_size)
            far = (away < -FAR_BEFORE_SLOT) | (away > FAR_AFTER_SLOT)
            self.far_labels, self._held = (window[far], slot[far], sample[far]), (key, sample)
        run = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else np.zeros(0, dtype=np.int64)
        filled = np.bincount(window[run], minlength=n_windows)
        if by_slot:
            depth = np.arange(len(key)) - np.repeat(run, np.diff(np.r_[run, len(key)]))
            labels = np.full((n_windows, n_channels, n_slots, int(depth.max()) + 1 if len(depth) else 1), -1,
                             dtype=np.int64)
            labels[window, :, slot, depth] = self.data_orig[sample]
        else:
            counts = np.bincount(window, minlength=n_windows)
            place = np.arange(len(window)) - (np.cumsum(counts) - counts)[window]
            labels = np.full((n_windows, n_channels, int(counts.max()) if n_windows else 0), -1, dtype=np.int64)
            labels[window, :, place] = self.data_orig[sample]
        return labels, filled

    def stamps_held(self, window: np.ndarray, place: np.ndarray) -> Optional[np.ndarray]:
        """The time stamp of the label that each of the windows ``window`` holds in its slot ``place``, and NaN
        where that slot is empty. ``None`` for a stream that is read at its time stamps, because a slot of such a
        stream can hold several labels."""
        held = getattr(self, '_held', None)
        if self.reading_method != 'clock' or held is None:
            return None
        key, sample = held
        asked = np.asarray(window, dtype=np.int64) * self.max_samples_per_window + np.asarray(place, dtype=np.int64)
        if not len(key):
            return np.full(len(asked), np.nan)
        at = np.clip(np.searchsorted(key, asked), 0, len(key) - 1)
        return np.where(key[at] == asked, self.timestamps[sample[at]], np.nan)

    def validate_window_coverage(self):
        """Check which windows have sufficient data coverage."""
        if self.window_manager is None:
            return None
        return self.filled_slots >= self.min_labels()

    def min_labels(self) -> int:
        """The fewest slots with a label that keep a window: the next whole number that honours
        ``min_coverage_fraction`` of the slots of a window (:func:`neural_mi.data.grid.whole_at_least`), one at
        least."""
        return max(1, whole_at_least(self.min_coverage_fraction * self.max_samples_per_window))
