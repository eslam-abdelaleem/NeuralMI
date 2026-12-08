# neural_mi/training/split.py
"""How the rows of a task are split into training and held-out rows, and which rows are evaluated.

Every function draws from the generator that it is given: the trainer's own generator (``Trainer._rng``), or a
generator of a caller that trains no network, such as the fits of ``mode='dimensionality'``
(neural_mi/analysis/dimensionality.py). The same generator therefore gives the same split everywhere.
"""
import warnings
from typing import List, Optional, Tuple

import numpy as np

from neural_mi.data.rows import warn_if_blocked_split_leaks
from neural_mi.messages import logger, user_stacklevel

# How the trainer holds out rows (Split(mode=...)). 'blocked' holds out contiguous blocks of rows.
# 'random' holds out rows drawn at random.
SPLIT_MODES = ('blocked', 'random')


def held_out_rows(n_rows: int, train_fraction: float) -> int:
    """How many of ``n_rows`` a split holds out: what ``train_fraction`` leaves.

    Counted here once, for the random and the blocked split and for every check
    that reads the count. The small tolerance keeps a fraction such as 0.9 from
    losing a row to floating point (300 * 0.9 is 270, not 269.99...).
    """
    return int(n_rows) - int(np.floor(n_rows * train_fraction + 1e-9))


def rows_to_fill_a_batch(batch_size: int, train_fraction: float) -> int:
    """The fewest rows whose held-out part (:func:`held_out_rows`) fills one training batch: the line below
    which :func:`too_few_held_out` holds."""
    lo, hi = int(batch_size), int(np.ceil(batch_size / max(1.0 - train_fraction, 1e-6))) + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if held_out_rows(mid, train_fraction) >= batch_size:
            hi = mid
        else:
            lo = mid + 1
    return lo


def too_few_held_out(n_held_out: int, batch_size: int) -> bool:
    """Whether a held-out set is smaller than one training batch.

    The epoch at which the estimate is taken comes from the held-out curve,
    and so does the verdict on whether it is resolved. Its rows are each other's negatives, so its ceiling
    is ``log(n_held_out)``, below the ``log(batch_size)`` of the objective it
    follows, and its noise grows as the rows shrink. The rigorous ladder draws
    the same line for its chunks.
    """
    return 0 < n_held_out < batch_size


def _ranks(sample: np.ndarray) -> List[int]:
    """Return each element's rank (position in sorted order) within `sample`."""
    indices = sorted(range(len(sample)), key=lambda i: sample[i])
    return sorted(indices, key=lambda i: indices[i])


def _sample_with_minimum_distance(n: int, k: int, d: int, rng=np.random) -> np.ndarray:
    """Sample k block start positions in [0, n) with pairwise distance >= d, drawn from rng.

    Draws k values from a compressed range of size n - (k-1)*(d-1), then
    spreads them out by each value's rank so consecutive picks are always
    at least d apart. This is what keeps the blocked test-split's blocks
    from overlapping or sitting adjacent to each other.
    """
    sample = rng.choice(n - (k - 1) * (d - 1), k, replace=False)
    return np.array([s + (d - 1) * r for s, r in zip(sample, _ranks(sample))])


def create_random_split(n: int, frac: float, rng=np.random) -> Tuple[np.ndarray, np.ndarray]:
    """The training and the held-out rows of ``n`` rows, held out at random: ``frac`` of the rows train
    (:func:`held_out_rows`)."""
    indices = rng.permutation(n)
    n_train = n - held_out_rows(n, frac)
    return indices[:n_train], indices[n_train:]


def create_blocked_split(n: int, frac: float, k: int, rng=np.random, gap_fraction: float = 0.0,
                         span: Optional[float] = None, step: Optional[float] = None,
                         leak_check_label: str = "") -> Tuple[np.ndarray, np.ndarray]:
    """The training and the held-out rows of ``n`` rows, held out in ``k`` contiguous blocks at random places.

    ``gap_fraction`` of a block is left out on each side of every block, so that the training rows next to a
    block share no sample with it. ``span`` and ``step`` are the geometry of the rows, with which the split
    warns when the gap is shorter than a row (:func:`neural_mi.data.rows.warn_if_blocked_split_leaks`).
    """
    n_test = held_out_rows(n, frac)
    if n_test == 0:
        return np.arange(n), np.array([])
    if n_test < k:
        k = n_test
    block, rem = divmod(n_test, k) if k > 0 else (0, 0)
    if n - block < k:
        warnings.warn(
            "Blocked split parameters produced an invalid configuration. "
            "Falling back to random split. Consider reducing n_test_blocks or "
            "increasing your dataset size.",
            UserWarning, stacklevel=user_stacklevel()
        )
        indices = rng.permutation(n)
        return indices[n_test:], indices[:n_test]
    starts = _sample_with_minimum_distance(n - block, k, block + 1, rng)
    test_idx = np.concatenate([
        np.arange(s, s + block + (1 if i < rem else 0))
        for i, s in enumerate(starts)
    ])

    gap_size = int(round(gap_fraction * block)) if block > 0 else 0
    if span is not None and step is not None:
        warn_if_blocked_split_leaks(gap_size, block, step, span, gap_fraction,
                                    path_label=leak_check_label)
    if gap_size > 0:
        gap_idx = set()
        for i, s in enumerate(starts):
            blk_len = block + (1 if i < rem else 0)
            # Buffer before and after each test block
            for g in range(1, gap_size + 1):
                if s - g >= 0:
                    gap_idx.add(s - g)
                if s + blk_len + g - 1 < n:
                    gap_idx.add(s + blk_len + g - 1)
        excluded = np.array(sorted(gap_idx), dtype=int)
        train_idx = np.setdiff1d(np.arange(n), np.union1d(test_idx, excluded))
        logger.debug(
            f"Blocked split gap: excluded {len(excluded)} samples "
            f"({gap_size} samples per block boundary) from training set."
        )
    else:
        train_idx = np.setdiff1d(np.arange(n), test_idx)

    return train_idx, test_idx


def select_eval_indices(idx: np.ndarray, target_size: int, contiguous: bool, rng=np.random) -> np.ndarray:
    """Select a fixed, representative subset of ``idx`` for evaluation:
    the training rows behind the reported estimate and the per-epoch
    training curve (``eval_train``), or the held-out rows scored every epoch.

    ``contiguous`` takes one contiguous stretch per segment of ``idx``
    instead of random rows: for a blocked split, like the split itself, and
    always for rows in time order, whose neighbours share samples. Under a
    random split of rows in no order a plain random subsample is fine.

    Each segment of ``idx`` (what :func:`create_blocked_split` leaves between
    its test blocks and gaps) gets one contiguous sub-chunk, sized in
    proportion to the segment's length, so the evaluated rows cover every
    part of the recording instead of sampling from one segment only. On a
    non-stationary recording one segment would otherwise bias the
    evaluated MI, the reasoning behind the contiguous chunks of
    `analysis/ladder.py`.
    """
    if target_size >= len(idx):
        return idx.copy()
    if not contiguous:
        return rng.choice(idx, target_size, replace=False)

    sorted_idx = np.sort(idx)
    breaks = np.where(np.diff(sorted_idx) > 1)[0]
    seg_starts = np.concatenate([[0], breaks + 1])
    seg_ends = np.concatenate([breaks + 1, [len(sorted_idx)]])  # exclusive
    seg_lens = seg_ends - seg_starts

    raw_alloc = seg_lens / seg_lens.sum() * target_size
    alloc = np.floor(raw_alloc).astype(int)
    remainder = target_size - int(alloc.sum())
    if remainder > 0:
        # Give the extra samples to the segments with the largest
        # fractional remainder first, so the total matches target_size
        # exactly without a per-segment allocation bias.
        order = np.argsort(-(raw_alloc - alloc))
        for i in order[:remainder]:
            alloc[i] += 1
    alloc = np.minimum(alloc, seg_lens)

    chosen = []
    for start, end, n_take in zip(seg_starts, seg_ends, alloc):
        if n_take <= 0:
            continue
        seg = sorted_idx[start:end]
        if n_take >= len(seg):
            chosen.append(seg)
            continue
        # A random contiguous window within the segment (not always its
        # own start), so repeated runs don't all sample the same edge.
        offset = rng.randint(0, len(seg) - n_take + 1)
        chosen.append(seg[offset:offset + n_take])
    return np.concatenate(chosen) if chosen else np.array([], dtype=idx.dtype)
