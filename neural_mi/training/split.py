# neural_mi/training/split.py
"""How the rows of a task are split into training and held-out rows, and which rows are evaluated.

A function that draws takes the generator ``rng``: the trainer's own generator (``Trainer._rng``), or a
generator of a caller that trains no network, such as the fits of ``dimensionality()``
(neural_mi/analysis/dimensionality.py). The same generator therefore gives the same split everywhere. A function
that is called without one draws from NumPy's global state.
"""
import warnings
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from neural_mi.data.arrays import as_array
from neural_mi.data.grid import ROUNDING
from neural_mi.data.rows import RowGeometry
from neural_mi.defaults import default_of, setting
from neural_mi.exceptions import InsufficientDataError
from neural_mi.messages import logger, user_stacklevel
from neural_mi.places import setting_place


# How the trainer holds out rows (Split(split_method=...)). 'blocked' holds out contiguous blocks of rows.
# 'random' holds out rows drawn at random.
SPLIT_MODES = ('blocked', 'random')


def held_out_rows(n_rows: int, train_fraction: float) -> int:
    """How many of ``n_rows`` a split holds out: what ``train_fraction`` leaves.

    Counted here once, for the random and the blocked split and for every check
    that reads the count. The small tolerance keeps a fraction such as 0.9 from
    losing a row to floating point (300 * 0.9 is 270, not 269.99...).
    """
    return int(n_rows) - int(np.floor(n_rows * train_fraction + ROUNDING))


def block_layout(n_rows: int, train_fraction: float, n_test_blocks: int,
                 split_gap_fraction: float) -> Tuple[int, int, int, int]:
    """How a blocked split lays out its held-out rows: their count, the number of blocks, the rows of a block and
    the rows of the gap on each side of a block. A block that would hold no row is no block, so the blocks are at
    most the held-out rows. The gap is ``split_gap_fraction`` of a block, rounded to the nearest whole number of rows
    and to the even number at a half."""
    n_test = held_out_rows(n_rows, train_fraction)
    k = min(int(n_test_blocks), n_test) if n_test else 0
    block = n_test // k if k else 0
    return n_test, k, block, int(round(split_gap_fraction * block)) if block else 0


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
    and so does the verdict on whether it is resolved. Its rows are each other's negatives, so its InfoNCE ceiling
    is ``log(n_held_out)``, below the ``log(batch_size)`` of the objective it
    follows, and its noise grows as the rows shrink. The rigorous ladder draws
    the same line for its chunks.
    """
    return 0 < n_held_out < batch_size


def blocks_have_room(n_rows: int, n_test: int, k: int) -> bool:
    """Whether ``k`` held-out blocks with ``n_test`` of the ``n_rows`` rows have room in the rows. At least one row that
    is not held out lies between two blocks, so the blocks need ``k - 1`` such rows."""
    return n_rows - n_test >= k - 1


def _block_starts(n_open: int, sizes: np.ndarray, rng=np.random) -> np.ndarray:
    """The first rows of held-out blocks of ``sizes`` rows at random places among ``n_open`` rows that are not held out.

    Each block gets the number of these rows that lie before it, from 0 to ``n_open``. No two blocks get the same
    number, so at least one row that is not held out lies between two blocks. A block can start at the first row of the
    data and can end at the last one.
    """
    before = rng.choice(n_open + 1, len(sizes), replace=False)
    order = np.argsort(before)
    starts = np.array(before)
    starts[order] += np.concatenate([[0], np.cumsum(sizes[order])[:-1]])
    return starts


def create_random_split(n: int, train_fraction: float, rng=np.random) -> Tuple[np.ndarray, np.ndarray]:
    """The training and the held-out rows of ``n`` rows, held out at random: ``train_fraction`` of the rows train
    (:func:`held_out_rows`)."""
    indices = rng.permutation(n)
    n_train = n - held_out_rows(n, train_fraction)
    return indices[:n_train], indices[n_train:]


def create_blocked_split(n: int, train_fraction: float, n_test_blocks: int, rng=np.random,
                         split_gap_fraction: float = default_of('split_gap_fraction'),
                         span: Optional[float] = None, step: Optional[float] = None, shift: float = 0.0,
                         warn_below: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The training and the held-out rows of ``n`` rows, held out in ``n_test_blocks`` contiguous blocks at random
    places. Every row can be held out, and no two blocks touch (:func:`_block_starts`).

    ``split_gap_fraction`` of a block is left out on each side of every block, so that the training rows next to a
    block share no sample with it. ``span`` and ``step`` are the geometry of the rows, and ``shift`` is the largest
    distance by which a training row moves at an epoch. With them the split warns when a training row can share samples
    with a held-out row (:func:`warn_if_blocked_split_leaks`). When the blocks have no room in the rows
    (:func:`blocks_have_room`), the split warns and is the one of :func:`create_random_split`, with the leak check
    of a random split (:func:`warn_if_random_split_leaks`). The split says in a line of the log how many rows the gaps
    leave out. It warns instead when the network trains on a smaller share of the rows that are not held out than
    ``warn_below`` (``Evaluation(warn_retained_window_fraction_below=...)``).
    """
    n_test, k, block, gap_size = block_layout(n, train_fraction, n_test_blocks, split_gap_fraction)
    if n_test == 0:
        return np.arange(n), np.array([])
    # Every row is held out, so no block needs a place. The caller refuses a split without a training row
    # (:func:`check_training_rows`).
    if n_test == n:
        return np.array([], dtype=int), np.arange(n)
    if not blocks_have_room(n, n_test, k):
        warnings.warn(
            "Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits "
            "the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.",
            UserWarning, stacklevel=user_stacklevel()
        )
        if span is not None and step is not None:
            warn_if_random_split_leaks(RowGeometry(step, span), shift, asked=False)
        return create_random_split(n, train_fraction, rng)
    # The held-out rows do not always divide evenly among the blocks. The first blocks are then one row longer.
    sizes = block + (np.arange(k) < n_test - k * block)
    starts = _block_starts(n - n_test, sizes, rng)
    test_idx = np.concatenate([np.arange(start, start + size) for start, size in zip(starts, sizes)])

    if span is not None and step is not None:
        warn_if_blocked_split_leaks(gap_size, block, step, span, split_gap_fraction, shift)
    if gap_size > 0:
        gap_idx = set()
        for s, blk_len in zip(starts, sizes):
            # Buffer before and after each test block
            for g in range(1, gap_size + 1):
                if s - g >= 0:
                    gap_idx.add(s - g)
                if s + blk_len + g - 1 < n:
                    gap_idx.add(s + blk_len + g - 1)
        excluded = np.array(sorted(gap_idx), dtype=int)
        train_idx = np.setdiff1d(np.arange(n), np.union1d(test_idx, excluded))
        # The call says how many rows the gaps leave out of the training. A gap can reach into another held-out block,
        # so the count is of the rows that are neither held out nor trained on.
        left_out, open_rows = n - len(test_idx) - len(train_idx), n - len(test_idx)
        if warn_below is not None and open_rows and len(train_idx) < warn_below * open_rows:
            warnings.warn(f"The network trains on {len(train_idx)} of the {open_rows} rows that are not held out "
                          f"({len(train_idx) / open_rows:.0%}), below Evaluation(warn_retained_window_fraction_below="
                          f"{warn_below:g}). The gaps of the blocked split leave out {left_out} of the {n} rows, "
                          f"{gap_size} on each side of every held-out block. A smaller Split(split_gap_fraction=...) "
                          f"than {split_gap_fraction:g} leaves more rows to train on.", UserWarning,
                          stacklevel=user_stacklevel())
        else:
            logger.info(f"The gaps of the blocked split leave out {left_out} of the {n} rows, {gap_size} on each side of "
                        f"every held-out block. The network trains on {len(train_idx)} rows.")
    else:
        train_idx = np.setdiff1d(np.arange(n), test_idx)
    if len(train_idx) == 0:
        raise ValueError(
            f"Split(split_gap_fraction={split_gap_fraction:g}) leaves a gap of {gap_size} rows on each side of each of "
            f"the {k} held-out blocks of {block} rows. The gaps and the blocks cover all {n} rows, so no row is left "
            f"to train on. A smaller Split(split_gap_fraction=...) leaves training rows."
        )

    return train_idx, test_idx


def check_training_rows(n_training: int, n_rows: int, train_fraction: float, note: str = '') -> None:
    """Refuse a split of ``n_rows`` rows that leaves no row to train on, because ``train_fraction`` of them is less
    than one row (:func:`held_out_rows`). ``note`` is a sentence of the call on its rows, added at the end."""
    if n_training == 0:
        advice = "More data leaves" if n_rows == 1 else "A larger Split(train_fraction=...) or more data leaves"
        raise InsufficientDataError(
            f"Split(train_fraction={train_fraction:g}) of {n_rows} {'row' if n_rows == 1 else 'rows'} is less than one "
            f"row, so no row is left to train on. {advice} training rows.{note}")


def _shown(values: np.ndarray) -> str:
    """The indices of a message as a list of Python, the first three and the last two of a longer list."""
    items = [value.item() if isinstance(value, np.generic) else value for value in values]
    if len(items) <= 8:
        return repr(items)
    return f"[{', '.join(repr(item) for item in items[:3])}, ..., {', '.join(repr(item) for item in items[-2:])}]"


def index_array(indices) -> np.ndarray:
    """Custom split indices as an array. Lists of different lengths form no array of numbers, so they become an array of
    objects. :func:`check_custom_indices` refuses it."""
    try:
        return as_array(indices)
    except ValueError:
        return np.array(indices, dtype=object)


def check_custom_indices(train_indices, test_indices, n_rows: int) -> Tuple[np.ndarray, np.ndarray]:
    """The custom split indices as two arrays of whole numbers. The function refuses indices that hold no row or that
    address no row of the ``n_rows`` rows of a task. It warns when the two sets share rows, because the held-out MI
    then reads rows that the network trained on."""
    sets = {}
    for name, indices in (('train_indices', train_indices), ('test_indices', test_indices)):
        given = index_array(indices)
        values = given.ravel()
        # An array of objects gets the type of its values, so that whole numbers among them count as such.
        values = np.array(values.tolist()) if values.dtype == object and all(map(np.isscalar, values)) else values
        whole = given.ndim > 0 and np.issubdtype(values.dtype, np.integer)
        if values.size == 0 or not whole or values.min() < 0 or values.max() >= n_rows:
            need = ("The network needs rows to train on." if name == 'train_indices' else
                    "The call needs held-out rows to evaluate the network on.")
            raise ValueError(f"{setting_place(name)} must be a list of one or more indices of the {n_rows} rows, from "
                             f"0 to {n_rows - 1}. It is {_shown(given.ravel()) if given.ndim else repr(given.item())}."
                             + (f" {need}" if values.size == 0 else ''))
        sets[name] = values.astype(np.int64)
    shared = np.intersect1d(sets['train_indices'], sets['test_indices'])
    if shared.size:
        warnings.warn(
            f"Split(train_indices=...) and Split(test_indices=...) share {shared.size} row"
            f"{'' if shared.size == 1 else 's'}. The held-out MI of the network then reads rows that it trained on.",
            UserWarning, stacklevel=user_stacklevel())
    return sets['train_indices'], sets['test_indices']


def select_eval_indices(idx: np.ndarray, target_size: int, contiguous: bool, rng=np.random) -> np.ndarray:
    """Select a fixed, representative subset of ``idx`` for evaluation:
    the training rows behind the reported estimate and the per-epoch
    training curve (``track_train_mi``), or the held-out rows scored every epoch.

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

    # The share of a segment is seldom a whole number of rows. The shares are therefore added up along the recording
    # and rounded down there, so that every stretch of the recording gets its share within one row, also where most
    # segments have a share of less than one row.
    alloc = np.diff(np.cumsum(seg_lens) * target_size // len(sorted_idx), prepend=0)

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


def subset_rows(value, pool: int, true_rows: int) -> int:
    """How many of ``pool`` rows a setting of the form of ``track_train_mi`` and ``track_embeddings`` asks for. False, None
    and 0 ask for none, True for ``true_rows``, 'full' and 1.0 for every row, a float in (0, 1) for that share (at
    least 2), and an int of 1 or more for that many, never more than the pool. A call checks the value before any
    work against the entry of its setting (``validation.check_values``)."""
    if value is False or value is None or (not isinstance(value, str) and value == 0):
        return 0
    # True must be tested before the numbers: True == 1.0, and isinstance(True, int) holds.
    if value is True:
        return min(true_rows, pool)
    if value == 'full' or (isinstance(value, float) and value == 1.0):
        return pool
    if isinstance(value, float):
        return max(2, min(int(pool * value), pool))
    return min(value, pool)


def blocks_of(n_rows: int, max_rows: int) -> Tuple[int, int]:
    """The number of blocks of at most ``max_rows`` rows in which ``n_rows`` rows are evaluated, and the rows of the
    largest block."""
    n_blocks = -(-n_rows // max_rows)
    return n_blocks, -(-n_rows // n_blocks)


def n_training_batches(n_rows: int, batch_size: int) -> int:
    """The number of batches of one epoch over ``n_rows`` training rows. A last row that would be a batch of its own
    joins the batch before it. In a batch of one row an estimator has no negative to score and a batch norm has no
    spread to measure."""
    return max(1, -(-(n_rows - 1) // batch_size))


def training_batches(order, batch_size: int) -> list:
    """The rows ``order`` of one epoch in its batches (:func:`n_training_batches`). The last batch has the rows that are
    left, and every other batch has ``batch_size`` rows."""
    last = (n_training_batches(len(order), batch_size) - 1) * batch_size
    return [order[start:start + batch_size] for start in range(0, last, batch_size)] + [order[last:]]


def blocks_note(n_rows: int, max_rows: int) -> str:
    """The sentences of the log about an evaluation of ``n_rows`` rows in blocks of at most ``max_rows`` rows."""
    _, per_block = blocks_of(n_rows, max_rows)
    return (f"A single evaluation is limited to Evaluation(max_eval_rows={max_rows}). Each block uses its own rows "
            f"as negatives, so the InfoNCE ceiling is log({per_block}) and the precision is that of all {n_rows} "
            f"rows.")


def split_rows(n_rows: int, settings: Mapping[str, Any], rows=None, shifter=None,
               rng=np.random) -> Tuple[np.ndarray, np.ndarray]:
    """The training and the held-out rows of the ``n_rows`` rows of a task, as its settings ask.

    ``train_indices`` and ``test_indices`` give the split when both are set. Otherwise ``split_method`` chooses
    :func:`create_random_split` or :func:`create_blocked_split`. ``rows`` is the geometry of the rows
    (:func:`neural_mi.data.rows.row_geometry`), or None for rows without one. With it the split warns when a
    training row and a held-out row share samples. ``shifter`` moves the training rows between epochs when
    ``use_random_window_offset`` is on, so that a training row then reaches further by up to the largest shift that
    the shifter draws. The warning of each split reads this reach.
    """
    train_indices, test_indices = settings.get('train_indices'), settings.get('test_indices')
    if train_indices is not None and test_indices is not None:
        return check_custom_indices(train_indices, test_indices, n_rows)
    train_fraction = setting(settings, 'train_fraction')
    shift = shifter.largest_shift if shifter is not None and setting(settings, 'use_random_window_offset') else 0.0
    if setting(settings, 'split_method') == 'random':
        if rows is not None:
            warn_if_random_split_leaks(rows, shift)
        return create_random_split(n_rows, train_fraction, rng)
    leak = {}
    if rows is not None:
        # The rows' geometry is recorded where they were built: a processor
        # (the engine, or the task for windowing done there), an offset builder
        # of a named quantity, transfer entropy (neural_mi/data/rows.py).
        # The step is in the rows' own unit, seconds or samples.
        leak = {'span': rows.span, 'step': rows.step, 'shift': shift}
    return create_blocked_split(n_rows, train_fraction, setting(settings, 'n_test_blocks'), rng,
                                split_gap_fraction=setting(settings, 'split_gap_fraction'),
                                warn_below=setting(settings, 'warn_retained_window_fraction_below'), **leak)


def _warn_one_row(place: str, value: str) -> None:
    """Warn that the setting at ``place`` evaluates ``value`` on one training row."""
    warnings.warn(f"{place} evaluates {value} on one training row. Every estimator compares a row with other rows, so "
                  f"{value} then says nothing about the data. Pass 2 rows or more.",
                  UserWarning, stacklevel=user_stacklevel())


def evaluated_rows(train_idx: np.ndarray, test_idx: np.ndarray, settings: Mapping[str, Any], rows=None,
                   rng=np.random) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """The rows that the trainer evaluates, drawn once right after the split, so that every epoch scores the same
    rows.

    Returns three sets of rows. The held-out rows are scored at every epoch (``test_eval_rows``). The training rows
    are behind the reported estimate (``train_eval_rows``). The rows of the training curve (``track_train_mi``) are
    None when the run keeps no training curve. ``max_eval_rows`` bounds the first two sets when their setting is
    None. Each set follows the split (:func:`select_eval_indices`): one contiguous stretch per segment for a blocked
    split and for rows in time order (``rows`` is their geometry), random rows for a random split of rows in no order.
    """
    max_eval_rows = setting(settings, 'max_eval_rows')
    test_eval_rows = setting(settings, 'test_eval_rows')
    train_eval_rows = setting(settings, 'train_eval_rows')
    contiguous = rows is not None or setting(settings, 'split_method') != 'random'

    if test_eval_rows == 'full':
        test_eval_rows = len(test_idx)
    if test_eval_rows is not None and test_eval_rows > len(test_idx):
        warnings.warn(
            f"Evaluation(test_eval_rows={test_eval_rows}) exceeds the {len(test_idx)} held-out rows, so the "
            f"evaluation reads {len(test_idx)}.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    n_test = min(test_eval_rows or max_eval_rows, len(test_idx))
    test_rows = select_eval_indices(test_idx, n_test, contiguous, rng)
    if n_test > max_eval_rows:
        n_blocks, per_block = blocks_of(n_test, max_eval_rows)
        logger.info(
            f"The held-out MI is evaluated on all {n_test} rows in {n_blocks} blocks of at most "
            f"{per_block} rows at every epoch, averaged. {blocks_note(n_test, max_eval_rows)} "
            f"Every epoch costs {n_blocks} evaluations. Raise Evaluation(max_eval_rows=...) to evaluate in fewer, "
            f"larger blocks if memory allows."
        )

    # The training rows behind the estimate are deliberately NOT coupled to
    # len(test_idx): the reported train-side MI's ceiling is
    # log(n_train), and there is no statistical reason to let a small test
    # split (e.g. 10-20% of windows by default) needlessly shrink that
    # ceiling. Only max_eval_rows and the available training pool bound it.
    if train_eval_rows == 'full':
        train_eval_rows = len(train_idx)
    n_train = train_eval_rows or min(len(train_idx), max_eval_rows)
    if train_eval_rows is not None and train_eval_rows > len(train_idx):
        warnings.warn(
            f"Evaluation(train_eval_rows={train_eval_rows}) exceeds the {len(train_idx)} training rows, so the "
            f"evaluation reads {len(train_idx)}. The training MI may then be less stable than expected.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    if train_eval_rows == 1 < len(train_idx):
        _warn_one_row("Evaluation(train_eval_rows=1)", "the estimate")
    # Clamp to available training samples to avoid ValueError from np.random.choice
    n_train = min(n_train, len(train_idx))
    train_rows = select_eval_indices(train_idx, n_train, contiguous, rng)

    # The rows of the training curve (track_train_mi). 'full' or 1.0 is the whole training set, deliberately not
    # capped by max_eval_rows, so the curve can be read against the reported estimate instead of sitting
    # below it on a smaller set with a lower InfoNCE ceiling.
    n_curve = subset_rows(setting(settings, 'track_train_mi'), len(train_idx), min(len(train_idx), max_eval_rows))
    if n_curve == 1 < len(train_idx):
        _warn_one_row("Output(track_train_mi=1)", "the training curve")
    curve_rows = (select_eval_indices(train_idx, n_curve, contiguous, rng)
                  if n_curve > 0 and len(train_idx) > 0 else None)
    return test_rows, train_rows, curve_rows


# The unit of the step and the span of a row (neural_mi/data/rows.py): the unit of the window of a call, or a step of
# the grid of a quantity over time, which builds its rows by offset.
ROW_UNITS = "in the units of window_size or, for a quantity over time, in steps of its grid"


def _moved_reach(shift: float, reach: float) -> str:
    """The sentence of a warning of a split on training rows that move by up to ``shift`` each epoch and so reach
    ``reach``. It is empty for rows that stay in place."""
    return (f" A training row moves by up to {shift:.3g} each epoch, so it reaches {reach:.3g} from the start of its "
            f"place." if shift else "")


def warn_if_blocked_split_leaks(gap_size: int, block: int, step: float, span: float, split_gap_fraction: float,
                                shift: float = 0.0) -> bool:
    """Warn when a training row of a blocked split can share samples with a held-out row.

    ``gap_size`` is the count of rows that the caller leaves out on each side of a held-out block. ``step`` is
    the distance between the starts of consecutive rows and ``span`` the stretch that one row covers
    (:mod:`neural_mi.data.rows`). The nearest training row of a held-out row starts ``(gap_size + 1) * step``
    away from it, because the rows of the gap lie between the two. A training row that moves reaches further by up to
    ``shift``. When the separation is shorter than the reach of a row, a training row and a held-out row
    share samples although their indices do not. The gap that removes the overlap is a whole number of rows,
    one less than the rows that one reach takes in (:attr:`neural_mi.data.rows.RowGeometry.rows_per_span`). The
    warning asks for that gap as a fraction of the block, with six significant digits, so that the fraction
    gives that many rows.

    Returns True if a leak was detected (and a warning raised), else False.
    """
    reach = span + shift
    needed = RowGeometry(step, reach).rows_per_span - 1
    if gap_size >= needed:
        return False
    separation = (gap_size + 1) * step
    asked = np.format_float_positional(needed / block, precision=6, unique=False, fractional=False, trim='-')
    warnings.warn(
        f"Split(split_method='blocked') may let a training row and a held-out row share samples. Consecutive rows "
        f"start {step:.3g} apart and cover {span:.3g} each, {ROW_UNITS}.{_moved_reach(shift, reach)} With a gap of "
        f"{gap_size} rows around a held-out block, the nearest training row starts {separation:.3g} away from a "
        f"held-out row, so a training row and a held-out row can share up to {reach - separation:.3g}. Increase "
        f"Split(split_gap_fraction=...) to at least {asked} (currently {split_gap_fraction}) to eliminate this.",
        UserWarning, stacklevel=user_stacklevel()
    )
    return True


def warn_if_random_split_leaks(rows, shift: float = 0.0, asked: bool = True) -> bool:
    """Warn that a random split of rows that share samples leaves each held-out row among training rows
    that nearly copy it (``rows`` is a :class:`neural_mi.data.rows.RowGeometry`). ``asked`` says that the call set
    ``Split(split_method='random')``. Otherwise the split is the one of a blocked split whose blocks have no room,
    and the message names no setting of the call.

    Rows share samples when the reach of one row takes in the row after it. The rows are counted as
    :func:`warn_if_blocked_split_leaks` counts them, so a reach within a hundredth of a step above one step takes in
    no other row. A training row that moves reaches further by up to ``shift``, as in that function. It moves towards
    the rows after it, so it adds to the rows before a held-out row that share samples with that row and adds none
    after it.

    Whether the copies give the held-out rows away depends on the encoder. On the windows of tutorial 04,
    a recurrent encoder and a CNN that averages over positions gave estimates far above the exact value
    under a random split. The default MLP gave about the same estimate as under a blocked split.

    Returns True if the rows share samples (and a warning was raised), else False.
    """
    reach = rows.span + shift
    if not RowGeometry(rows.step, reach).overlapping:
        return False
    sharing = (RowGeometry(rows.step, reach).rows_per_span - 1) + (rows.rows_per_span - 1)
    if sharing == 1:
        shares, copies = "the row before it when that row is in training", "such a row as a copy"
    else:
        shares, copies = f"up to {sharing} rows around it, most of them in training", "those rows as copies"
    split = "Split(split_method='random')" if asked else "The random split of this call"
    other = (" Split(split_method='blocked') holds out contiguous blocks with a gap around each." if asked else "")
    warnings.warn(
        f"{split} draws the held-out rows from rows that share samples. Consecutive rows "
        f"start {rows.step:.3g} apart and cover {rows.span:.3g} each, {ROW_UNITS}.{_moved_reach(shift, reach)} A "
        f"held-out row therefore shares samples with {shares}. "
        f"An encoder that "
        f"responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that "
        f"averages over positions, treats {copies} of the held-out one. Its held-out curve "
        f"then follows the training rows and keeps rising as the network overfits, so the library "
        f"chooses a late epoch with a value that is too high. An encoder that weights each position "
        f"separately, such as the default MLP, is less exposed.{other}",
        UserWarning, stacklevel=user_stacklevel()
    )
    return True
