# neural_mi/analysis/permutation.py
"""Permutation nulls: rerun the producer of an analysis with X moved in time.

A trial shifts X, the source, once and runs the producer the observed call
ran. Y, and W where there is one, stay as they are (inside a quantity's row
plan, whose grid stays where it is), so every relation that
does not involve X (Y's own history in transfer entropy, the Y-W link in the
conditional quantities) survives into the null, and only X's alignment with
the rest is broken. The trial's repeats are averaged into one value per
``dataframe`` row, so the observed value and every null value are built the
same way, and each row gets its own null and its own ``p_value``.

Each pair of channels reads rows of its own, so the producer of the pairs moves
X itself (neural_mi/analysis/pairwise.py). The pairs of the channels of one
recording have no signal Y. A trial moves the first channel of each pair and
leaves the second in place.

Two shuffles are available through ``shuffle_method``:

``'circular'`` (default)
    X is shifted by one random offset along its time axis, wrapping at the
    end. Every window, sample or spike keeps its neighbours, so X's own
    structure is preserved. Offsets closer to zero than the share
    ``min_shift_fraction`` of the recording's length (in either direction) are
    excluded, since a near-zero shift would leave the dependence in place.
``'block'``
    X is cut into contiguous blocks as long as one row's span and the blocks
    are reordered. Structure within a block is kept; structure across blocks
    is not.
"""
import math
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from neural_mi.defaults import setting
from neural_mi.exceptions import InsufficientDataError
from neural_mi.analysis.assemble import aggregate
from neural_mi.analysis.grid import hashable
from neural_mi.data.processors.spikes import spike_population_extent, trains_until
from neural_mi.data.rows import PHASES_KEY, RowGeometry, row_geometry
from neural_mi.data.grid import same_number, sample_clock, samples_in, whole_at_least
from neural_mi.messages import logger, signal_name, user_stacklevel
from neural_mi.analysis.runner import run_tasks
from neural_mi.seeds import network_seed
from neural_mi.data.plan import RowPlan
from neural_mi.models.io import MODEL_LABELS


# ---------------------------------------------------------------------------
# Shuffles
# ---------------------------------------------------------------------------

def circular_room(length: int, min_shift_fraction: float) -> Tuple[int, int]:
    """The smallest and the largest whole shift that a circular shuffle of ``length`` samples draws: from the share
    ``min_shift_fraction`` of the samples to one minus it, at least 1 and at most ``length - 1``. The range is empty
    when the first is larger than the second."""
    least = whole_at_least(min_shift_fraction * length)
    return max(1, least), min(int(length) - 1, int(length) - least)


def tested_signals(pairs_of_one_signal: bool, pair: Optional[Tuple[int, int]] = None) -> Tuple[str, str]:
    """The words of a message for the signal that a trial moves and for the signal that stays in place beside it: X
    and Y, or the first and the second channel of each pair of one recording. ``pair`` names one pair of channels where
    the message is about that pair."""
    if pairs_of_one_signal:
        return f"the first channel of {'each pair' if pair is None else f'the pair {pair}'}", "the second"
    in_pair = '' if pair is None else f' in the pair {pair}'
    return signal_name('x') + in_pair, signal_name('y') + in_pair


def check_room(plan: RowPlan, settings: Dict[str, Any], shuffle_method: str, min_shift_fraction: float, moved: str,
               unit: str = 'samples', count: Optional[int] = None) -> None:
    """Refuse a shuffle that cannot move X. Every trial would then run the observed call again. A circular shuffle
    cannot when X leaves no whole shift between its two bounds (:func:`circular_room`). A spike population moves by a
    time. A time always lies between the bounds, so a spike population has room. A block shuffle cannot when one block
    contains the whole of X (:func:`_window_rows`). ``plan`` is the plan whose X a trial moves: the plan of the call, or
    the plan of a pair of a quantity that builds the rows of its pairs by offset. ``settings`` are the settings of the
    call. ``moved`` names in the messages the signal that a trial moves (:func:`tested_signals`). ``unit`` names what a
    trial moves of it: its samples, its windows where they stay at every epoch, or its rows in a quantity over time.
    ``count`` is the number of the windows that stay. Where the pairs of channels keep different windows, it is the
    number of the pair with the fewest."""
    stream = plan.streams['x']
    spikes = count is None and stream.processor == 'spike'
    if shuffle_method == 'block':
        _check_blocks(plan, settings, moved, unit, count, spikes)
        return
    if spikes:
        return
    n = len(stream.data) if count is None else count
    lo, hi = circular_room(n, min_shift_fraction)
    if hi >= lo:
        # Rows that a stride thins and that move each epoch are in the plan at every step (RowPlan(phases=...)).
        thinned = f" The estimate reads one in {plan.phases} of these {unit}." if plan.phases > 1 else ""
        logger.info(f"Permutation(min_shift_fraction={min_shift_fraction:g}) shifts the {n} {unit} of "
                    f"{moved} by {lo} to {hi} {unit}.{thinned}")
    if hi < lo:
        raise InsufficientDataError(
            f"Permutation(min_shift_fraction={min_shift_fraction:g}) leaves no circular shift of the {n} {unit} of "
            f"{moved}. A shift is drawn from {min_shift_fraction:g} to {1.0 - min_shift_fraction:g} of the "
            f"{unit}, here from {lo} to {hi} {unit}. No whole number of {unit} lies in that range. A smaller "
            f"Permutation(min_shift_fraction=...) leaves room for a shift.")


def _check_blocks(plan: RowPlan, settings: Dict[str, Any], moved: str, unit: str, count: Optional[int],
                  spikes: bool) -> None:
    """Refuse a block shuffle with one block, which has nothing to reorder (:func:`check_room`)."""
    stream = plan.streams['x']
    if spikes:
        t_start, t_end = spike_population_extent(stream.data, stream.params.get('duration'))
        window = stream.params['window_size']
        one = t_start is not None and _blocks_of_time(t_start, t_end, window) == 1
        blocks = f"A block is one window of {window:g} long" if one else ''
    else:
        n, rows = len(stream.data) if count is None else count, _window_rows(plan, settings)
        one = n <= rows
        blocks = f"A block is as long as one row, here {rows} {unit}, and {moved} has {n}" if one else ''
    if one:
        raise InsufficientDataError(
            f"Permutation(shuffle_method='block') cannot move {moved}. {blocks}, so there is one block and nothing to "
            f"reorder. Permutation(shuffle_method='circular') shifts the signal by a random offset. More data or a "
            f"shorter window gives more blocks.")


def _circular_offset(length: float, integer: bool, min_shift_fraction: float) -> float:
    """A random offset in ``[m, length - m]``, with ``m`` the share ``min_shift_fraction`` of `length`
    (``Permutation(min_shift_fraction=...)``): offsets closer to zero, in either direction, are excluded. A whole offset
    comes from :func:`circular_room`. The call checks the room before any work (:func:`check_room`)."""
    if integer:
        lo, hi = circular_room(int(length), min_shift_fraction)
        return int(np.random.randint(lo, hi + 1))
    return float(np.random.uniform(min_shift_fraction * length, (1.0 - min_shift_fraction) * length))


def _circular_shift_spike_population(spikes: list, t_start: float, t_end: float, min_shift_fraction: float) -> list:
    """Shift every neuron's spike train by one shared random offset, wrapping
    at the recording boundary.

    One shared offset keeps the population's own cross-neuron structure, such
    as synchrony, and breaks only its alignment with the other streams.
    """
    duration = t_end - t_start
    delta = _circular_offset(duration, integer=False, min_shift_fraction=min_shift_fraction)
    shifted = []
    for st in spikes:
        st = np.asarray(st, dtype=float)
        if st.size == 0:
            shifted.append(st.copy())
            continue
        new_st = t_start + np.mod((st - t_start) + delta, duration)
        shifted.append(np.sort(new_st))
    return shifted


def _blocks_of_time(t_start: float, t_end: float, block_size: float) -> int:
    """How many blocks a block shuffle cuts a spike population into: blocks of one length, close to ``block_size``."""
    return max(1, int(round((t_end - t_start) / block_size)))


def _block_shuffle_spike_population(spikes: list, t_start: float, t_end: float,
                                    block_size: float) -> list:
    """Cut the recording into contiguous blocks of `block_size` and reorder them (:func:`_blocks_of_time`).

    Every spike keeps its position within its block. The blocks are
    reassembled into a spike list of the same duration, so the result goes
    through the same raw pipeline as the unshuffled data.
    """
    n_blocks = _blocks_of_time(t_start, t_end, block_size)
    edges = np.linspace(t_start, t_end, n_blocks + 1)
    order = np.random.permutation(n_blocks)
    shifted = []
    for st in spikes:
        st = np.asarray(st, dtype=float)
        pieces = []
        cursor = t_start
        for b in order:
            lo, hi = edges[b], edges[b + 1]
            # Half-open blocks, except the recording's last one, which is
            # closed so that a spike exactly at t_end is kept.
            in_block = (st >= lo) & (st < hi if b < n_blocks - 1 else st <= hi)
            pieces.append(st[in_block] - lo + cursor)
            cursor += (hi - lo)
        shifted.append(np.sort(np.concatenate(pieces)) if pieces else np.array([]))
    return shifted


def _window_rows(plan: RowPlan, settings: Dict[str, Any]) -> int:
    """How many rows of X one block of a block shuffle holds: the rows that one row's span takes in.

    Rows in time order carry their geometry (:mod:`neural_mi.data.rows`). A block
    is as many of them as one row covers, so a block keeps whole the rows that
    share samples. Rows not known to be in time order move one at a time. The
    geometry and the phases of rows built already come from the plan. A raw
    stream that its processor windows moves in blocks of one window
    (:func:`_stream_window_rows`).
    """
    stream = plan.streams['x']
    if stream.processor is not None:
        return _stream_window_rows(stream)
    rows = plan.geometry() or row_geometry(settings)
    if rows is None:
        return 1
    # Rows built at every step for shifting are one step apart, not one row step.
    phases = plan.phases if plan.phases > 1 else int(settings.get(PHASES_KEY) or 1)
    return RowGeometry(rows.step / phases, rows.span).rows_per_span


def _stream_window_rows(stream) -> int:
    """The samples of one window of a raw stream that its processor windows: its ``window_size`` converted to
    samples with the stream's sample rate or clock (:class:`neural_mi.data.plan.Stream`)."""
    # The period of a stream is measured once (data.grid.sample_clock).
    period = sample_clock(len(stream.data) if stream.time is None else len(stream.time), stream.time,
                          stream.params.get('sample_rate'))[1]
    return samples_in(float(stream.params['window_size']), period)


def _roll_rows(x: Any, offset: int) -> Any:
    if torch.is_tensor(x):
        return torch.roll(x, shifts=offset, dims=0)
    return np.roll(x, offset, axis=0)


def _reorder_rows(x: Any, order: np.ndarray) -> Any:
    if torch.is_tensor(x):
        return x[torch.as_tensor(order)]
    return x[order]


def shift_x(plan: RowPlan, settings: Dict[str, Any], shuffle_method: str, *, min_shift_fraction: float) -> RowPlan:
    """A plan with X shifted once, drawn from numpy's global generator. The plan is the plan of the call, or the plan
    of one pair of a quantity that builds the rows of its pairs by offset (:func:`_trial`).

    See the module docstring for the two shuffles. A spike population is moved in time. Any other X is moved along
    its first (time or sample) axis. The processor of X in the plan says which of the two X is.
    """
    # X moves inside the quantity's plan. The grid of the plan stays where it is, so every term of the trial reads
    # the same rows as every other.
    stream = plan.streams['x']
    return plan.replace('x', _move_stream(stream.data, stream.params if stream.processor is not None else {},
                                          shuffle_method, min_shift_fraction, lambda: _window_rows(plan, settings),
                                          spikes=stream.processor == 'spike'))


def _move_stream(data: Any, settings: Dict[str, Any], shuffle_method: str, min_shift_fraction: float,
                 block_rows, spikes: bool) -> Any:
    """The data of one stream moved: a spike population in time, anything else along its first (time or
    sample) axis. ``settings`` are the settings of the record of the stream, as its processor reads them, or empty
    for a stream without one. ``block_rows`` gives the rows of one block of a block shuffle. ``spikes`` says that
    the stream is a spike population, as the plan of the call reads it."""
    if spikes:
        t_start, t_end = spike_population_extent(data, settings.get('duration'))
        if t_start is None:
            # A population without a spike has nothing to move.
            return data
        data = trains_until(data, t_end)
        if shuffle_method == 'block':
            return _block_shuffle_spike_population(data, t_start, t_end, settings['window_size'])
        return _circular_shift_spike_population(data, t_start, t_end, min_shift_fraction)
    n = len(data)
    if shuffle_method == 'block':
        rows = block_rows()
        starts = np.arange(0, n, rows)
        order = np.concatenate([np.arange(s, min(s + rows, n))
                                for s in starts[np.random.permutation(len(starts))]])
        return _reorder_rows(data, order)
    return _roll_rows(data, _circular_offset(n, integer=True, min_shift_fraction=min_shift_fraction))


# ---------------------------------------------------------------------------
# One trial
# ---------------------------------------------------------------------------

# A producer that moves X itself in a permutation trial says so under the first key of its ctx. The trial gives it the
# move under the second one (:func:`_trial`). The producer of the pairs of channels does so, because each pair reads
# rows of its own (neural_mi/analysis/pairwise.py).
MOVES_X_KEY = 'moves_x'
TRIAL_KEY = 'trial'


def row_values(produced: Dict[str, Any]) -> Dict[tuple, Tuple[float, float]]:
    """A producer's repeats summarised into one ``(mi, estimate_raw)`` per ``dataframe`` row, by ``aggregate`` as
    the observed call's rows are. ``estimate_raw`` is the mean of the repeats' measured values where they carry
    one, and of a single network's training-side value otherwise."""
    keys = ['config_id', *produced['axis_keys']]
    runs = pd.DataFrame(produced['rows'])
    frame = aggregate(runs, [k for k in keys if k in runs.columns], mean_cols=['train_mi_raw'],
                      signed=produced['signed'])
    return {tuple(hashable(row.get(k)) for k in keys):
            (row['estimate_mean'], row.get('estimate_raw_mean', row.get('train_mi_raw_mean', row['estimate_mean'])))
            for row in frame.to_dict(orient='records')}


def _as_the_null_counts(produced: Dict[str, Any]) -> Dict[str, Any]:
    """What a producer gives for a trial, as the null counts it. A correction without a value of gamma left has no
    value (:func:`neural_mi.analysis.ladder.fit_ladder`), because too few chunks resolved a dependence. A trial moves
    X so that there is none. A row whose repeats all ended in this way therefore found nothing and counts as 0, as a
    network that found nothing does. Beside a repeat with a value, such a repeat is left out, as in the observed
    call."""
    def key(row):
        return tuple(hashable(row.get(k)) for k in ('config_id', *produced['axis_keys']))
    found = {key(row) for row in produced['rows']
             if row.get('n_chunks_used', True) or not math.isnan(row['estimate'])}
    return {**produced, 'rows': [row if key(row) in found else {**row, 'estimate': 0.0, 'estimate_raw': 0.0}
                                 for row in produced['rows']]}


def moved_by_trial(plan: RowPlan, settings: Dict[str, Any], trial: Tuple[int, str, float]) -> RowPlan:
    """The plan with X moved once as a permutation trial moves it (:func:`shift_x`). ``trial`` gives the seed of the
    draw of the trial, its shuffle and the smallest share of a circular shift. The draw starts from the seed, so two
    plans of as many rows move alike in one trial."""
    seed, shuffle_method, min_shift_fraction = trial
    np.random.seed(seed)
    return shift_x(plan, settings, shuffle_method, min_shift_fraction=min_shift_fraction)


def _trial(args) -> Optional[Dict[tuple, Tuple[float, float]]]:
    """One permutation trial: the producer of the analysis on the data with X moved. Module-level, so that it can run
    in a worker process."""
    produce, analysis, plan, settings, grid, ctx, to_bits, seed, shuffle_method, min_shift_fraction = args
    trial = (seed, shuffle_method, min_shift_fraction)
    np.random.seed(seed)
    if ctx.get(MOVES_X_KEY):
        moved, ctx = plan, {**ctx, TRIAL_KEY: trial}
    else:
        moved = moved_by_trial(plan, settings, trial)
    try:
        # A trial's networks train on data whose dependence was destroyed on
        # purpose, so the warnings they raise (an estimate near or below zero,
        # a network that learned nothing) describe the null working as
        # intended. The observed call has already raised its own.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            [produced] = produce(analysis, [(moved, settings, grid, ctx)], to_bits=to_bits, n_workers=1)
        produced = _as_the_null_counts(produced)
    except Exception as exc:
        warnings.warn(f"Permutation trial failed: {exc}", UserWarning, stacklevel=user_stacklevel())
        return None
    # The summary of the repeats of a trial is part of the trial. A repeat of a trial that produced nothing is the
    # null working as intended as well, and the summary would name columns of the result.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return row_values(produced)


# ---------------------------------------------------------------------------
# The null of every row
# ---------------------------------------------------------------------------

def permutation_nulls(produce: Callable[..., List[Dict[str, Any]]], analysis: str, values, *, to_bits: bool,
                      n_permutations: int, n_workers: int, shuffle_method: str,
                      min_shift_fraction: float) -> List[List[Optional[Dict[tuple, Tuple[float, float]]]]]:
    """Run `n_permutations` trials for each value of a call, in parallel across `n_workers`. ``values`` holds the
    plan, the settings, the grid and the ctx of each value, as :func:`neural_mi.analysis.analyses.produce` takes
    them. The trials of every value go to the runner in one list. Each trial runs `produce`, the function that runs
    the producer of an analysis, which the engine hands over.

    Returns for each value one entry per trial: its ``{row key: (mi, estimate_raw)}``, or ``None``
    when the trial failed.
    """
    args = []
    for plan, settings, grid, ctx in values:
        # Each trial moves X by draws from a seed of its own (neural_mi/seeds.py). Its
        # networks keep the seeds the observed call's networks had, so a trial
        # differs from the observed call only in the moved X.
        seeds = [network_seed(settings.get('seed'), 0, f"permutation{trial}")
                 for trial in range(n_permutations)]
        # A null trial's networks are never saved: they would overwrite the
        # observed networks' files with networks trained on moved data.
        trial_params = {**settings, 'show_progress': False, 'save_best_model_path': None}
        trial_params.pop(MODEL_LABELS, None)
        # A null is drawn for the value of the direction from X to Y only, so a trial trains no reverse direction
        # of transfer entropy.
        trial_ctx = {**ctx, 'both_directions': False, 'reverse': None}
        args += [(produce, analysis, plan, trial_params, grid, trial_ctx, to_bits, seed, shuffle_method,
                  min_shift_fraction) for seed in seeds]
    show_progress = setting(values[0][1], 'show_progress')
    logger.info(f"Permutation test: {len(args)} trials across "
                f"{n_workers} worker(s).")
    found = run_tasks(args, _trial, n_workers=n_workers, desc="Permutation test", show_progress=show_progress)
    trials = [found[start:start + n_permutations] for start in range(0, len(found), n_permutations)]
    for each in trials:
        if each and all(t is None for t in each):
            warnings.warn(
                f"All {n_permutations} permutation trials failed and left no "
                f"null distribution. The warning 'Permutation trial failed' gives the reason of the first one.",
                UserWarning, stacklevel=user_stacklevel(),
            )
    return trials


def attach_nulls(result, trials, axis_keys) -> None:
    """Store each row's null in ``details`` and add a ``p_value`` column.

    A configuration without an axis gets a list of null values under
    ``details[config_id]['null_distribution']`` (and the unclipped values under
    ``'null_distribution_raw'``). With an axis, as the two channels of a pair,
    each of those is a dict keyed by the value of the axis. ``p_value`` is
    ``(1 + #{null >= observed}) / (1 + n)`` over the trials that succeeded.
    """
    frame = result.dataframe
    p_values, without = [], set()
    # A record keeps the type of each column, so the key of a pair is its two channels as the table has them.
    for row in frame.to_dict(orient='records'):
        cid = row['config_id']
        axis = tuple(hashable(row[k]) for k in axis_keys)
        key = (cid, *axis)
        null = [t[key][0] for t in trials if t is not None and key in t]
        null_raw = [t[key][1] for t in trials if t is not None and key in t]
        entry = result.details.setdefault(cid, {})
        if axis_keys:
            label = axis[0] if len(axis) == 1 else axis
            entry.setdefault('null_distribution', {})[label] = null
            entry.setdefault('null_distribution_raw', {})[label] = null_raw
        else:
            entry['null_distribution'] = null
            entry['null_distribution_raw'] = null_raw
        valid = [v for v in null if not math.isnan(v)]
        without |= {i for i, t in enumerate(trials) if t is not None and key in t and math.isnan(t[key][0])}
        observed = row['estimate_mean']
        if valid and observed is not None and not math.isnan(observed):
            # A trial whose rows give the observed value in another order can miss it by the rounding of a sum.
            p_values.append((1 + sum(v >= observed or same_number(v, observed) for v in valid)) / (1 + len(valid)))
        else:
            p_values.append(math.nan)
    frame['p_value'] = p_values
    if without:
        # A trial's networks train with their warnings off (_trial), so a network of a trial that failed to train,
        # a term of a difference that failed, or a ladder with one value of gamma left says nothing there. Its value
        # is NaN, and the p_value of its row leaves it out.
        correction = (" With rigorous, a trial also gives no value when a single value of gamma is left, because a "
                      "line needs two of them." if result.settings.get('rigorous') else "")
        warnings.warn(
            f"Permutation test: {len(without)} of the {sum(t is not None for t in trials)} trials gave no value "
            f"for at least one row of the result. The p_value of such a row uses the trials with a value and is NaN "
            f"where no trial has one. A trial gives no value when a network of it failed to train or a term of a "
            f"difference failed.{correction} The null distribution in details keeps such a trial as NaN.",
            UserWarning, stacklevel=user_stacklevel(),
        )
