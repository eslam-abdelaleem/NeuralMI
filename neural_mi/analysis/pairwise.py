# neural_mi/analysis/pairwise.py
"""Estimates a pairwise mutual information matrix across channel pairs.

**Self-pairwise** (``x`` only): estimates MI between every unique pair of
channels ``(i, j)`` with ``i < j`` inside ``x``. Each pair is estimated
once, and the returned ``estimate_matrix`` has the value at ``[i, j]`` and at
``[j, i]``, so the caller does not mirror it. The diagonal is left at zero,
since a channel's MI with itself is not estimated. The matrix is not mirrored
where the order of a pair changes its value. Transfer entropy is estimated
from the first channel of a pair to its second. Under a lag each order of a
pair is estimated, and a listed pair can name one channel twice. A trial of the
permutation test moves the first channel of each pair and leaves the second in
place (neural_mi/analysis/permutation.py).

**Cross-pairwise** (``x`` and ``y``): estimates MI between every channel of
``x`` and every channel of ``y``, producing a full ``(n_ch_x × n_ch_y)``
matrix.

Each pair is one estimate of the quantity of the call (neural_mi/analysis/estimate.py, ``estimate_steps``), plain or
with the rigorous correction. :class:`PairsOfAPlan` gives the plan of every pair.
"""
from collections import OrderedDict
from dataclasses import replace
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from neural_mi.analysis.assemble import aggregate
from neural_mi.analysis.estimate import Part, estimate_steps, offsets_plan, record_n_rows, report_offset_rows
from neural_mi.analysis.permutation import MOVES_X_KEY, TRIAL_KEY, moved_by_trial
from neural_mi.models.io import with_model_labels
from neural_mi.data.plan import RowPlan, Stream, StreamDrop, drop_details, select_channels
from neural_mi.exceptions import InsufficientDataError
from neural_mi.messages import logger, signal_name
from neural_mi.places import channel_names_key, wrong_value


def pair_keys(kind) -> Tuple[str, str]:
    """The keys under which a result names the two channels of a pair: ``channel_source`` and ``channel_target``
    for a quantity whose function names its signals ``source`` and ``target`` (``QuantityKind.signals``), and
    ``channel_x`` and ``channel_y`` for every other quantity."""
    return ('channel_source', 'channel_target') if kind.signals[0] == 'source' else ('channel_x', 'channel_y')


def n_channels(data) -> int:
    """The channels of a stream: the spike trains of a list, or axis 1 of an array of two or more axes."""
    if isinstance(data, list):
        return len(data)
    return int(data.shape[1]) if getattr(data, 'ndim', 1) >= 2 else 1


def _count_of_pairs(pairs) -> str:
    """How many pairs of channels a call estimates, for a line of the log."""
    return f"{len(pairs)} {'pair' if len(pairs) == 1 else 'pairs'} of channels"


def refuse_one_channel(n_x: int, pairs: Optional[List[Tuple[int, int]]], lagged: bool, left_out: int = 0) -> None:
    """Refuse the pairs of the channels of one signal with fewer than two channels. The signal has ``n_x`` channels, of
    which ``nmi.Spikes(drop_bursty_neurons=True)`` leaves out ``left_out``. Under a lag a channel with itself is a pair
    (:func:`check_pairs`), so a list of ``pairs`` can name the one channel."""
    if n_x - left_out < 2 and not (pairs and lagged):
        without = f" nmi.Spikes(drop_bursty_neurons=True) leaves out {left_out} of them." if left_out else ""
        raise ValueError(f"pairwise on one signal needs at least 2 channels. The signal {signal_name('x')} "
                         f"has {n_x}.{without}")


def check_pairs(pairs: Optional[List[Tuple[int, int]]], shape: Tuple[int, int], cross: bool, lagged: bool) -> None:
    """Refuse a listed pair that names a channel that the signals do not have, and a pair of a channel with itself
    among the channels of one signal without a lag. The pairs of one signal fill a matrix with a zero diagonal
    (reference/USING.md). Under a lag the second channel of a pair is read from the copy of X that the lag moved, so
    a channel with itself is a pair there (``lagged``). ``shape`` gives the channels of the two sides, and ``cross``
    says that the second side is Y."""
    for i, j in pairs or ():
        if not (0 <= i < shape[0] and 0 <= j < shape[1]):
            which = (f"a channel of {signal_name('x')} from 0 to {shape[0] - 1} and a channel of {signal_name('y')} "
                     f"from 0 to {shape[1] - 1}" if cross else
                     f"two channels of {signal_name('x')} from 0 to {shape[0] - 1}")
            raise ValueError(wrong_value("pairwise=...", list(pairs), f"a list of pairs, each of {which}"))
        if i == j and not cross and not lagged:
            raise ValueError(wrong_value("pairwise=...", list(pairs),
                                         f"a list of pairs of two different channels of {signal_name('x')}")
                             + " The pairs of the channels of one signal fill a matrix with a zero diagonal.")


def channel_pairs(n_x: int, n_y: Optional[int] = None, *, both_orders: bool = False) -> List[Tuple[int, int]]:
    """Every pair of channels: each channel of X with each channel of Y when the call has a Y of ``n_y`` channels.
    Without Y each pair ``(i, j)`` of channels of X with ``i < j`` once, or each pair with ``i != j`` when the two
    orders of a pair differ (``both_orders``)."""
    if n_y is not None:
        return [(i, j) for i in range(n_x) for j in range(n_y)]
    if both_orders:
        return [(i, j) for i in range(n_x) for j in range(n_x) if i != j]
    return [(i, j) for i in range(n_x) for j in range(i + 1, n_x)]


class FewestWindows(NamedTuple):
    """The pair of channels that keeps the fewest windows of a call, for the messages of the call about its rows
    (:meth:`PairsOfAPlan.fewest`). ``rows`` says how many windows of the grid the pair keeps and why it drops the
    others, under the keys of :meth:`neural_mi.data.plan.RowPlan.rows`. ``of_each_pair`` gives the number of the
    windows that each pair of the call keeps."""
    pair: Tuple[int, int]
    rows: Dict[str, Any]
    of_each_pair: List[int]

    @property
    def count(self) -> int:
        """The number of the windows that the pair keeps."""
        return self.rows['retention'][1]


class PairsOfAPlan:
    """The pairs of channels that a call estimates on the grid of its plan, and the plan of each pair.

    The pairs are every channel of X with every channel of Y. The pairs of one recording (``ctx['one_signal']``) are
    channels of X, each unique pair ``(i, j)`` with ``i < j`` once. Under a lag (``ctx['lagged']``) Y is a copy of X
    that the lag moved. The two orders of a pair then differ, so each pair ``(i, j)`` with ``i != j`` is estimated.
    ``ctx['pairs']`` lists the pairs to estimate instead, in its order. A channel keeps its number in the data of the
    call. A neuron that ``nmi.Spikes(drop_bursty_neurons=True)`` leaves out is in no pair.

    The windows of all pairs start at the times of the windows of the call. A pair keeps the windows in which each of
    its spike trains has a spike, so two pairs can keep different windows. In everything else a pair is the call of its
    two channels. Its spike slots and its categories are fitted to these two channels.

    ``pairs`` lists the pairs, ``shape`` is the shape of the matrix and ``cross`` says that X and Y are two signals.
    """

    def __init__(self, plan: RowPlan, ctx: Dict[str, Any]):
        self.plan, self.ctx = plan, ctx
        # The pairs of one recording read their second channel from X, or from the copy of X that a lag moved.
        self.second = 'y' if 'y' in plan.streams else 'x'
        for name in dict.fromkeys(('x', self.second)):
            data = plan.streams[name].data
            if not isinstance(data, list) and getattr(data, 'ndim', 0) not in (2, 3):
                raise ValueError(
                    f"pairwise=True needs the signal {signal_name(name)} as an array of shape (samples, channels), as "
                    "rows of shape (samples, channels, window) or as a list with one array of spike times for each "
                    f"neuron. It is a {type(data).__name__}"
                    + (f" of shape {tuple(data.shape)}." if hasattr(data, 'shape') else ".")
                )
        self.cross = not ctx.get('one_signal')
        (first, n_x), (second, n_y) = plan.channels_of('x'), plan.channels_of(self.second)
        self.shape = (n_x, n_y)
        # The place of each channel among the channels of the rows.
        self.places = {'x': {channel: place for place, channel in enumerate(first)}}
        self.places[self.second] = {channel: place for place, channel in enumerate(second)}
        self.pairs = self._pairs()
        # In which windows the neurons of X and of Y fired. A signal that drops no silent window has no entry.
        fired = plan.rows()['fired'] if plan.route == 'grid' else {}
        self.fired = {name: fired[name] for name in self.places if name in fired}

    def _pairs(self) -> List[Tuple[int, int]]:
        pairs, lagged = self.ctx.get('pairs'), bool(self.ctx.get('lagged'))
        first, second = self.places['x'], self.places[self.second]
        if not self.cross:
            refuse_one_channel(self.shape[0], pairs, lagged, self.shape[0] - len(first))
        check_pairs(pairs, self.shape, self.cross, lagged)
        if pairs is None:
            every = channel_pairs(*self.shape) if self.cross else channel_pairs(self.shape[0], both_orders=lagged)
            return [(i, j) for i, j in every if i in first and j in second]
        for pair in pairs:
            for name, channel in zip(('x', self.second), pair):
                if channel not in self.places[name]:
                    raise ValueError(
                        f"nmi.Spikes(drop_bursty_neurons=True) leaves out neuron {channel} of the signal "
                        f"{signal_name(name)}, so the pair {pair} of pairwise=... has no estimate.")
        return pairs

    def windows_of(self, pair: Tuple[int, int]) -> Optional[np.ndarray]:
        """The windows of the call that ``pair`` keeps, as one mark for each window, or None where it keeps every
        window."""
        marks = [self.fired[name].rows[:, self.places[name][channel]]
                 for name, channel in zip(('x', self.second), pair) if name in self.fired]
        return np.logical_and.reduce(marks) if marks else None

    def _record(self, count: int) -> Tuple[int, int, float]:
        """The record of the windows of a pair that keeps ``count`` of them: the windows of the grid, those that the
        pair keeps and their share."""
        built = self.plan.rows()['retention'][0]
        return built, count, count / built

    def fewest(self) -> Optional[FewestWindows]:
        """The pair that keeps the fewest windows (:class:`FewestWindows`), or None where each pair keeps every window
        of the plan. A pair without a window stops the call."""
        if not self.fired:
            return None
        kept = {pair: int(self.windows_of(pair).sum()) for pair in self.pairs}
        pair = min(kept, key=kept.get)
        if kept[pair] == len(self.plan):
            return None
        # The windows without a spike of each neuron of the pair, and what the other signals of the call dropped.
        silent = [StreamDrop(name, empty=int(self.fired[name].silent[self.places[name][channel]]), neuron=channel)
                  for name, channel in zip(('x', self.second), pair) if name in self.fired]
        drops = ([drop for drop in silent if drop.any]
                 + [drop for drop in self.plan.rows()['drop'] or [] if drop.name not in self.fired])
        if not kept[pair]:
            others = [each for each, count in kept.items() if count]
            n_none = len(kept) - len(others)
            which = f"the pair {pair}" if n_none == 1 else f"{n_none} pairs of channels, such as {pair}"
            raise InsufficientDataError(
                f"No window is left for {which}. A pair of channels needs a window in which each of its spike trains "
                f"has a spike. {drop_details(self._record(0), drops)}"
                + (f" A list of pairs leaves out a pair without a window, as in pairwise={others[:2]}." if others
                   else ""))
        return FewestWindows(pair, {'retention': self._record(kept[pair]), 'drop': drops}, list(kept.values()))

    def rows_up_to(self, count: int) -> int:
        """The windows of the call up to the last of the first ``count`` windows that a pair keeps."""
        if not self.fired:
            return count
        return max(int(np.flatnonzero(self.windows_of(pair))[count - 1]) for pair in self.pairs) + 1

    def plans(self, params: Dict[str, Any]) -> List[Tuple[int, int, RowPlan]]:
        """The plan of each pair: one channel of X and one channel of Y, or of X for the pairs of one recording, with a
        stream W whole. ``ctx['rows_at_most']`` keeps the first windows of each pair, the number that ``equalize_rows``
        gives every pair (engine._equalized). Windows that stay at every epoch are cut here once. In a permutation
        trial (``ctx['trial']``) each pair moves its first channel. The second channel and W stay in place, and the
        pair reads the windows of the observed estimate."""
        plan, trial, most = self.plan, self.ctx.get(TRIAL_KEY), self.ctx.get('rows_at_most')
        n_x, n_y = self.shape
        signals = f"{n_x} × {n_y} channels" if self.cross else f"{n_x} channels of one signal"
        logger.info(f"{self.ctx['quantity'].label} for {_count_of_pairs(self.pairs)} ({signals}).")
        out = []
        for i, j in self.pairs:
            streams = OrderedDict(x=self._channel('x', i))
            streams.update({'w': plan.streams['w']} if 'w' in plan.streams else {})
            streams['y'] = self._channel(self.second, j)
            marks = self.windows_of((i, j))
            pair = plan.with_streams(streams, marks).with_windows_of(
                plan, None if marks is None else self._record(int(marks.sum())))
            if most is not None:
                pair = pair.first(most)
            pair = pair.materialize()
            out.append((i, j, pair if trial is None else moved_by_trial(pair, params, trial)))
        return out

    def _channel(self, name: str, channel: int) -> Stream:
        """One channel of a stream of the plan. A neuron of a pair is no neuron that the library leaves out, so the pair
        does not ask again."""
        stream = select_channels(self.plan.streams[name], [channel])
        if (stream.params or {}).get('drop_bursty_neurons'):
            stream = replace(stream, params={**stream.params, 'drop_bursty_neurons': False})
        return stream


def _pairs_by_offset(series_plan: RowPlan, ctx: Dict[str, Any]):
    """The series of a call of the pairs of a quantity that builds its rows by offset, the pairs that the call
    estimates, the shape of the matrix and whether X and Y are two signals."""
    # The plan holds each series as rows of one step, with a window axis of length 1.
    series = {name: (v[..., 0] if v.ndim == 3 and v.shape[-1] == 1 else v)
              for name, v in series_plan.rows()['windows'].items()}
    # Under a lag Y is a copy of X. The pairs of one recording stay pairs of the channels of X.
    cross = not ctx.get('one_signal')
    n_x = series['x'].shape[1]
    shape = (n_x, series['y'].shape[1]) if cross else (n_x, n_x)
    pairs = ctx.get('pairs')
    if not cross:
        refuse_one_channel(n_x, pairs, bool(ctx.get('lagged')))
    check_pairs(pairs, shape, cross, bool(ctx.get('lagged')))
    if pairs is None:
        pairs = channel_pairs(*shape) if cross else channel_pairs(n_x)
    return series, pairs, shape, cross


def _plan_of_a_pair(series, pair: Tuple[int, int], cross: bool, kind, params: Dict[str, Any], ctx: Dict[str, Any]):
    """The plan of one pair of a quantity that builds its rows by offset, from the two channels of the pair: channel
    i of X as X and channel j of Y (or of X, without Y) as Y, with a stream W whole. Returns the plan, the plan of
    the reverse direction with ``both_directions`` (or None) and the parameters that the tasks of the pair read.
    ``ctx['rows_at_most']`` cuts the rows of each plan to its first ones, the number that ``equalize_rows`` gives
    every pair and both directions (engine._equalized). In a permutation trial ``ctx['trial']`` gives the move of the
    trial, and the rows of X of the plan are moved (:func:`neural_mi.analysis.permutation.moved_by_trial`)."""
    parameters, kinds, missing, reach, lags = ctx['offsets']
    cap = ctx.get('rows_at_most')
    i, j = pair
    streams = OrderedDict(x=series['x'][:, [i]], y=(series['y'] if 'y' in series else series['x'])[:, [j]])
    if 'w' in series:
        streams['w'] = series['w']
    pair_kinds = {name: kinds.get('y' if name == 'y' and cross else ('x' if name == 'y' else name))
                  for name in streams}
    if missing is not None and not cross:
        # The second channel of a pair of one recording is the series `y` and a part of the stream X. A row of the
        # pair that reads a missing row of X through either channel is dropped, and a message counts it for X.
        missing = replace(missing, parts={'y': 'x'})
    plan, built = offsets_plan(streams, kind, parameters, params, pair_kinds, missing=missing, reach=reach, lags=lags)
    reverse = (offsets_plan(streams, kind.opposite, parameters, params, pair_kinds, missing=missing,
                            reach=reach, lags=lags)[0] if ctx.get('both_directions') else None)
    if cap is not None:
        plan = plan.first(cap)
        reverse = reverse.first(cap) if reverse is not None else None
    if ctx.get(TRIAL_KEY) is not None:
        # A permutation trial moves the rows of X that the estimator reads, as it moves them for the call of the two
        # channels as two signals. The rows of Y and of W stay, so the null reads the rows of the observed value.
        plan = moved_by_trial(plan, {**params, **built}, ctx[TRIAL_KEY])
    return plan, reverse, built


def _offset_pairs(series_plan: RowPlan, kind, params: Dict[str, Any], ctx: Dict[str, Any]):
    """The plans of the pairs of a quantity that builds its rows by offset, each from the two channels of its
    pair (:func:`_plan_of_a_pair`). With ``both_directions`` each pair also has the plan of the reverse direction.
    Returns the pairs with their plans, the shape of the matrix and whether X and Y are two signals."""
    series, pairs, shape, cross = _pairs_by_offset(series_plan, ctx)
    # A trial of the permutation test estimates one order of each pair, whatever both_directions says.
    other = ("" if TRIAL_KEY in ctx else
             " both_directions=True also estimates the other order of each pair." if ctx.get('both_directions') else
             " both_directions=True would also estimate the other order of each pair.")
    logger.info(f"{kind.label} for {_count_of_pairs(pairs)}, each from its first channel to its second.{other}")
    plans = [(i, j, *_plan_of_a_pair(series, (i, j), cross, kind, params, ctx)) for i, j in pairs]
    return plans, shape, cross


def report_pair_rows(series_plan: RowPlan, kind, params: Dict[str, Any], ctx: Dict[str, Any],
                     call) -> Tuple[RowPlan, Optional[RowPlan]]:
    """Say once for a call of the pairs of a quantity that builds its rows by offset how many rows a pair reads,
    which rows the pairs dropped and whether few rows reach the estimator, as a call without pairs says it
    (:func:`neural_mi.analysis.estimate.report_offset_rows`). Every pair builds its rows from the same series with
    the same offsets, so the rows of the first pair stand for the rows of each. Returns the plan of the first pair and
    the plan of its reverse direction with ``both_directions`` (or None). The first plan has as many rows of X as a
    permutation trial moves for each pair. ``equalize_rows`` counts the rows of both plans (engine._equalized)."""
    series, pairs, _, cross = _pairs_by_offset(series_plan, ctx)
    plan, reverse, built = _plan_of_a_pair(series, pairs[0], cross, kind, params, ctx)
    report_offset_rows(plan, kind, {**params, **built}, call, series, ctx['offsets'][1], of_each_pair=True)
    return plan, reverse


def produce_pairwise(plan, settings, grid, *, ctx, to_bits):
    """The analysis of the pairs: the estimate of the call's quantity for every channel pair, plain or with the
    rigorous correction, for every configuration and repeat (:func:`estimate_steps`). A stream W stays whole in
    every pair.

    ``details[config_id]['estimate_matrix']`` holds the mean over the repeats of each pair. Without Y and without a lag
    the matrix of a quantity that does not depend on the order of its two signals is mirrored. Under a lag both orders
    of a pair are estimated. A quantity that depends on the order, such as transfer entropy, is estimated from its
    first channel to its second and is not mirrored. Such a quantity
    builds the rows of each pair from the two channels of the pair, and its result names them
    ``channel_source`` and ``channel_target`` (:func:`pair_keys`). With ``both_directions`` the other order of each
    pair fills the other half of the matrix. A list can name both orders of a pair. Each order then has the value of
    its own estimate.
    """
    kind = ctx['quantity']
    first, second = pair_keys(kind)
    if 'offsets' in ctx:
        offset_plans, shape, cross = _offset_pairs(plan, kind, settings, ctx)
        for *_, built in offset_plans[:1]:
            settings.update(built)
        plans = [(i, j, plan) for i, j, plan, _, _ in offset_plans]
        reverses = {(i, j): reverse for i, j, _, reverse, _ in offset_plans}
    else:
        of_plan = PairsOfAPlan(plan, ctx)
        plans, shape, cross, reverses = of_plan.plans(settings), of_plan.shape, of_plan.cross, {}
    parts = [Part(plan, with_model_labels(settings, **{first: i, second: j}), {first: i, second: j},
                  reverses.get((i, j))) for i, j, plan in plans]
    produced = yield from estimate_steps(parts, kind, grid, ctx, to_bits=to_bits)
    names_x, names_y = ctx.get('channel_names_x'), ctx.get('channel_names_y')
    # Each entry of the matrix is the value of its pair in the dataframe: the mean over the repeats has one home
    # (assemble.aggregate), with the columns that the result averages.
    means = aggregate(pd.DataFrame(produced['rows']), ['config_id', first, second],
                      mean_cols=produced['mean_cols'], counted=produced['counted'], signed=produced['signed'],
                      warn=False)
    estimated = {(i, j) for i, j, _ in plans}
    for cid, entry in produced['details'].items():
        matrix = np.zeros(shape)
        for i, j, _ in plans:
            pair = means[(means['config_id'] == cid) & (means[first] == i) & (means[second] == j)]
            matrix[i, j] = float(pair['estimate_mean'].iloc[0]) if len(pair) else float('nan')
            if cross or (j, i) in estimated:
                continue
            # Under a lag the two orders of a pair of one recording are estimated each (PairsOfAPlan).
            if kind.reverse is None and not ctx.get('lagged'):
                matrix[j, i] = matrix[i, j]
            elif reverses.get((i, j)) is not None:
                matrix[j, i] = (float(pair['estimate_reverse_mean'].iloc[0])
                                if len(pair) and 'estimate_reverse_mean' in pair.columns else float('nan'))
        entry.update(estimate_matrix=matrix, n_channels=shape if cross else shape[0])
        # The names of the channels of the rows and of the columns of the matrix, under the keys of its axes.
        if cross:
            if names_x is not None:
                entry[channel_names_key(first)] = list(names_x)[:shape[0]]
            if names_y is not None:
                entry[channel_names_key(second)] = list(names_y)[:shape[1]]
        elif names_x is not None:
            entry[channel_names_key(first)] = list(names_x)[:shape[0]]
            entry[channel_names_key(second)] = list(names_x)[:shape[0]]
    record_n_rows(produced, parts[0], ctx)
    produced['axis_keys'] = [first, second]
    return produced


def prepare_pairwise(call) -> Dict[str, Any]:
    """The settings of the producer of the pairs from the record of the call: the listed pairs, whether the pairs are
    channels of one recording (``one_signal``), whether the lag of the call or of its part is not 0 (``lagged``), the
    names of the channels and that the producer moves X itself in a permutation trial."""
    return {'pairs': call.listed_pairs, 'one_signal': call.pairs_of_one_signal,
            'lagged': bool((call.grid_part or {}).get('lag')), MOVES_X_KEY: True,
            'channel_names_x': call.labels.get('channel_names_x'),
            'channel_names_y': call.labels.get('channel_names_y')}

