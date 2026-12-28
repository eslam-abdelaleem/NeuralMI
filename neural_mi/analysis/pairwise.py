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
with the rigorous correction. :func:`pair_plans` gives the plan of every pair.
"""
from collections import OrderedDict
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from neural_mi.analysis.assemble import aggregate
from neural_mi.analysis.estimate import (Part, estimate_steps, offsets_plan, pair_plan, report_offset_rows,
                                         stream_records)
from neural_mi.analysis.permutation import TRIAL_KEY, moved_by_trial
from neural_mi.analysis.quantity import QUANTITIES
from neural_mi.models.io import with_model_labels
from neural_mi.data.plan import RowPlan, Stream, select_channels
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


def refuse_one_channel(n_x: int) -> None:
    """Refuse the pairs of the channels of one signal with fewer than two channels."""
    if n_x < 2:
        raise ValueError(f"pairwise=True on one signal needs at least 2 channels. The signal {signal_name('x')} "
                         f"has {n_x}.")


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


def pair_plans(x: Stream, y: Optional[Stream], params: Dict[str, Any], pairs: Optional[List[Tuple[int, int]]] = None,
               w: Optional[Stream] = None, one_signal: bool = False, lagged: bool = False
               ) -> Tuple[List[Tuple[int, int, RowPlan]], Tuple[int, int], bool]:
    """The plan of every channel pair: one channel of X and one channel of Y, with the stream ``w`` whole.

    The pairs are every channel of X with every channel of Y. The pairs of one recording (``one_signal``) are channels
    of X, each unique pair ``(i, j)`` with ``i < j`` once. ``pairs`` lists the pairs to estimate instead, in its order.
    X and Y are the records of the plan of the call (:func:`neural_mi.analysis.estimate.stream_records`). Their data
    are raw ``(n_samples, n_channels)`` arrays, rows built already ``(n_samples, n_channels, window_size)`` or lists of
    spike-time arrays, one per neuron. Returns the plans of the pairs, the shape of the matrix and whether X and Y
    are two signals.

    The second channel of a pair of one recording is read from X, or from a copy of X that the plan has as Y in two
    cases. A lag moves the copy (``lagged``). The two orders of a pair then differ, so each pair ``(i, j)`` with
    ``i != j`` is estimated. A trial of the permutation test moves X and leaves the copy in place
    (:func:`neural_mi.analysis.permutation.shift_x`).
    """
    x_data, y_data = x.data, (y.data if y is not None else None)
    for name, data in (('x', x_data), ('y', y_data)):
        if data is None or isinstance(data, list) or getattr(data, 'ndim', 0) in (2, 3):
            continue
        raise ValueError(
            f"pairwise=True needs the signal {signal_name(name)} as an array of shape (samples, channels), as rows "
            "of shape (samples, channels, window) or as a list with one array of spike times for each neuron. "
            f"It is a {type(data).__name__}"
            + (f" of shape {tuple(data.shape)}." if hasattr(data, 'shape') else ".")
        )
    cross = not one_signal
    if cross:
        shape = (n_channels(x_data), n_channels(y_data))
        check_pairs(pairs, shape, cross, lagged)
        if pairs is None:
            pairs = channel_pairs(*shape)
        logger.info(f"Pairwise MI (cross): estimating {len(pairs)} pairs ({shape[0]} × {shape[1]} channels)...")
    else:
        n_x = n_channels(x_data)
        refuse_one_channel(n_x)
        shape = (n_x, n_x)
        check_pairs(pairs, shape, cross, lagged)
        if pairs is None:
            pairs = channel_pairs(n_x, both_orders=lagged)
        logger.info(f"Pairwise MI (self): estimating {len(pairs)} channel pairs across {n_x} channels...")
    # One plan of the whole pair. Each channel pair reads the plan of its two channels.
    whole = pair_plan(x, y if y is not None else x, params)
    # Two neurons without a spike have no start of their own. The start of the whole signals can lie before 0.
    start = whole.latest_start()
    plans = []
    for i, j in pairs:
        streams = OrderedDict(x=select_channels(whole.streams['x'], [i]))
        if w is not None:
            streams['w'] = w
        streams['y'] = select_channels(whole.streams['y'], [j])
        plans.append((i, j, RowPlan(streams, shift=whole.shift, phases=whole.phases, start=start)))
    return plans, shape, cross


# ---------------------------------------------------------------------------
# The producer of the pairs of channels and its settings
# ---------------------------------------------------------------------------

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
        refuse_one_channel(n_x)
    check_pairs(pairs, shape, cross, bool(ctx.get('lagged')))
    if pairs is None:
        pairs = channel_pairs(*shape) if cross else channel_pairs(n_x)
    return series, pairs, shape, cross


def _plan_of_a_pair(series, pair: Tuple[int, int], cross: bool, kind, params: Dict[str, Any], ctx: Dict[str, Any]):
    """The plan of one pair of a quantity that builds its rows by offset, from the two channels of the pair: channel
    i of X as X and channel j of Y (or of X, without Y) as Y, with a stream W whole. Returns the plan, the plan of
    the reverse direction with ``both_directions`` (or None) and the parameters that the tasks of the pair read.
    ``ctx['rows_at_most']`` cuts the rows of each plan to its first ones, the number that ``equalize_rows`` gives
    every point of a grid (engine._equalized, :func:`pair_rows`). In a permutation trial ``ctx['trial']`` gives the
    move of the trial, and the rows of X of the plan are moved
    (:func:`neural_mi.analysis.permutation.moved_by_trial`)."""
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
    reverse = (offsets_plan(streams, QUANTITIES[kind.reverse], parameters, params, pair_kinds, missing=missing,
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
    logger.info(f"{kind.label} for {len(pairs)} pairs of channels, each from its first channel to its second.{other}")
    plans = [(i, j, *_plan_of_a_pair(series, (i, j), cross, kind, params, ctx)) for i, j in pairs]
    return plans, shape, cross


def report_pair_rows(series_plan: RowPlan, kind, params: Dict[str, Any], ctx: Dict[str, Any], call) -> RowPlan:
    """Say once for a call of the pairs of a quantity that builds its rows by offset how many rows a pair reads,
    which rows the pairs dropped and whether few rows reach the estimator, as a call without pairs says it
    (:func:`neural_mi.analysis.estimate.report_offset_rows`). Every pair builds its rows from the same series with
    the same offsets, so the rows of the first pair stand for the rows of each. Returns the plan of the first pair.
    Its rows of X are as many as a permutation trial moves for each pair."""
    series, pairs, _, cross = _pairs_by_offset(series_plan, ctx)
    plan, _, built = _plan_of_a_pair(series, pairs[0], cross, kind, params, ctx)
    report_offset_rows(plan, kind, {**params, **built}, call, series, ctx['offsets'][1], of_each_pair=True)
    return plan


def pair_rows(series_plan: RowPlan, kind, params: Dict[str, Any], ctx: Dict[str, Any]) -> int:
    """The number of rows of the pair with the fewest, as the pairs of a quantity that builds its rows by offset
    build them (:func:`_offset_pairs`), the reverse direction included. ``equalize_rows`` counts the rows of a
    point of a grid with it (engine._equalized)."""
    plans = _offset_pairs(series_plan, kind, params, {**ctx, 'rows_at_most': None})[0]
    return min(min(len(plan), len(reverse) if reverse is not None else len(plan)) for _, _, plan, reverse, _ in plans)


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
    pair fills the other half of the matrix.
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
        x_record, y_record, w_record = stream_records(plan)
        plans, shape, cross = pair_plans(x_record, y_record, settings, ctx.get('pairs'), w=w_record,
                                         one_signal=bool(ctx.get('one_signal')), lagged=bool(ctx.get('lagged')))
        if plan.route == 'rows':
            # The windows of the call stay at every epoch, so each pair reads the rows that the call built once.
            plans = [(i, j, pair.with_windows_of(plan)) for i, j, pair in plans]
        reverses = {}
    parts = [Part(plan, with_model_labels(settings, **{first: i, second: j}), {first: i, second: j},
                  reverses.get((i, j))) for i, j, plan in plans]
    produced = yield from estimate_steps(parts, kind, grid, ctx, to_bits=to_bits)
    names_x, names_y = ctx.get('channel_names_x'), ctx.get('channel_names_y')
    # Each entry of the matrix is the value of its pair in the dataframe: the mean over the repeats has one home
    # (assemble.aggregate), with the columns that the result averages.
    means = aggregate(pd.DataFrame(produced['rows']), ['config_id', first, second],
                      mean_cols=produced.get('mean_cols') or (), counted=produced.get('counted'))
    for cid, entry in produced['details'].items():
        matrix = np.zeros(shape)
        for i, j, _ in plans:
            pair = means[(means['config_id'] == cid) & (means[first] == i) & (means[second] == j)]
            matrix[i, j] = float(pair['estimate_mean'].iloc[0]) if len(pair) else float('nan')
            # Under a lag the two orders of a pair of one recording are estimated each (pair_plans).
            if not cross and kind.reverse is None and not ctx.get('lagged'):
                matrix[j, i] = matrix[i, j]
            elif not cross and (i, j) in reverses and reverses[(i, j)] is not None:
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
    if ctx.get('rigorous') is None and len(kind.terms) == 1:
        produced['first_cols'] = ['test_eval_rows']
    produced['axis_keys'] = [first, second]
    return produced


def prepare_pairwise(call) -> Dict[str, Any]:
    """The settings of the producer of the pairs from the record of the call: the listed pairs, whether the pairs are
    channels of one recording (``one_signal``), whether the lag of the call or of its part is not 0 (``lagged``), and
    the names of the channels."""
    return {'pairs': call.analysis_settings.get('pairs'), 'one_signal': call.pairs_of_one_signal,
            'lagged': bool((call.grid_part or {}).get('lag')),
            'channel_names_x': call.labels.get('channel_names_x'),
            'channel_names_y': call.labels.get('channel_names_y')}

