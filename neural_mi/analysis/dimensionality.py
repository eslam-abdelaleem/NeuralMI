# neural_mi/analysis/dimensionality.py
"""How many embedding dimensions the estimator needs to carry what two views share.

The MI is estimated at a series of embedding dimensions ``k`` with the hybrid
critic. A restart that settled short of a latent direction can only read low.
At each ``k`` the best of several restarts counts. Because a larger embedding can
represent any smaller solution, the curve is the running maximum over ``k``. The
reading is the smallest ``k`` at which the curve reaches a set fraction of its
plateau. Directions an overparametrized encoder builds from the true factors add
no information and cannot raise the curve. The reading therefore bounds from
above the dimensions needed to carry that fraction of the shared information.
A curve has no reading when its reference networks found no information.

A large reference fit runs first. The participation ratio of its cross-covariance
spectrum chooses the grid of ``k``. Its MI is part of the plateau the grid is
judged against. See ``THEORY.md``.
"""
import math
import warnings
from collections import OrderedDict
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from neural_mi.analysis.assemble import convert_record, embedding_values, network_values
from neural_mi.analysis.estimate import produced, grid_tasks, pair_plan
from neural_mi.analysis.grid import grid_settings, merge_grid_values, network_labels, split_grid
from neural_mi.units import units_of
from neural_mi.defaults import setting
from neural_mi.estimators import has_log_n_ceiling
from neural_mi.exceptions import InsufficientDataError
from neural_mi.analysis.runner import Batch
from neural_mi.seeds import generator as seed_generator, network_seed
from neural_mi.models.io import with_model_labels
from neural_mi.messages import as_written, logger, signal_name, user_stacklevel, warn_ignored_settings
from neural_mi.places import listed_as, wrong_value
from neural_mi.models.critics import CRITICS
from neural_mi.models.embeddings import encoder_class
from neural_mi.models.factory import (SECOND_ENCODER_SETTINGS, accepts_kwarg, image_decoders, library_encoders,
                                      second_encoder_settings, side_encoders)
from neural_mi.training.epochs import EVAL_ROWS_KEY, held_out_falls_short, more_rows_advice
from neural_mi.units import mi_report_units
from neural_mi.data.plan import RowPlan, Stream, TermRows
from neural_mi.data.rows import PAIR, Roles, row_geometry
from neural_mi.training.split import check_training_rows, split_rows
from neural_mi.results import next_smaller_fitted
from neural_mi.visualize.plot import reported_dimension

# How the function chooses the sizes that it fits when the call leaves embedding_dims and reference_dim to it
# (reference/THEORY.md). The reference has REFERENCE_DIM dimensions. The default grid ends at GRID_REACH times the
# participation ratio of the reference fit, because the ratio can fall below the true dimension. It holds every size
# up to GRID_SMALL when it ends there, every size up to GRID_MEDIUM when it ends there, and else GRID_POINTS sizes on
# a log scale. The extension of a grid has GRID_POINTS sizes on a log scale as well. When the default grid would end
# at REFERENCE_FILL of the size of the reference or above, the reference is fitted again at REFIT_REACH times the
# participation ratio.
REFERENCE_DIM = 64
GRID_REACH = 2.0
GRID_SMALL = 10
GRID_MEDIUM = 20
GRID_POINTS = 10
REFERENCE_FILL = 0.75
REFIT_REACH = 4.0

# The divisions of X into two views when the call has no Y. A list of first_side_channels gives one more: the
# channels that it names against the other channels.
SPLIT_METHODS = ('random', 'spatial', 'lagged', 'horizontal', 'vertical',
                 'row_interleaved', 'column_interleaved', 'diagonal', 'antidiagonal')


def _is_auto(value) -> bool:
    """Whether the call leaves a search range to the function: 'auto', or None for a setting that is not set."""
    return value is None or (isinstance(value, str) and value == 'auto')


# ---------------------------------------------------------------------------
# The ceiling
# ---------------------------------------------------------------------------

def _warn_if_near_ceiling(fits: List[Dict[str, Any]], warn_ceiling_fraction_above: float,
                          settings: Optional[Dict[str, Any]]) -> None:
    """Warn when the reference fits' held-out MI is close to its evaluation ceiling. The threshold is
    ``Evaluation(warn_ceiling_fraction_above=...)``.

    The ceiling is the trainer's (``test_mi_ceiling``): the log of the held-out rows in one block of the evaluation,
    which is smaller than the log of all the held-out rows when they are scored in several blocks. An estimator that
    can exceed it gets no warning.
    """
    if not has_log_n_ceiling(setting(settings or {}, 'estimator')):
        return
    fits = [f for f in fits if f.get('test_mi_ceiling') is not None]
    if not fits:
        return
    scale, units = mi_report_units(settings)
    test_mi = float(np.mean([f['test_mi'] for f in fits])) * scale
    ceiling = float(np.mean([f['test_mi_ceiling'] for f in fits]))
    if test_mi > warn_ceiling_fraction_above * ceiling:
        rows = fits[0][EVAL_ROWS_KEY]
        warnings.warn(
            f"Dimensionality: the reference fits' MI ({test_mi:.3f} {units}) is near its "
            f"evaluation ceiling ({ceiling:.3f} {units}, the log of the held-out rows that one "
            f"evaluation scores). The ceiling may have set the plateau. "
            f"{more_rows_advice(rows.test_block_size, rows.n_held_out)}",
            UserWarning, stacklevel=user_stacklevel(),
        )


# ---------------------------------------------------------------------------
# Views: the pair of inputs each fit compares
# ---------------------------------------------------------------------------

def _get_or_create_shared_split(analysis_params: Dict[str, Any], n_samples: int,
                                shifter=None) -> Tuple[np.ndarray, np.ndarray]:
    """One train/test split shared by every fit of the call.

    Every value of ``k`` and every restart then trains on the same training rows
    and is scored on the same held-out set. A fit scores a subset of up to
    ``max_eval_rows`` held-out rows of its own when the set is larger.
    The split follows the rule of the trainer (:func:`neural_mi.training.split.split_rows`), with the
    ``shifter`` of rows that move each epoch, and draws from the call's seed (neural_mi/seeds.py).
    """
    rng = np.random.RandomState(network_seed(setting(analysis_params, 'seed'), 0, 'held-out rows'))
    return split_rows(n_samples, analysis_params, rows=row_geometry(analysis_params), shifter=shifter, rng=rng)


# The random divisions of the channels of X that a call draws when it names no number (n_channel_splits).
N_CHANNEL_SPLITS = 5


def _possible_divisions(n_channels: int) -> int:
    """The different pairs of halves that ``n_channels`` channels divide into."""
    half = n_channels // 2
    return math.comb(n_channels, half) // (2 if 2 * half == n_channels else 1)


def n_splits(settings: Mapping[str, Any], has_y: bool, n_channels: int) -> int:
    """The splits that one estimate of dimensionality() fits. With `y` the two views are X and Y, so there is one.
    Without `y`, ``channel_split_method='random'`` draws ``n_channel_splits`` divisions of the channels of X
    (``N_CHANNEL_SPLITS`` when the call names no number) and at most the different divisions that ``n_channels``
    channels have (:func:`_distinct_orders`). A list of ``first_side_channels`` and every other split method give
    one. ``settings`` are the resolved settings of the analysis."""
    if has_y or settings['first_side_channels'] is not None or settings['channel_split_method'] != 'random':
        return 1
    return max(1, min(settings['n_channel_splits'] or N_CHANNEL_SPLITS, _possible_divisions(n_channels)))


def _distinct_orders(n_channels: int, n_channel_splits: int, seed, splits_chosen: bool) -> List[np.ndarray]:
    """Random channel orders whose first ``n_channels // 2`` channels form ``n_channel_splits`` different pairs of
    halves, or every possible pair when the channels allow fewer. A repeated pair would count one split
    twice in the median and the spread over splits."""
    half = n_channels // 2
    possible = _possible_divisions(n_channels)
    if possible < n_channel_splits:
        text = (f"Dimensionality: {n_channels} channels divide into only {possible} different pairs of "
                f"halves, so the call runs {possible} splits instead of n_channel_splits={n_channel_splits}.")
        if splits_chosen:
            warnings.warn(text, UserWarning, stacklevel=user_stacklevel())
        else:
            logger.info(text)
    orders, seen, draw = [], set(), 0
    while len(orders) < min(n_channel_splits, possible):
        order = seed_generator(seed, 0, f"channels{draw}").permutation(n_channels)
        draw += 1
        pair = frozenset((frozenset(order[:half].tolist()), frozenset(order[half:].tolist())))
        if pair not in seen:
            seen.add(pair)
            orders.append(order)
    return orders


def _described(data, channels: Optional[Sequence[int]] = None) -> str:
    """The size of X, or of the channels ``channels`` of X, in a message."""
    if isinstance(data, list):
        n = len(data if channels is None else channels)
        return f"{n} spike {'train' if n == 1 else 'trains'}"
    shape = tuple(data.shape)
    return f"the shape {shape if channels is None else (shape[0], len(channels), *shape[2:])}"


def _same_channels_twice(has_y: bool, own: Mapping[str, Any]) -> bool:
    """Whether the two views of a call are the same channels of X at two times (``channel_split_method='lagged'``).
    ``has_y`` says that the call has a signal Y, and ``own`` are the settings of the analysis."""
    return not has_y and own['first_side_channels'] is None and own['channel_split_method'] == 'lagged'


def lagged_streams(streams: Mapping[str, Stream], own: Mapping[str, Any]) -> Mapping[str, Stream]:
    """The streams that the rows of dimensionality() read, from the streams ``streams`` of the call and the settings
    ``own`` of the analysis (``Analysis.streams``).

    ``channel_split_method='lagged'`` pairs each sample of X with the sample ``temporal_lag`` samples later, so the
    call then has a stream Y of these later samples. Both streams keep the clock of the earlier samples. A row of a
    time therefore pairs the samples of X at that time with the later ones. Every other call reads its own streams.
    """
    x = streams['x']
    if not _same_channels_twice('y' in streams, own):
        return streams
    # The call checked the type and the minimum of the lag (ANALYSES). Its length against the samples is checked here.
    lag = own['temporal_lag']
    if isinstance(x.data, list):
        raise ValueError(f"dimensionality(channel_split_method='lagged') pairs each sample of {signal_name('x')} with "
                         f"a later sample. Spike times have no samples, so the lagged split needs a continuous signal "
                         f"or rows built already.")
    if lag >= len(x.data):
        raise InsufficientDataError(wrong_value(
            "dimensionality(temporal_lag=...)", lag,
            f"shorter than the {len(x.data)} samples of {signal_name('x')}, so that the lagged split keeps a pair "
            f"of samples"))
    earlier, later = x.data[:-lag, ...], x.data[lag:, ...]
    logger.info(f"The lagged split at dimensionality(temporal_lag={lag}) gives {earlier.shape[0]} pairs of samples.")
    clock = None if x.time is None else x.time[:-lag]
    return OrderedDict(x=replace(x, data=earlier, time=clock), y=replace(x, data=later, time=clock))


def _views(plan: RowPlan, params: Dict[str, Any], channel_split_method: str, n_channel_splits: int,
           first_side_channels: Optional[Sequence[int]] = None,
           splits_chosen: bool = False) -> List[Tuple[TermRows, Dict[str, Any]]]:
    """The two views that the fits of each split compare, as rows of the plan ``plan`` of the call, and the parameters
    that fit them.

    A plan with a stream Y gives one pair of views, X and Y: the two signals of the call, or X and its later samples
    (:func:`lagged_streams`). An image split gives the two parts of each image. Any other split divides the channels of
    X. Its two halves are channels of the same rows, so every fit of the call reads the windows of the whole signal,
    and the choices that the library fits to X (its categories, its spike slots and its bursty neurons) are those of
    the whole signal.

    A list of ``first_side_channels`` gives one split: those channels against the other ones. Otherwise only
    ``'random'`` draws a new channel assignment per split, and no two of its splits divide the channels the same way.
    Every other method has one fixed assignment and so gives one split. ``splits_chosen`` is whether the user set
    ``n_channel_splits``, as opposed to the default of the function.
    """
    if 'y' in plan.streams:
        return [(TermRows(plan, PAIR), params)]
    if first_side_channels is None and channel_split_method not in ('random', 'spatial'):
        first, second = _image_halves(plan.rows()['windows']['x'], params, channel_split_method)
        equal = _shared_or_not(params, first.shape[1:] == second.shape[1:], _described(first), _described(second),
                               f"dimensionality(channel_split_method='{channel_split_method}')")
        return [(TermRows(pair_plan(Stream(first), Stream(second), params), PAIR), equal)]
    x_data = plan.streams['x'].data
    # The rows leave out the bursty neurons of a spike signal. `places` gives the channel of X that each channel of the
    # rows is.
    places, n_given = plan.channels_of('x')
    if first_side_channels is not None:
        divisions = [_named_halves(list(first_side_channels), n_given, places)]
        by = f"first_side_channels={list(first_side_channels)}"
    else:
        by = f"dimensionality(channel_split_method='{channel_split_method}')"
        if len(places) < 2:
            n_left_out = n_given - len(places)
            raise ValueError(f"{by} needs at least 2 channels. {signal_name('x')} has {_described(x_data)}"
                             + (f", and nmi.Spikes(drop_bursty_neurons=True) leaves out {n_left_out} of them."
                                if n_left_out else "."))
        half = len(places) // 2
        orders = (_distinct_orders(len(places), n_channel_splits, setting(params, 'seed'), splits_chosen)
                  if channel_split_method == 'random' else [np.arange(len(places))])
        divisions = [(order[:half], order[half:]) for order in orders]
    views = []
    for first, second in divisions:
        halves = tuple(int(i) for i in first), tuple(int(i) for i in second)
        fitted = _shared_or_not(params, len(first) == len(second), _described(x_data, first),
                                _described(x_data, second), by)
        views.append((TermRows(plan, Roles(x=('x',), y='x', halves=halves)), fitted))
    return views


def _shared_or_not(params: Dict[str, Any], equal: bool, first: str, second: str, by: str) -> Dict[str, Any]:
    """The parameters that fit two halves. Halves of different sizes (``equal``) cannot share one encoder, so a shared
    encoder is turned off for them with a warning. ``first`` and ``second`` give the sizes of the halves in the
    message, and ``by`` the setting that made them."""
    if equal or not setting(params, 'use_shared_encoder'):
        return params
    warnings.warn(f"{by} gives a first half with {first} and a second half with {second}. "
                  f"Model(use_shared_encoder=True) needs halves of one width and is turned off for this run.",
                  UserWarning, stacklevel=user_stacklevel())
    return {**params, 'use_shared_encoder': False}


def _named_halves(named: List[Any], n_channels: int, places: List[int]) -> Tuple[List[int], List[int]]:
    """The two halves of ``first_side_channels``, as channels of the rows: the channels ``named`` of the
    ``n_channels`` channels of X against the other ones. ``places`` gives the channel of X that each channel of the
    rows is. A channel that the rows leave out is in neither half."""
    if not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) and 0 <= i < n_channels
               for i in named) or len(set(named)) != len(named):
        raise ValueError(wrong_value("dimensionality(first_side_channels=...)", named,
                                     f"a list of different channel indices from 0 to {n_channels - 1}"))
    if not named:
        raise ValueError("dimensionality(first_side_channels=...) is empty, so the first half has no channel.")
    if len(named) == n_channels:
        raise ValueError("dimensionality(first_side_channels=...) holds every channel, so the second half has no "
                         "channel.")
    first = [places.index(i) for i in named if i in places]
    second = [place for place, i in enumerate(places) if i not in named]
    for half, name in ((first, 'first'), (second, 'second')):
        if not half:
            raise ValueError(f"nmi.Spikes(drop_bursty_neurons=True) leaves out every neuron of the {name} half of "
                             f"dimensionality(first_side_channels={named}), so this half has no neuron.")
    return first, second


def _image_halves(images: torch.Tensor, params: Dict[str, Any],
                  channel_split_method: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """The two parts of each image of ``images``, rows of shape (N, C, H, W), that an image split compares."""
    by = f"dimensionality(channel_split_method='{channel_split_method}')"
    if images.ndim != 4:
        raise ValueError(
            f"{by} splits images and needs rows of shape (N, C, H, W). The rows of {signal_name('x')} have "
            f"{_described(images)}. For other rows, dimensionality(channel_split_method='random') or 'spatial' "
            f"splits the channels instead."
        )
    H, W = images.shape[2], images.shape[3]
    # A split along H needs two rows of pixels, and so does a split into two triangles: an image one pixel high
    # has no pixel below its diagonal.
    if channel_split_method in ('horizontal', 'row_interleaved', 'diagonal', 'antidiagonal') and H < 2:
        raise ValueError(f"{by} needs H of 2 or more in the shape (N, C, H, W). {signal_name('x')} has H={H}.")
    if channel_split_method in ('vertical', 'column_interleaved') and W < 2:
        raise ValueError(f"{by} needs W of 2 or more in the shape (N, C, H, W). {signal_name('x')} has W={W}.")
    if channel_split_method == 'horizontal':
        return images[:, :, :H // 2, :], images[:, :, H // 2:, :]
    if channel_split_method == 'vertical':
        return images[:, :, :, :W // 2], images[:, :, :, W // 2:]
    if channel_split_method == 'row_interleaved':
        return images[:, :, 0::2, :], images[:, :, 1::2, :]
    if channel_split_method == 'column_interleaved':
        return images[:, :, :, 0::2], images[:, :, :, 1::2]
    # diagonal or antidiagonal: triangular pixel masks
    triangles = (f"{by} splits each image into two triangles of pixels. A triangle has no rectangular shape "
                 f"(N, C, H, W), but")
    for name, encoder in library_encoders(params).values():
        if getattr(encoder_class(encoder), 'needs_rectangular_input', False):
            raise ValueError(f"{triangles} Model({name}='{encoder}') needs one. Model({name}='mlp') reads the "
                             f"triangles.")
    for name, encoder in image_decoders(params).values():
        raise ValueError(f"{triangles} the decoder of Model({name}='{encoder}') needs one. The decoder of "
                         f"Model({name}='mlp') rebuilds the triangles.")
    rows = torch.arange(H, device=images.device).unsqueeze(1)
    cols = torch.arange(W, device=images.device).unsqueeze(0)
    if channel_split_method == 'diagonal':
        mask_a, mask_b = (rows <= cols).reshape(-1), (rows > cols).reshape(-1)
    else:
        mask_a, mask_b = (rows + cols <= W - 1).reshape(-1), (rows + cols > W - 1).reshape(-1)
    flat = images.reshape(images.shape[0], images.shape[1], -1)
    return flat[:, :, mask_a], flat[:, :, mask_b]


# ---------------------------------------------------------------------------
# The grid of k
# ---------------------------------------------------------------------------

def _log_grid(low: int, high: int, n: int) -> List[int]:
    """About ``n`` integers from ``low`` to ``high``, evenly spaced on a log scale."""
    return sorted({int(round(v)) for v in np.geomspace(low, high, n)})


def _default_grid(pr: float) -> List[int]:
    """The first grid of k, reaching GRID_REACH times the reference fit's participation ratio: every k up to
    GRID_SMALL or GRID_MEDIUM, or at most GRID_POINTS values on a log scale beyond that, with a message when it goes
    past GRID_SMALL. The ratio can fall below the true dimension, and the reach leaves room for that."""
    reach = GRID_REACH * pr
    if reach <= GRID_SMALL:
        return list(range(1, GRID_SMALL + 1))
    if reach <= GRID_MEDIUM:
        logger.info(
            f"Dimensionality: the grid runs over embedding_dim 1 to {GRID_MEDIUM} because the "
            f"reference fit has a participation ratio of {pr:.1f}. dimensionality(embedding_dims=...) chooses "
            f"the grid.")
        return list(range(1, GRID_MEDIUM + 1))
    top = int(math.ceil(reach))
    grid = _log_grid(1, top, GRID_POINTS)
    logger.info(
        f"Dimensionality: the grid runs over {len(grid)} values of embedding_dim from 1 to {top} "
        f"on a log scale ({grid}) because the reference fit has a participation ratio of "
        f"{pr:.1f}. dimensionality(embedding_dims=...) takes a list or a range for a finer grid.")
    return grid


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _fit(views: List[Tuple[int, TermRows, Dict[str, Any]]], ks: Sequence[int], n_restarts: int):
    """Train ``n_restarts`` networks at every k of every split, all in one batch of tasks
    (:class:`neural_mi.analysis.runner.Batch`), and return their results. ``views`` gives for each split its number,
    the rows of its two views and the parameters that fit them (:func:`_views`)."""
    tasks = []
    for channel_split_id, rows, params in views:
        labelled = with_model_labels(params, channel_split_id=channel_split_id)
        grid = {'embedding_dim': list(ks), 'repeat_id': list(range(n_restarts))}
        for task in grid_tasks(rows, labelled, grid):
            # A restart is a repeat (its repeat_id), and each split and k is a role
            # of its own, so every fit draws independently (neural_mi/seeds.py).
            tasks.append(replace(task, settings={**task.settings, 'channel_split_id': channel_split_id},
                                 role=f"split{channel_split_id}dim{task.settings['embedding_dim']}"))
    return (yield Batch(tasks, None, "Dimensionality", setting(views[0][2], 'show_progress')))


def _has_a_value(fit: Dict[str, Any]) -> bool:
    """Whether a network has a training-side MI. A network that failed to train has none (NaN)."""
    value = fit.get('train_mi')
    return value is not None and not math.isnan(value)


def _best(fits: List[Dict[str, Any]], channel_split_id: int) -> Dict[int, float]:
    """The best restart's training-side MI at each k of one split, in nats. A restart that failed to train has
    no value (NaN), so a k whose restarts all failed has no entry."""
    best: Dict[int, float] = {}
    for f in fits:
        if f['channel_split_id'] == channel_split_id and _has_a_value(f):
            k = int(f['embedding_dim'])
            best[k] = max(best.get(k, -math.inf), float(f['train_mi']))
    return best


def _curve(best: Dict[int, float]) -> Dict[int, float]:
    """The running maximum of the best values over increasing k."""
    curve, top = {}, -math.inf
    for k in sorted(best):
        top = max(top, best[k])
        curve[k] = top
    return curve


def _reading(best: Dict[int, float], ratio: float) -> Tuple[Optional[int], float]:
    """The smallest k whose curve reaches ``ratio`` of the plateau, and the plateau."""
    curve = _curve(best)
    if not curve:
        return None, math.nan
    plateau = max(curve.values())
    if not plateau > 0:
        return None, plateau
    return next(k for k in sorted(curve) if curve[k] >= ratio * plateau), plateau


def _found_nothing(reference: Sequence[Dict[str, Any]]) -> bool:
    """Whether the reference networks of a split found no information: no held-out curve of theirs rises clearly above
    its own noise (``curve_diagnosis`` is ``'not_resolved'``). A network that failed to train has no value and takes no
    part."""
    trained = [f for f in reference if _has_a_value(f)]
    return bool(trained) and all(f.get('curve_diagnosis') == 'not_resolved' for f in trained)


def _dimension(fits: List[Dict[str, Any]], reference_fits: List[Dict[str, Any]], channel_split_id: int,
               ratio: float) -> Tuple[Optional[int], float]:
    """The reported dimension of one split and the plateau of its curve (:func:`_reading`). A split whose reference
    networks found nothing has no dimension, because its curve is the noise of the fits."""
    reading, plateau = _reading(_best(fits, channel_split_id), ratio)
    nothing = _found_nothing([f for f in reference_fits if f['channel_split_id'] == channel_split_id])
    return None if nothing else reading, plateau


def _confirmed(best: Dict[int, float], order: Sequence[int], threshold: float,
               confirm_steps: int) -> Optional[int]:
    """The first k of ``confirm_steps`` consecutive grid values at the threshold, if any."""
    run = 0
    for i, k in enumerate(order):
        run = run + 1 if best.get(k, -math.inf) >= threshold else 0
        if run == confirm_steps:
            return order[i - confirm_steps + 1]
    return None


def _run_grid(views, grid: List[int], n_restarts: int, ratio: float, fits: List[Dict[str, Any]], early_stop: bool,
              confirm_steps: int):
    """Fit the grid from small k upward, ``confirm_steps`` values at a time, and return the new fits with
    the values that each split fitted. With ``early_stop``, a split stops once ``confirm_steps``
    consecutive values reach the threshold, so its fits do not depend on where another split stops."""
    if not early_stop:
        return (yield from _fit(views, grid, n_restarts)), {v[0]: list(grid) for v in views}
    new, done, stops, active = [], {v[0]: [] for v in views}, {}, list(views)
    for start in range(0, len(grid), confirm_steps):
        wave = grid[start:start + confirm_steps]
        new += yield from _fit(active, wave, n_restarts)
        seen, still = fits + new, []
        for view in active:
            channel_split_id = view[0]
            done[channel_split_id] += wave
            best = _best(seen, channel_split_id)
            # A split whose networks have all failed so far has no plateau, so nothing confirms a value yet.
            threshold = ratio * max(best.values()) if best else math.inf
            if _confirmed(best, done[channel_split_id], threshold, confirm_steps) is None:
                still.append(view)
            elif len(done[channel_split_id]) < len(grid):
                stops[channel_split_id] = done[channel_split_id][-1]
        active = still
        if not active:
            break
    if stops:
        if len(set(stops.values())) == 1:
            k = next(iter(stops.values()))
            where, rest = f"embedding_dim={k}", f"{grid[grid.index(k) + 1]} to {grid[-1]}"
        else:
            where = "embedding_dim " + ", ".join(f"{k} (split {s})" for s, k in sorted(stops.items()))
            rest = f"up to {grid[-1]}"
        logger.info(
            f"Dimensionality: the grid stopped at {where} once {confirm_steps} consecutive values "
            f"reached {ratio:.0%} of the plateau. The rest of the grid ({rest}) was not fitted there. "
            f"dimensionality(embedding_dims=...) fits every value that it lists."
        )
    return new, done


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------

# The critic of dimensionality() when the caller names none. Its entry of ANALYSES reads it (Analysis.critic).
CRITIC = 'hybrid'
# How long a fit of dimensionality() trains when the caller sets neither number. A fit that stops early gives a curve
# that falls short of its plateau.
MAX_EPOCHS, PATIENCE = 500, 50


def analysis_defaults(params: Dict[str, Any], user_set: set, own: Mapping[str, Any], has_y: bool) -> Dict[str, Any]:
    """The settings that dimensionality() sets itself where the caller left them unset, declared once
    (analysis/analyses.py, ANALYSES) and applied wherever a configuration's settings are resolved: by engine.run for
    the call and here for each point of a grid, whose keys count as set. ``own`` are the settings of the analysis, and
    ``has_y`` says that the call has a signal Y."""
    out = {}
    if 'critic' not in user_set:
        out['critic'] = CRITIC
    if out.get('critic', params.get('critic')) == CRITIC and setting(params, 'norm_layer') == 'auto':
        # Layer norm stops the fits at k = d from stalling. It also divides out
        # each sample's scale. The reading is taken against a plateau measured
        # the same way.
        out['norm_layer'] = 'layer'
    if 'max_epochs' not in user_set:
        out['max_epochs'] = MAX_EPOCHS
    if 'patience' not in user_set:
        out['patience'] = PATIENCE
    if 'use_shared_encoder' not in user_set and _same_channels_twice(has_y, own):
        # The two views have the same channels, so one encoder reads both unless a setting asks for a second one.
        out['use_shared_encoder'] = not second_encoder_settings(params)
    return out


def dimensionality_steps(
    plan: RowPlan,
    settings: Dict[str, Any],
    *,
    has_y: bool,
    embedding_dims: Union[Sequence[int], str, None],
    n_restarts: int,
    plateau_fraction: float,
    reference_dim: Union[int, str, None],
    channel_split_method: str,
    n_channel_splits: Optional[int],
    temporal_lag: int,
    first_side_channels: Optional[Sequence[int]],
    confirm_steps: int,
    warn_restart_spread_above: float,
    warn_reference_held_out_shortfall_above: float,
    user_set_keys: set,
):
    """The MI against embedding dimension and the smallest dimension that carries it, as the steps of the runner:
    each round of the fit is one batch of tasks (:func:`_fit`), and a later round starts from the results of the
    earlier ones.

    The settings arrive resolved (:func:`neural_mi.analysis.analyses.analysis_settings`), with the defaults of
    :func:`neural_mi.dimensionality`, whose arguments they are.

    Parameters
    ----------
    plan : RowPlan
        The plan of the rows of the call. Every fit reads these rows (:func:`_views`). Without a signal Y,
        ``channel_split_method`` or ``first_side_channels`` splits X into two views.
    settings : dict
        The trainer's settings. ``embedding_dim`` is set by the analysis.
    has_y : bool
        Whether the call has a signal Y. The two views are then X and Y.
    embedding_dims : sequence of int or 'auto'
        The values of ``embedding_dim`` to fit. ``'auto'`` (or None) chooses the grid from the reference fit
        (:data:`GRID_REACH` and the constants after it), and each split stops once consecutive values confirm its
        reported dimension.
    n_restarts : int
        Networks trained at every ``embedding_dim`` of every split.
    plateau_fraction : float
        The fraction of the plateau the curve must reach.
    reference_dim : int or 'auto'
        The embedding dimension of the large reference fit. ``'auto'`` (or None) is 64, fitted again larger when
        its participation ratio comes close to that (:data:`REFERENCE_FILL` and :data:`REFIT_REACH`).
    channel_split_method : str
        How X is split without a signal Y.
    n_channel_splits : int, optional
        Random channel splits of X (5 by default). Only ``'random'`` draws more than one. No two of its splits
        divide the channels the same way.
    temporal_lag : int
        The lag of ``channel_split_method='lagged'``, in samples (:func:`lagged_streams`).
    first_side_channels : sequence of int, optional
        The channels of the first side, which select the split in place of ``channel_split_method``.
    confirm_steps : int
        Each split's default grid stops once this many consecutive values reach the threshold. The call warns
        when fewer values confirm a reported dimension.
    warn_restart_spread_above, warn_reference_held_out_shortfall_above : float
        Warn when restarts below the reported dimension differ by more than ``warn_restart_spread_above`` of the
        plateau, and when the held-out MI of the reference networks falls short of their training MI by more than
        ``warn_reference_held_out_shortfall_above`` of it.
    user_set_keys : set
        The keys of ``settings`` the caller set before defaults were filled, so that the defaults of the
        function apply only where the caller chose nothing.

    Returns
    -------
    fits : list of dict
        One training result per network, with ``channel_split_id``, ``embedding_dim``
        and ``repeat_id``.
    info : dict
        The reading and how it was reached: ``dimension_at_most`` (the median
        over splits), ``dimension_at_most_std``, ``dimension_at_most_per_split``,
        ``plateau_mi`` (per split, nats), ``embedding_dims`` (every value fitted),
        ``reference_dim``, ``participation_ratio_singular``, ``participation_ratio_eig``,
        ``plateau_fraction``, ``n_restarts`` and ``has_stopped_early`` (whether the
        grid of any split stopped before its last value).
    """
    params = dict(settings)
    user_set = set(user_set_keys)

    # The hybrid critic is the default of this analysis. A separable critic works with a
    # warning. engine.run refuses a critic without an embedding of each side before
    # any work (ANALYSES['dimensionality'].reads_embeddings).
    # A critic without an MLP head scores a pair by the dot product of the two embeddings (CRITICS).
    chosen = CRITICS.get(params.get('critic'))
    if 'critic' in user_set and chosen is not None and not chosen.has_mlp_head:
        warnings.warn(
            f"dimensionality() with Model(critic={params.get('critic')!r}) overstates the dimension. A "
            f"dot-product critic needs more embedding dimensions than the shared structure has. "
            f"The function defaults to Model(critic={CRITIC!r}).",
            UserWarning, stacklevel=user_stacklevel(),
        )
    own_settings = {'channel_split_method': channel_split_method, 'first_side_channels': first_side_channels}
    params.update(analysis_defaults(params, user_set, own_settings, has_y))
    if params.get('custom_critic') is None:
        for own in side_encoders(params).values():
            if own.custom is not None and not accepts_kwarg(own.custom, 'embedding_dim'):
                raise TypeError(
                    f"dimensionality() trains networks at several values of embedding_dim. Model({own.setting}="
                    f"{as_written(own.custom)}) takes no `embedding_dim`. Its __init__ must name `embedding_dim` or "
                    f"take **kwargs."
                )

    if has_y and n_channel_splits is not None:
        raise ValueError(
            "dimensionality(n_channel_splits=...) counts the random splits of the channels of `x` and applies "
            "without `y`. With `y` every fit compares `x` and `y`. dimensionality(n_restarts=...) sets the repeats."
        )
    # The other settings of the split of the channels are not read with `y`, and the call says so for each one that
    # the caller wrote.
    unread = [name for name in ('channel_split_method', 'temporal_lag', 'first_side_channels')
              if has_y and name in user_set]
    if unread:
        warn_ignored_settings(f"{listed_as([f'dimensionality({name}=...)' for name in unread])} (with `y` every fit "
                              f"compares `x` and `y` and splits no channels)")
    # The lag belongs to the lagged split. Another split does not read it, and the call says so.
    if not has_y and 'temporal_lag' in user_set and channel_split_method != 'lagged':
        warn_ignored_settings("dimensionality(temporal_lag=...) (dimensionality(channel_split_method='lagged') only)")
    if not has_y and first_side_channels is not None and channel_split_method == 'random' \
            and 'channel_split_method' in user_set:
        warn_ignored_settings("dimensionality(channel_split_method='random') (dimensionality(first_side_channels=...) "
                              "gives the one division of the channels)")
    if first_side_channels is not None and channel_split_method != 'random':
        raise ValueError(
            f"dimensionality(first_side_channels=...) gives one division of the channels of `x`. "
            f"dimensionality(channel_split_method='{channel_split_method}') gives another. A call takes one of "
            f"the two."
        )
    fixed = (f"dimensionality(first_side_channels={list(first_side_channels)})" if first_side_channels is not None
             else f"dimensionality(channel_split_method='{channel_split_method}')"
             if channel_split_method != 'random' else None)
    if not has_y and fixed is not None and n_channel_splits not in (None, 1):
        raise ValueError(
            f"{fixed} splits `x` the same way every time. dimensionality(n_channel_splits={n_channel_splits}) "
            f"would repeat one split. dimensionality(n_restarts=...) gives repeats, and "
            f"dimensionality(channel_split_method='random') gives several divisions of the channels."
        )

    # The two views of every split, and one held-out set for every fit of the call.
    pairs = _views(plan, params, channel_split_method, n_channel_splits or N_CHANNEL_SPLITS, first_side_channels,
                   splits_chosen=n_channel_splits is not None)
    n = len(plan)
    train_idx, test_idx = _get_or_create_shared_split(params, n, plan.rows().get('shifter') if plan.shift else None)
    lagged = (f" dimensionality(temporal_lag={temporal_lag}) leaves {n} {'row' if n == 1 else 'rows'}."
              if channel_split_method == 'lagged' and not has_y else '')
    check_training_rows(len(train_idx), n, setting(params, 'train_fraction'), lagged)
    if len(test_idx) == 0:
        raise InsufficientDataError(f"The fits of dimensionality() read {n} {'row' if n == 1 else 'rows'}, too few to "
                                    f"hold out rows and to train on the others.{lagged}")
    views = [(i, rows, {**p, 'train_indices': train_idx, 'test_indices': test_idx})
             for i, (rows, p) in enumerate(pairs)]
    split_ids = [v[0] for v in views]
    logger.info(f"Dimensionality: {len(views)} {'split' if len(views) == 1 else 'splits'}, {n_restarts} "
                f"{'restart' if n_restarts == 1 else 'restarts'} for each embedding_dim.")

    # 1. The reference fit: its participation ratio chooses the grid.
    reference_given = not _is_auto(reference_dim)
    reference_dim = int(reference_dim) if reference_given else REFERENCE_DIM
    if not _is_auto(embedding_dims) and max(int(k) for k in embedding_dims) >= reference_dim:
        raise ValueError(
            f"dimensionality(embedding_dims=...) reaches {max(int(k) for k in embedding_dims)}, "
            f"at or above the reference embedding_dim={reference_dim}. Every value on the grid "
            f"must be smaller than the reference. A larger dimensionality(reference_dim=...) makes room."
        )
    fits = yield from _fit(views, [reference_dim], n_restarts)
    pr = _median([f.get('participation_ratio_singular') for f in fits])
    if not reference_given and np.isfinite(pr) and GRID_REACH * pr >= REFERENCE_FILL * reference_dim:
        larger = int(math.ceil(REFIT_REACH * pr))
        logger.info(
            f"Dimensionality: the participation ratio of the reference fit ({pr:.1f}) is close to "
            f"its embedding_dim={reference_dim}. The reference is refitted at embedding_dim={larger}."
        )
        reference_dim = larger
        fits = yield from _fit(views, [reference_dim], n_restarts)
        pr = _median([f.get('participation_ratio_singular') for f in fits])
    reference_fits = list(fits)

    # 2. The grid, from small k upward.
    if not _is_auto(embedding_dims):
        grid = sorted({int(k) for k in embedding_dims})
        early_stop = False
    else:
        grid = [k for k in _default_grid(pr if np.isfinite(pr) else GRID_SMALL / GRID_REACH) if k < reference_dim]
        early_stop = True
    new, fitted = yield from _run_grid(views, grid, n_restarts, plateau_fraction, fits, early_stop, confirm_steps)
    fits += new
    planned = {s: list(grid) for s in split_ids}

    # 3. A default grid whose curve never reached the threshold is extended once, only for the splits
    # whose curve did not reach it. Every other split keeps the fits that it has.
    unsaturated = [s for s in split_ids
                   if _dimension(fits, reference_fits, s, plateau_fraction)[0] == reference_dim]
    if unsaturated and _is_auto(embedding_dims) and grid and grid[-1] + 1 < reference_dim:
        extra = [k for k in _log_grid(grid[-1] + 1, reference_dim - 1, GRID_POINTS) if k not in grid]
        logger.info(
            f"Dimensionality: the curve of split(s) {unsaturated} did not reach "
            f"{plateau_fraction:.0%} of its plateau by embedding_dim={grid[-1]}. Their grid is "
            f"extended over {extra}."
        )
        new, more = yield from _run_grid([v for v in views if v[0] in unsaturated], extra, n_restarts,
                                         plateau_fraction, fits, True, confirm_steps)
        fits += new
        for s in unsaturated:
            fitted[s] += more[s]
            planned[s] += extra
    has_stopped_early = any(len(fitted[s]) < len(planned[s]) for s in split_ids)

    # 4. The readings.
    readings, plateaus = {}, {}
    for s in split_ids:
        readings[s], plateaus[s] = _dimension(fits, reference_fits, s, plateau_fraction)
    reached = [k for k in readings.values() if k is not None]
    failed = [s for s in split_ids if not _best(fits, s)]
    if failed:
        warnings.warn(
            f"Dimensionality: every network of split(s) {failed} failed to train, so they have no reported "
            f"dimension.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    empty = [s for s, k in readings.items() if k is None and s not in failed]
    if empty:
        warnings.warn(
            f"Dimensionality: the views of split(s) {empty} share no information the estimator "
            f"can find, so they have no reported dimension. Either their curves stay at 0 or no reference "
            f"network of theirs has a held-out value that lies clearly above zero, given the noise of its curve and "
            f"the number of its held-out rows.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    below_reference = [s for s, k in readings.items() if k is not None and k >= reference_dim]
    if below_reference:
        warnings.warn(
            f"Dimensionality: the curve of split(s) {below_reference} reached {plateau_fraction:.0%} "
            f"of its plateau only at the reference embedding_dim={reference_dim}. The reported dimension "
            f"then equals the reference and bounds nothing below it. Pass dimensionality(embedding_dims=...) "
            f"that reach closer to the reference or a larger dimensionality(reference_dim=...).",
            UserWarning, stacklevel=user_stacklevel(),
        )
    _warn_if_unconfirmed(fits, fitted, readings, plateaus, reference_dim, plateau_fraction, confirm_steps)
    _warn_about_fits(fits, reference_fits, readings, plateaus, params, warn_restart_spread_above, warn_reference_held_out_shortfall_above)
    _warn_if_near_ceiling(reference_fits, setting(settings, 'warn_ceiling_fraction_above'), settings)

    info = {
        'dimension_at_most': _median_reading(reached),
        'dimension_at_most_std': float(np.std(reached, ddof=1)) if len(reached) > 1 else None,
        'dimension_at_most_per_split': readings,
        'plateau_mi': plateaus,
        'embedding_dims': sorted(set().union(*fitted.values()) | {reference_dim}),
        'reference_dim': reference_dim,
        'participation_ratio_singular': pr,
        'participation_ratio_eig': _median([f.get('participation_ratio_eig') for f in reference_fits]),
        'plateau_fraction': plateau_fraction,
        'n_restarts': n_restarts,
        'has_stopped_early': bool(has_stopped_early),
    }
    # A grid on a log scale skips values, so the message names the next smaller value that was fitted.
    below = next_smaller_fitted(info['dimension_at_most'], info['embedding_dims'])
    if below is None:
        logger.info(f"--- Dimensionality: {reported_dimension(info['dimension_at_most'])} ---")
    else:
        logger.info(f"--- Dimensionality: {reported_dimension(info['dimension_at_most'])}. The next "
                    f"smaller embedding_dim that was fitted is {below}. ---")
    return fits, info


def _median(values) -> float:
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if values else math.nan


def _median_reading(readings: List[int]):
    if not readings:
        return None
    median = float(np.median(readings))
    return int(median) if median.is_integer() else median


def _warn_if_unconfirmed(fits, fitted: Dict[int, List[int]], readings, plateaus, reference_dim: int,
                         ratio: float, confirm_steps: int) -> None:
    """Warn when the grid values from a reported dimension on do not confirm it: the best restart at one
    of the next values falls below the threshold again, or the grid ends before ``confirm_steps`` values."""
    falls, short = [], []
    for s, k in readings.items():
        if k is None or k >= reference_dim:
            continue
        best = _best(fits, s)
        after = [q for q in sorted(fitted[s]) if q >= k][:confirm_steps]
        # A value whose restarts all failed to train has no value, so it neither confirms nor falls.
        if any(q in best and best[q] < ratio * plateaus[s] for q in after):
            falls.append(s)
        elif len(after) < confirm_steps:
            short.append(s)
    if falls:
        warnings.warn(
            f"Dimensionality: for split(s) {falls}, the best restart at the reported dimension reaches "
            f"{ratio:.0%} of the plateau, but at one of the next {confirm_steps - 1} values of "
            f"embedding_dim the best restart falls below that share again. One restart that came out "
            f"high may have set the reported dimension. Raise dimensionality(n_restarts=...) and check the curve "
            f"with result.plot().",
            UserWarning, stacklevel=user_stacklevel(),
        )
    if short:
        warnings.warn(
            f"Dimensionality: the reported dimension of split(s) {short} is among the last "
            f"{confirm_steps - 1} values of the grid, so fewer than "
            f"dimensionality(confirm_steps={confirm_steps}) values in a row confirm it. Pass "
            f"dimensionality(embedding_dims=...) that reach further beyond it.",
            UserWarning, stacklevel=user_stacklevel(),
        )


def _warn_about_fits(fits, reference_fits, readings, plateaus, params, warn_restart_spread_above: float,
                     warn_reference_held_out_shortfall_above: float) -> None:
    """The warnings about the fits behind a reading."""
    scale, units = mi_report_units(params)
    # Restarts that disagree below the reported dimension.
    spread = []
    for s, reading in readings.items():
        if reading is None:
            continue
        for k in sorted({int(f['embedding_dim']) for f in fits if f['channel_split_id'] == s and f['embedding_dim'] < reading}):
            values = [f['train_mi'] for f in fits
                      if f['channel_split_id'] == s and f['embedding_dim'] == k and _has_a_value(f)]
            if len(values) > 1 and max(values) - min(values) > warn_restart_spread_above * plateaus[s]:
                spread.append(k)
    if spread:
        warnings.warn(
            f"Dimensionality: the restarts at embedding_dim {sorted(set(spread))} below the reported "
            f"dimension differ by more than dimensionality(warn_restart_spread_above={warn_restart_spread_above:g}) of the plateau. The curve "
            f"uses the best restart at each value. Raise dimensionality(n_restarts=...) if the best one may also "
            f"have settled short of a direction.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    # Reference networks whose held-out MI lies well below their training MI: too few samples for the
    # information per dimension, and the reported dimension may be too high. The two medians
    # describe the same networks. Where the reference networks found nothing, both are noise around 0 and the split has
    # no dimension.
    for s in plateaus:
        reference = [f for f in reference_fits if f['channel_split_id'] == s]
        if _found_nothing(reference):
            continue
        held_out = _median([f.get('test_mi') for f in reference])
        trained = _median([f.get('train_mi') for f in reference])
        if held_out_falls_short(trained, held_out, warn_reference_held_out_shortfall_above):
            warnings.warn(
                f"Dimensionality: at the reference fit the held-out MI ({held_out * scale:.3f} {units}) "
                f"falls short of the training MI of the same networks ({trained * scale:.3f} {units}) "
                f"by more than dimensionality(warn_reference_held_out_shortfall_above="
                f"{warn_reference_held_out_shortfall_above:g}) of it. "
                f"The data hold few samples for the information each dimension carries. The reported "
                f"dimension may then be too high, although it still bounds the dimension from above. "
                f"More data make it tighter.",
                UserWarning, stacklevel=user_stacklevel(),
            )
            break


def check_dimensionality_settings(call) -> None:
    """An encoder of another form for the second half of one recording, reported. The type, the bounds, the words and
    the items of each setting come from its declaration (analysis/analyses.py, ANALYSES), and the check of the values of
    a call reads them (``validation.check_values``)."""
    # Without a signal Y the two sides are two halves of one recording. An encoder that differs between them is
    # allowed and reported, because it is usually unintended. With Y the two sides are two signals, and each can have
    # an encoder of its own, as in mi().
    if call.data('y') is not None:
        return
    # The settings of the call are read first and then those of every configuration of its grid. The call warns once.
    for params in (call.settings, *grid_settings(call.settings, call.grid, SECOND_ENCODER_SETTINGS)):
        given = second_encoder_settings(params)
        if given:
            warnings.warn(
                f"Model({given[0]}=...) was set for dimensionality(). Its two "
                f"sides are two halves of the same recording. An encoder that differs "
                f"between the halves makes the curve hard to interpret. Leave the settings of the second half "
                f"unset unless you mean the halves to be encoded differently.",
                UserWarning, stacklevel=user_stacklevel()
            )
            return


# ---------------------------------------------------------------------------
# The producer of dimensionality() and its settings
# ---------------------------------------------------------------------------

def produce_dimensionality(plan, settings, grid, *, ctx, to_bits):
    """One curve of MI against embedding dimension per configuration.

    A repeat is one network: a restart at one embedding dimension of one split.
    Each ``dataframe`` row is one split and one embedding dimension, carrying
    the best restart (``best_restart_mi``) and the curve (``mi_running_max``), the running
    maximum of the best restarts over increasing dimension.
    """
    dim_kwargs, user_set = ctx['dim_kwargs'], set(ctx['user_set_keys'])
    configs, _ = split_grid(grid)
    config_keys = [k for k in (grid or {}) if k != 'repeat_id']
    scale, _ = units_of(to_bits)
    rows, details = [], {}
    for cid, cfg in enumerate(configs):
        params = with_model_labels(merge_grid_values(settings, cfg), **network_labels(grid, cid))
        fits, info = yield from dimensionality_steps(plan, params, has_y=ctx['has_y'],
                                                     user_set_keys=user_set | set(cfg), **dim_kwargs)
        best = {s: _best(fits, s) for s in {f['channel_split_id'] for f in fits}}
        curves = {s: _curve(b) for s, b in best.items()}
        entry = dict(info, plateau_mi={s: v * scale for s, v in info['plateau_mi'].items()})
        embeddings = {}
        for f in fits:
            s, k, r = f['channel_split_id'], int(f['embedding_dim']), f['repeat_id']
            values = convert_record(network_values(f), to_bits)
            rows.append({'config_id': cid, **{c: cfg.get(c) for c in config_keys},
                         'channel_split_id': s, 'embedding_dim': k, 'repeat_id': r,
                         'estimate': values.get('train_mi'), **values,
                         # A k whose restarts all failed to train has no value on the curve.
                         'best_restart_mi': best[s].get(k, math.nan) * scale,
                         'mi_running_max': curves[s].get(k, math.nan) * scale})
            found = embedding_values(f)
            if found:
                embeddings[(s, k, r)] = found
        if embeddings:
            entry['embeddings'] = embeddings
            at_bound = {}
            for s, k in info['dimension_at_most_per_split'].items():
                fits_at = [f for f in fits if f['channel_split_id'] == s and int(f['embedding_dim']) == k
                           and _has_a_value(f)]
                if fits_at:
                    top = max(fits_at, key=lambda f: f['train_mi'])
                    at_bound[s] = embeddings.get((s, k, top['repeat_id']))
            entry['embeddings_at_reported_dim'] = at_bound
        details[cid] = entry
    rows.sort(key=lambda row: (row['config_id'], row['channel_split_id'], row['embedding_dim'], row['repeat_id']))
    return produced(rows, details, config_keys,
                     mean_cols=('test_mi', 'participation_ratio_eig', 'participation_ratio_singular'),
                     first_cols=('best_restart_mi', 'mi_running_max'))


def networks_per_estimate(settings: Mapping[str, Any], has_y: bool, n_channels: int) -> Tuple[int, bool]:
    """The networks that one estimate of dimensionality() trains, and whether that number is exact: ``n_restarts``
    networks at the reference dimension and at every value of ``embedding_dims`` of every split (:func:`n_splits`).
    With ``embedding_dims='auto'`` the grid comes from the reference fit. With ``reference_dim='auto'`` the reference
    can be fitted a second time. The number is a lower bound in both cases. ``settings`` are the resolved settings of
    the analysis (analysis.analyses.networks_of). ``has_y`` says that the call has a signal Y, and ``n_channels``
    gives the channels of X."""
    dims = settings['embedding_dims']
    # 'auto' leaves the grid to the reference fit.
    dims = None if dims is None or isinstance(dims, str) else dims
    count = (settings['n_restarts'] * (1 + (len({int(k) for k in dims}) if dims is not None else 0))
             * n_splits(settings, has_y, n_channels))
    return count, dims is not None and not _is_auto(settings['reference_dim'])


def prepare_dimensionality(call) -> Dict[str, Any]:
    return {'dim_kwargs': dict(call.analysis_settings), 'user_set_keys': call.set_by_caller,
            'has_y': call.data('y') is not None}

