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

A large reference fit runs first. The participation ratio of its cross-covariance
spectrum chooses the grid of ``k``. Its MI is part of the plateau the grid is
judged against. See ``THEORY.md``.
"""
import math
import warnings
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from neural_mi.analysis.assemble import convert_record, embedding_values, network_values
from neural_mi.analysis.estimate import _produced, grid_tasks, pair_plan, stream_records
from neural_mi.analysis.grid import merge_grid_values, split_grid
from neural_mi.units import NATS_TO_BITS
from neural_mi.defaults import setting
from neural_mi.analysis.runner import run_tasks
from neural_mi.seeds import generator as seed_generator, network_seed
from neural_mi.models.io import with_model_labels
from neural_mi.messages import logger, user_stacklevel
from neural_mi.data.rows import warn_if_random_split_leaks
from neural_mi.models.embeddings import ENCODERS
from neural_mi.training.epochs import held_out_falls_short
from neural_mi.units import mi_report_units
from neural_mi.data.arrays import _ensure_cpu
from neural_mi.data.plan import TermRows
from neural_mi.data.rows import PAIR
from neural_mi.data.rows import row_geometry
from neural_mi.training.split import create_blocked_split, create_random_split
from neural_mi.results import next_smaller_fitted

# How the function chooses the sizes that it fits when the call leaves embedding_dims and reference_dim to it
# (reference/THEORY.md). The default grid ends at GRID_REACH times the participation ratio of the reference fit,
# because the ratio can fall below the true dimension. It holds every size up to GRID_SMALL when it ends there,
# every size up to GRID_MEDIUM when it ends there, and else GRID_POINTS sizes on a log scale. The extension of a
# grid has GRID_POINTS sizes on a log scale as well. When the default grid would end at REFERENCE_FILL of the size
# of the reference or above, the reference is fitted again at REFIT_REACH times the participation ratio.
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
                          base_params: Optional[Dict[str, Any]]) -> None:
    """Warn when the reference fits' held-out MI is close to its evaluation ceiling. The threshold is
    ``Evaluation(warn_ceiling_fraction_above=...)``, which every call reads.

    The ceiling is the trainer's: the log of the held-out rows in one block of the evaluation, which is
    smaller than the log of all the held-out rows when they are scored in several blocks.
    """
    pairs = []
    for f in fits:
        if f.get('test_mi') is None or not f.get('test_eval_rows'):
            continue
        block = -(-int(f['test_eval_rows']) // int(f.get('n_test_eval_blocks') or 1))
        if block >= 2:
            pairs.append((f['test_mi'], math.log(block)))
    if not pairs:
        return
    test_mi = float(np.mean([p[0] for p in pairs]))
    ceiling = float(np.mean([p[1] for p in pairs]))
    if test_mi >= warn_ceiling_fraction_above * ceiling:
        scale, units = mi_report_units(base_params)
        warnings.warn(
            f"Dimensionality: the reference fits' MI ({test_mi * scale:.3f} {units}) is near its "
            f"evaluation ceiling ({ceiling * scale:.3f} {units}, the log of the held-out rows that one "
            f"evaluation scores). The ceiling may have set the plateau. Raise max_eval_rows.",
            UserWarning, stacklevel=user_stacklevel(),
        )


# ---------------------------------------------------------------------------
# Views: the pair of inputs each fit compares
# ---------------------------------------------------------------------------

def _n_samples_for_shared_split(x_data, y_data, analysis_params: Dict[str, Any]) -> int:
    """Number of rows the shared train/test split is computed over: the rows of the plan of the pair
    (:func:`neural_mi.analysis.estimate.pair_plan`), the rows given or those that each fit windows from
    raw streams."""
    return len(pair_plan(x_data, y_data, analysis_params))


def _get_or_create_shared_split(analysis_params: Dict[str, Any], n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    """One train/test split shared by every fit of the call.

    Every value of ``k`` and every restart then trains on the same training rows
    and is scored on the same held-out set. A fit scores a subset of up to
    ``max_eval_rows`` held-out rows of its own when the set is larger.
    Explicit ``train_indices``/``test_indices`` are used as given.
    Otherwise the split comes from the trainer's own splitting code, drawn from
    the call's seed (neural_mi/seeds.py).
    """
    existing_train = analysis_params.get('train_indices')
    if existing_train is not None:
        return existing_train, analysis_params.get('test_indices')

    split_method = setting(analysis_params, 'split_method')
    train_fraction = setting(analysis_params, 'train_fraction')
    rows = row_geometry(analysis_params)
    # The split draws from a generator of the call's seed, as the trainer draws from its own (training/split.py).
    rng = np.random.RandomState(network_seed(setting(analysis_params, 'random_seed'), 0, 'held-out rows'))
    if split_method == 'random':
        if rows is not None and rows.overlapping:
            warn_if_random_split_leaks(rows)
        return create_random_split(n_samples, train_fraction, rng)
    n_test_blocks = setting(analysis_params, 'n_test_blocks')
    gap_fraction = setting(analysis_params, 'split_gap_fraction')
    geometry = {'span': rows.span, 'step': rows.step} if rows is not None else {}
    return create_blocked_split(n_samples, train_fraction, n_test_blocks, rng, gap_fraction=gap_fraction,
                                **geometry)


def _distinct_orders(n_channels: int, n_channel_splits: int, seed, splits_chosen: bool) -> List[np.ndarray]:
    """Random channel orders whose first ``n_channels // 2`` channels form ``n_channel_splits`` different pairs of
    halves, or every possible pair when the channels allow fewer. A repeated pair would count one split
    twice in the median and the spread over splits."""
    half = n_channels // 2
    possible = math.comb(n_channels, half) // (2 if 2 * half == n_channels else 1)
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


def _take(data, channels):
    """The channels ``channels`` of X: the spike trains of a list of neurons, or axis 1 of an array."""
    if isinstance(data, list):
        return [data[int(i)] for i in channels]
    return data[:, channels, ...]


def _described(data) -> str:
    """The size of X or of a half of X in a message."""
    return f"{len(data)} spike trains" if isinstance(data, list) else f"the shape {tuple(data.shape)}"


def _halves(x, params: Dict[str, Any], channel_split_method: str, n_channel_splits: int,
            first_side_channels: Optional[Sequence[int]] = None, temporal_lag: Optional[int] = None,
            shared_chosen: bool = False, splits_chosen: bool = False) -> List[Tuple[Any, Any, Dict[str, Any]]]:
    """The two halves of X for each split as records of the stream X (:class:`neural_mi.data.plan.Stream`), with
    the parameters that fit them (:func:`_data_halves`). A half keeps the clock, the processor and the settings of
    X. The lagged split pairs each sample of X with the sample temporal_lag samples later, so both halves keep the
    times of the first half, and the row of a time pairs the sample of X at that time with the later sample."""
    pairs = _data_halves(x.data, params, channel_split_method, n_channel_splits, first_side_channels, temporal_lag,
                         shared_chosen, splits_chosen)
    lagged = channel_split_method == 'lagged' and first_side_channels is None
    clock = x.time[:-temporal_lag] if lagged and x.time is not None else x.time
    return [(replace(x, data=a, time=clock), replace(x, data=b, time=clock), p) for a, b, p in pairs]


def _data_halves(x_data: torch.Tensor, params: Dict[str, Any], channel_split_method: str, n_channel_splits: int,
                 first_side_channels: Optional[Sequence[int]] = None, temporal_lag: Optional[int] = None,
                 shared_chosen: bool = False,
                 splits_chosen: bool = False) -> List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]:
    """The two halves of the data of X for each split, with the parameters that fit them.

    A list of ``first_side_channels`` gives one split: those channels against the other ones. Otherwise only
    ``'random'`` draws a new channel assignment per split, and no two of its splits divide the channels the same
    way. Every other method has one fixed assignment and so gives one split. ``shared_chosen`` and
    ``splits_chosen`` are whether the user set ``use_shared_encoder`` and ``n_channel_splits``, as opposed to the
    defaults of the function. X is an array or a list of spike trains, one for each neuron. A half of a list is a
    list of its neurons.
    """
    spikes = isinstance(x_data, list)
    n_channels = len(x_data) if spikes else x_data.shape[1]

    def width(part):
        return len(part) if isinstance(part, list) else int(np.prod(part.shape[1:]))

    def unequal(a, b, by):
        # Halves of different sizes cannot share one encoder. Turning off a shared
        # encoder the user asked for warns; turning off the default of the function only logs.
        if setting(params, 'use_shared_encoder') and width(a) != width(b):
            text = (f"{by} produced unequal halves "
                    f"(X: {_described(a)}, Y: {_described(b)}). use_shared_encoder=True needs "
                    f"equal halves and is turned off for this run.")
            if shared_chosen:
                warnings.warn(text, UserWarning, stacklevel=user_stacklevel())
            else:
                logger.info(text)
            return {**params, 'use_shared_encoder': False}
        return params

    if first_side_channels is not None:
        first = list(first_side_channels)
        if not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) and 0 <= i < n_channels
                   for i in first):
            raise ValueError(f"first_side_channels must hold channel indices from 0 to {n_channels - 1}. "
                             f"It got {first}.")
        if not first:
            raise ValueError("first_side_channels is empty and leaves the first side empty.")
        second = sorted(set(range(n_channels)) - set(first))
        if not second:
            raise ValueError("first_side_channels holds every channel and leaves the second side empty.")
        x_a, x_b = _take(x_data, first), _take(x_data, second)
        return [(x_a, x_b, unequal(x_a, x_b, f"first_side_channels={first}"))]

    by = f"channel_split_method='{channel_split_method}'"
    if channel_split_method == 'lagged':
        lag = temporal_lag
        if not isinstance(lag, (int, np.integer)) or isinstance(lag, bool) or lag < 1:
            raise ValueError(f"temporal_lag must be a whole number of 1 or more, got {lag!r}.")
        if spikes:
            raise ValueError("channel_split_method='lagged' pairs each sample of X with the sample temporal_lag "
                             "samples later. Spike times have no samples, so the lagged split needs a continuous "
                             "signal or rows built already.")
        x_a, x_b = x_data[:-lag, ...], x_data[lag:, ...]
        logger.info(f"The lagged split at temporal_lag={lag}: {x_a.shape[0]} aligned sample pairs.")
        return [(x_a, x_b, params)]

    if channel_split_method in ('random', 'spatial'):
        if n_channels < 2:
            raise ValueError(f"{by} needs at least 2 channels. X has {_described(x_data)}.")
        half = n_channels // 2
        orders = (_distinct_orders(n_channels, n_channel_splits, setting(params, 'random_seed'), splits_chosen)
                  if channel_split_method == 'random' else [np.arange(n_channels)])
        out = []
        for order in orders:
            x_a, x_b = _take(x_data, order[:half]), _take(x_data, order[half:])
            out.append((x_a, x_b, unequal(x_a, x_b, by)))
        return out

    # The image splits.
    if spikes or x_data.ndim != 4:
        raise ValueError(
            f"channel_split_method='{channel_split_method}' requires 4-D input (N, C, H, W). "
            f"X has {_described(x_data)}. "
            "For 3-D or 2-D data, use channel_split_method='random' or 'spatial' to "
            "split along the channel axis instead."
        )
    H, W = x_data.shape[2], x_data.shape[3]
    if channel_split_method in ('horizontal', 'row_interleaved') and H < 2:
        raise ValueError(f"channel_split_method='{channel_split_method}' requires H >= 2, got H={H}.")
    if channel_split_method in ('vertical', 'column_interleaved') and W < 2:
        raise ValueError(f"channel_split_method='{channel_split_method}' requires W >= 2, got W={W}.")
    if channel_split_method == 'horizontal':
        x_a, x_b = x_data[:, :, :H // 2, :], x_data[:, :, H // 2:, :]
    elif channel_split_method == 'vertical':
        x_a, x_b = x_data[:, :, :, :W // 2], x_data[:, :, :, W // 2:]
    elif channel_split_method == 'row_interleaved':
        x_a, x_b = x_data[:, :, 0::2, :], x_data[:, :, 1::2, :]
    elif channel_split_method == 'column_interleaved':
        x_a, x_b = x_data[:, :, :, 0::2], x_data[:, :, :, 1::2]
    else:  # diagonal or antidiagonal: triangular pixel masks
        embedding_model = setting(params, 'encoder')
        if getattr(ENCODERS.get(str(embedding_model).lower()), 'needs_rectangular_input', False):
            raise ValueError(
                f"channel_split_method='{channel_split_method}' produces irregularly-shaped triangular "
                f"pixel subsets that cannot be represented as rectangular (N, C, H, W) "
                f"tensors. encoder='{embedding_model}' requires rectangular 2-D spatial "
                "input. Use encoder='mlp' for geometric diagonal splits."
            )
        rows = torch.arange(H, device=x_data.device).unsqueeze(1)
        cols = torch.arange(W, device=x_data.device).unsqueeze(0)
        if channel_split_method == 'diagonal':
            mask_a, mask_b = (rows <= cols).reshape(-1), (rows > cols).reshape(-1)
        else:
            mask_a, mask_b = (rows + cols <= W - 1).reshape(-1), (rows + cols > W - 1).reshape(-1)
        flat = x_data.reshape(x_data.shape[0], x_data.shape[1], -1)
        x_a, x_b = flat[:, :, mask_a], flat[:, :, mask_b]
    return [(x_a, x_b, unequal(x_a, x_b, by))]


# ---------------------------------------------------------------------------
# The grid of k
# ---------------------------------------------------------------------------

def _log_grid(low: int, high: int, n: int) -> List[int]:
    """About ``n`` integers from ``low`` to ``high``, evenly spaced on a log scale."""
    if high <= low:
        return [int(low)]
    return sorted({int(round(v)) for v in np.geomspace(low, high, n)})


def _default_grid(pr: float) -> List[int]:
    """The first grid of k, reaching GRID_REACH times the reference fit's participation ratio: every k up to
    GRID_SMALL or GRID_MEDIUM, or GRID_POINTS values on a log scale beyond that, with a message when it goes past
    GRID_SMALL. The ratio can fall below the true dimension, and the reach leaves room for that."""
    reach = GRID_REACH * pr
    if reach <= GRID_SMALL:
        return list(range(1, GRID_SMALL + 1))
    if reach <= GRID_MEDIUM:
        logger.info(
            f"Dimensionality: the grid runs over embedding_dim 1 to {GRID_MEDIUM} because the "
            f"reference fit has a participation ratio of {pr:.1f}. Pass embedding_dims to choose "
            f"the grid.")
        return list(range(1, GRID_MEDIUM + 1))
    top = int(math.ceil(reach))
    grid = _log_grid(1, top, GRID_POINTS)
    logger.info(
        f"Dimensionality: the grid runs over {len(grid)} values of embedding_dim from 1 to {top} "
        f"on a log scale ({grid}) because the reference fit has a participation ratio of "
        f"{pr:.1f}. Pass embedding_dims as a list or a range for a finer grid.")
    return grid


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _fit(views: List[Tuple[int, Any, Any, Dict[str, Any]]], ks: Sequence[int], n_restarts: int,
         n_workers: int) -> List[Dict[str, Any]]:
    """Train ``n_restarts`` networks at every k of every view, all in one list of tasks. Each view is the
    plan of its pair (:func:`neural_mi.analysis.estimate.pair_plan`): rows built already, or raw streams that
    each task windows."""
    tasks = []
    for channel_split_id, x_a, x_b, params in views:
        labelled = with_model_labels(params, channel_split_id=channel_split_id)
        rows = TermRows(pair_plan(x_a, x_b, labelled), PAIR)
        grid = {'embedding_dim': list(ks), 'repeat_id': list(range(n_restarts))}
        for task in grid_tasks(rows, labelled, grid):
            # A restart is a repeat (its repeat_id), and each split and k is a role
            # of its own, so every fit draws independently (neural_mi/seeds.py).
            tasks.append(replace(task, settings={**task.settings, 'channel_split_id': channel_split_id},
                                 role=f"split{channel_split_id}dim{task.settings['embedding_dim']}"))
    return run_tasks(tasks, n_workers=n_workers, desc="Dimensionality",
                     show_progress=setting(views[0][3], 'show_progress')) if tasks else []


def _best(fits: List[Dict[str, Any]], channel_split_id: int) -> Dict[int, float]:
    """The best restart's training-side MI at each k of one split, in nats. A restart that failed to train has
    no value (NaN), so a k whose restarts all failed has no entry."""
    best: Dict[int, float] = {}
    for f in fits:
        if f['channel_split_id'] == channel_split_id and f.get('train_mi') is not None and not math.isnan(f['train_mi']):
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


def _confirmed(best: Dict[int, float], order: Sequence[int], threshold: float,
               confirm_steps: int) -> Optional[int]:
    """The first k of ``confirm_steps`` consecutive grid values at the threshold, if any."""
    run = 0
    for i, k in enumerate(order):
        run = run + 1 if best.get(k, -math.inf) >= threshold else 0
        if run == confirm_steps:
            return order[i - confirm_steps + 1]
    return None


def _run_grid(views, grid: List[int], n_restarts: int, n_workers: int, ratio: float,
              fits: List[Dict[str, Any]], early_stop: bool,
              confirm_steps: int) -> Tuple[List[Dict[str, Any]], Dict[int, List[int]]]:
    """Fit the grid from small k upward, ``confirm_steps`` values at a time, and return the new fits with
    the values that each split fitted. With ``early_stop``, a split stops once ``confirm_steps``
    consecutive values reach the threshold, so its fits are the ones a call with that split alone makes."""
    if not early_stop:
        return _fit(views, grid, n_restarts, n_workers), {v[0]: list(grid) for v in views}
    new, done, stops, active = [], {v[0]: [] for v in views}, {}, list(views)
    for start in range(0, len(grid), confirm_steps):
        wave = grid[start:start + confirm_steps]
        new += _fit(active, wave, n_restarts, n_workers)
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
            f"Pass embedding_dims to fit every value."
        )
    return new, done


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------

def analysis_defaults(params: Dict[str, Any], user_set: set, has_y: bool) -> Dict[str, Any]:
    """The settings that dimensionality() sets itself where the caller left them unset, declared once
    (analysis/modes.py, MODES) and applied wherever a configuration's settings are resolved: by run() for
    the call and here for each point of a grid, whose keys count as set."""
    out = {}
    if 'critic' not in user_set:
        out['critic'] = 'hybrid'
    if out.get('critic', params.get('critic')) == 'hybrid' and setting(params, 'norm_layer') == 'auto':
        # Layer norm stops the fits at k = d from stalling. It also divides out
        # each sample's scale. The reading is taken against a plateau measured
        # the same way.
        out['norm_layer'] = 'layer'
    if 'max_epochs' not in user_set:
        out['max_epochs'] = 500
    if 'patience' not in user_set:
        out['patience'] = 50
    if 'use_shared_encoder' not in user_set:
        # Two halves of one recording can share an encoder; X and Y need not.
        out['use_shared_encoder'] = not has_y
    return out


def run_dimensionality_analysis(
    x_data: torch.Tensor,
    base_params: Dict[str, Any],
    y_data: Optional[torch.Tensor] = None,
    *,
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
    n_workers: int,
    user_set_keys: set,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The MI against embedding dimension and the smallest dimension that carries it.

    The settings arrive resolved (:func:`neural_mi.analysis.modes.analysis_settings`), with the defaults of
    :func:`neural_mi.dimensionality`, whose arguments they are.

    Parameters
    ----------
    x_data : torch.Tensor
        X. Without ``y_data`` it is split into two halves by ``channel_split_method`` or
        ``first_side_channels``.
    base_params : dict
        The trainer's settings. ``embedding_dim`` is set by the analysis.
    y_data : torch.Tensor, optional
        Y. When given, the two views are X and Y.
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
        How X is split when ``y_data`` is not given.
    n_channel_splits : int, optional
        Random channel splits of X (5 by default). Only ``'random'`` draws more than one. No two of its splits
        divide the channels the same way.
    temporal_lag : int
        The lag of ``channel_split_method='lagged'``.
    first_side_channels : sequence of int, optional
        The channels of the first side, which select the split in place of ``channel_split_method``.
    confirm_steps : int
        Each split's default grid stops once this many consecutive values reach the threshold. The call warns
        when fewer values confirm a reported dimension.
    warn_restart_spread_above, warn_reference_held_out_shortfall_above : float
        Warn when restarts below the reported dimension differ by more than ``warn_restart_spread_above`` of the
        plateau, and when the held-out MI of the reference networks falls short of their training MI by more than
        ``warn_reference_held_out_shortfall_above`` of it.
    n_workers : int
        Worker processes for the fits.
    user_set_keys : set
        The keys of ``base_params`` the caller set before defaults were filled, so that the defaults of the
        function apply only where the caller chose nothing.

    Returns
    -------
    fits : list of dict
        One training result per network, with ``channel_split_id``, ``embedding_dim``
        and ``repeat_id``.
    info : dict
        The reading and how it was reached: ``dimension_at_most`` (the median
        over splits), ``dimension_at_most_std``, ``dimension_at_most_per_split``,
        ``plateau`` (per split, nats), ``embedding_dims`` (every value fitted),
        ``reference_dim``, ``participation_ratio_singular``, ``participation_ratio_eig``, ``plateau_fraction`` (the value of ``plateau_fraction``),
        ``n_restarts`` and ``has_stopped_early`` (whether the grid of any split
        stopped before its last value).
    """
    params = dict(base_params)
    user_set = set(user_set_keys)

    # The hybrid critic is the default of this analysis. A separable critic works with a
    # warning. run() refuses a critic without an embedding of each side before
    # any work (MODES['dimensionality'].reads_embeddings).
    if 'critic' in user_set and params.get('critic') == 'separable':
        warnings.warn(
            "dimensionality() with critic='separable' overstates the dimension. A "
            "dot-product critic needs more embedding dimensions than the shared structure has. "
            "The function defaults to 'hybrid'.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    params.update(analysis_defaults(params, user_set, y_data is not None))

    if y_data is not None and n_channel_splits is not None:
        raise ValueError(
            "n_channel_splits counts the random splits of the channels of X and applies without y. With y "
            "every fit compares X and Y. n_restarts sets the repeats."
        )
    if y_data is None and channel_split_method not in SPLIT_METHODS:
        raise ValueError(f"Unknown channel_split_method: '{channel_split_method}'. Expected one of: {list(SPLIT_METHODS)}.")
    if first_side_channels is not None and channel_split_method != 'random':
        raise ValueError(
            f"first_side_channels gives one division of the channels of X. "
            f"channel_split_method='{channel_split_method}' gives another. A call takes one of the two."
        )
    fixed = (f"first_side_channels={list(first_side_channels)}" if first_side_channels is not None
             else f"channel_split_method='{channel_split_method}'" if channel_split_method != 'random' else None)
    if y_data is None and fixed is not None and n_channel_splits not in (None, 1):
        raise ValueError(
            f"{fixed} splits X the same way every time. n_channel_splits={n_channel_splits} "
            f"would repeat one split. Use n_restarts for repeats or channel_split_method='random' for "
            f"several channel assignments."
        )

    # The two views of every split.
    if y_data is not None:
        pairs = [(x_data, y_data, params)]
    else:
        pairs = _halves(x_data, params, channel_split_method, n_channel_splits or 5, first_side_channels, temporal_lag,
                        'use_shared_encoder' in user_set,
                        splits_chosen=n_channel_splits is not None)
    # One held-out set for every fit of the call.
    first_a, first_b, _ = pairs[0]
    n_rows = _n_samples_for_shared_split(first_a, first_b if y_data is not None else None, params)
    train_idx, test_idx = _get_or_create_shared_split(params, n_rows)
    views = [(i, replace(a, data=_ensure_cpu(a.data)), replace(b, data=_ensure_cpu(b.data)),
              {**p, 'train_indices': train_idx, 'test_indices': test_idx})
             for i, (a, b, p) in enumerate(pairs)]
    split_ids = [v[0] for v in views]
    logger.info(f"Dimensionality: {len(views)} split(s), {n_restarts} restart(s) per embedding_dim.")

    # 1. The reference fit: its participation ratio chooses the grid.
    reference_given = not _is_auto(reference_dim)
    reference_dim = int(reference_dim) if reference_given else 64
    if not _is_auto(embedding_dims) and max(int(k) for k in embedding_dims) >= reference_dim:
        raise ValueError(
            f"embedding_dims reaches {max(int(k) for k in embedding_dims)}, "
            f"at or above the reference embedding_dim={reference_dim}. Every value on the grid "
            f"must be smaller than the reference. Pass a larger reference_dim."
        )
    fits = _fit(views, [reference_dim], n_restarts, n_workers)
    pr = _median([f.get('participation_ratio_singular') for f in fits])
    if not reference_given and np.isfinite(pr) and GRID_REACH * pr >= REFERENCE_FILL * reference_dim:
        larger = int(math.ceil(REFIT_REACH * pr))
        logger.info(
            f"Dimensionality: the participation ratio of the reference fit ({pr:.1f}) is close to "
            f"its embedding_dim={reference_dim}. The reference is refitted at embedding_dim={larger}."
        )
        reference_dim = larger
        fits = _fit(views, [reference_dim], n_restarts, n_workers)
        pr = _median([f.get('participation_ratio_singular') for f in fits])
    reference_fits = list(fits)

    # 2. The grid, from small k upward.
    if not _is_auto(embedding_dims):
        grid = sorted({int(k) for k in embedding_dims})
        early_stop = False
    else:
        grid = [k for k in _default_grid(pr if np.isfinite(pr) else GRID_SMALL / GRID_REACH) if k < reference_dim]
        early_stop = True
    new, fitted = _run_grid(views, grid, n_restarts, n_workers, plateau_fraction, fits, early_stop,
                            confirm_steps)
    fits += new
    planned = {s: list(grid) for s in split_ids}

    # 3. A default grid whose curve never reached the threshold is extended once, only for the splits
    # whose curve did not reach it. The fits of every other split stay those of a call with that split alone.
    unsaturated = [s for s in split_ids
                   if _reading(_best(fits, s), plateau_fraction)[0] == reference_dim]
    if unsaturated and _is_auto(embedding_dims) and grid and grid[-1] + 1 < reference_dim:
        extra = [k for k in _log_grid(grid[-1] + 1, reference_dim - 1, GRID_POINTS) if k not in grid]
        logger.info(
            f"Dimensionality: the curve of split(s) {unsaturated} did not reach "
            f"{plateau_fraction:.0%} of its plateau by embedding_dim={grid[-1]}. Their grid is "
            f"extended over {extra}."
        )
        new, more = _run_grid([v for v in views if v[0] in unsaturated], extra, n_restarts, n_workers,
                              plateau_fraction, fits, True, confirm_steps)
        fits += new
        for s in unsaturated:
            fitted[s] += more[s]
            planned[s] += extra
    has_stopped_early = any(len(fitted[s]) < len(planned[s]) for s in split_ids)

    # 4. The readings.
    readings, plateaus = {}, {}
    for s in split_ids:
        readings[s], plateaus[s] = _reading(_best(fits, s), plateau_fraction)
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
            f"can find. Their curves stay at 0, so they have no reported dimension.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    below_reference = [s for s, k in readings.items() if k is not None and k >= reference_dim]
    if below_reference:
        warnings.warn(
            f"Dimensionality: the curve of split(s) {below_reference} reached {plateau_fraction:.0%} "
            f"of its plateau only at the reference embedding_dim={reference_dim}. The reported dimension "
            f"then equals the reference and bounds nothing below it. Pass embedding_dims that reach closer to "
            f"the reference or a larger reference_dim.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    _warn_if_unconfirmed(fits, fitted, readings, plateaus, reference_dim, plateau_fraction, confirm_steps)
    _warn_about_fits(fits, reference_fits, readings, plateaus, params, warn_restart_spread_above, warn_reference_held_out_shortfall_above)
    _warn_if_near_ceiling(reference_fits, setting(base_params, 'warn_ceiling_fraction_above'), base_params)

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
        logger.info(f"--- Dimensionality: at most {info['dimension_at_most']} embedding dimensions ---")
    else:
        logger.info(f"--- Dimensionality: at most {info['dimension_at_most']} embedding dimensions. The next "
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
            f"high may have set the reported dimension. Raise n_restarts, and check the curve with "
            f"result.plot().",
            UserWarning, stacklevel=user_stacklevel(),
        )
    if short:
        warnings.warn(
            f"Dimensionality: the reported dimension of split(s) {short} is among the last "
            f"{confirm_steps - 1} values of the grid, so fewer than "
            f"confirm_steps={confirm_steps} values in a row confirm it. Pass "
            f"embedding_dims that reach further beyond it.",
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
                      if f['channel_split_id'] == s and f['embedding_dim'] == k and f.get('train_mi') is not None]
            if len(values) > 1 and max(values) - min(values) > warn_restart_spread_above * plateaus[s]:
                spread.append(k)
    if spread:
        warnings.warn(
            f"Dimensionality: the restarts at embedding_dim {sorted(set(spread))} below the reported "
            f"dimension differ by more than dimensionality(warn_restart_spread_above={warn_restart_spread_above:g}) of the plateau. The curve "
            f"uses the best restart at each value. Raise n_restarts if the best one may also have settled short "
            f"of a direction.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    # Reference networks whose held-out MI lies well below their training MI: too few samples for the
    # information per dimension, and the reported dimension may be too high. The two medians
    # describe the same networks.
    for s in plateaus:
        reference = [f for f in reference_fits if f['channel_split_id'] == s]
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
    """The counts and the grid, refused where they were passed, and a Y-side encoder reported."""
    for key in ('n_channel_splits', 'n_restarts'):
        n = call.analysis_settings.get(key)
        if n is not None and (not isinstance(n, (int, np.integer))
                              or isinstance(n, bool) or n < 1):
            raise ValueError(f"{key} must be a whole number of 1 or more, got {n!r}.")
    ratio = call.analysis_settings.get('plateau_fraction')
    if ratio is not None and not (0 < ratio <= 1):
        raise ValueError(f"plateau_fraction must lie in (0, 1], got {ratio!r}.")
    ref = call.analysis_settings.get('reference_dim')
    if not _is_auto(ref) and (not isinstance(ref, (int, np.integer))
                              or isinstance(ref, bool) or ref < 2):
        raise ValueError(f"reference_dim must be 'auto' or a whole number of 2 or more, got {ref!r}.")
    dims = call.analysis_settings.get('embedding_dims')
    if not _is_auto(dims):
        if isinstance(dims, str):
            raise ValueError(f"embedding_dims must be 'auto' or a list of whole numbers of 1 or more, got {dims!r}.")
        dims = list(dims)
        bad = [k for k in dims if not isinstance(k, (int, np.integer))
               or isinstance(k, bool) or k < 1]
        if not dims or bad:
            raise ValueError(
                f"embedding_dims must hold whole numbers of 1 or more, got {dims!r}."
            )

    # The two sides of dimensionality() are two halves of one recording. An
    # encoder that differs between them is allowed and reported, because
    # it is usually unintended.
    _bp = call.settings
    _y_side = [k for k in ('encoder_y', 'custom_encoder_y',
                           'hidden_dim_y', 'n_layers_y', 'embedding_dim_y')
               if _bp.get(k) is not None]
    if _y_side:
        warnings.warn(
            f"{_y_side[0]} was set for dimensionality(). Its two "
            f"sides are two halves of the same recording. An encoder that differs "
            f"between the halves makes the curve hard to interpret. Leave the Y "
            f"overrides unset unless you mean the halves to be encoded differently.",
            UserWarning, stacklevel=user_stacklevel()
        )


# ---------------------------------------------------------------------------
# The producer of dimensionality() and its settings
# ---------------------------------------------------------------------------

def produce_dimensionality(plan, base_params, grid, *, ctx, to_bits, n_workers):
    """One curve of MI against embedding dimension per configuration.

    A repeat is one network: a restart at one embedding dimension of one split.
    Each ``dataframe`` row is one split and one embedding dimension, carrying
    the best restart (``best_restart_mi``) and the curve (``mi_running_max``), the running
    maximum of the best restarts over increasing dimension.
    """
    x, y = stream_records(plan)
    dim_kwargs, user_set = ctx['dim_kwargs'], set(ctx['user_set_keys'])
    configs, _ = split_grid(grid)
    config_keys = [k for k in (grid or {}) if k != 'repeat_id']
    scale = NATS_TO_BITS if to_bits else 1.0
    rows, details = [], {}
    for cid, cfg in enumerate(configs):
        params = merge_grid_values(base_params, cfg)
        fits, info = run_dimensionality_analysis(x, params, y_data=y, n_workers=n_workers,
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
                         'estimate': 0.0 if f.get('is_all_negative') else values.get('train_mi'), **values,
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
                fits_at = [f for f in fits if f['channel_split_id'] == s and int(f['embedding_dim']) == k]
                if fits_at:
                    top = max(fits_at, key=lambda f: f.get('train_mi') or -math.inf)
                    at_bound[s] = embeddings.get((s, k, top['repeat_id']))
            entry['embeddings_at_reported_dim'] = at_bound
        details[cid] = entry
    rows.sort(key=lambda row: (row['config_id'], row['channel_split_id'], row['embedding_dim'], row['repeat_id']))
    return _produced(rows, details, config_keys,
                     mean_cols=('test_mi', 'participation_ratio_eig', 'participation_ratio_singular'),
                     first_cols=('best_restart_mi', 'mi_running_max'))


def networks_per_estimate(settings: Mapping[str, Any]) -> Tuple[int, bool]:
    """The networks that one estimate of dimensionality() trains, and whether that number is exact: ``n_restarts``
    networks at the reference dimension and at every value of ``embedding_dims`` of every split. With
    ``embedding_dims='auto'`` the grid comes from the reference fit, so the number is then a lower bound.
    ``settings`` are the resolved settings of the analysis (analysis.modes.networks_of)."""
    dims = settings['embedding_dims']
    # 'auto' leaves the grid to the reference fit.
    dims = None if dims is None or isinstance(dims, str) else dims
    count = settings['n_restarts'] * (1 + (len(dims) if dims is not None else 0)) * (settings['n_channel_splits'] or 1)
    return count, dims is not None


def _prepare_dimensionality(call) -> Dict[str, Any]:
    return {'dim_kwargs': dict(call.analysis_settings), 'user_set_keys': call.set_by_caller}

