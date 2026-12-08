# neural_mi/analysis/pairwise.py
"""Estimates a pairwise mutual information matrix across channel pairs.

**Self-pairwise** (x_data only): estimates MI between every unique pair of
channels ``(i, j)`` with ``i < j`` inside *x_data*. Each pair is estimated
once, and the returned ``mi_matrix`` is written symmetrically, so both
``[i, j]`` and ``[j, i]`` carry the value and the matrix needs no mirroring
by the caller. The diagonal is left at zero, since a channel's MI with itself
is not estimated.

**Cross-pairwise** (x_data + y_data): estimates MI between every channel of
*x_data* and every channel of *y_data*, producing a full ``(n_ch_x × n_ch_y)``
matrix.

Each pair is one estimate of the quantity of the call (neural_mi/analysis/modes.py, ``estimates``), plain or
with the rigorous correction. :func:`pair_plans` gives the plan of every pair.

.. note::
   Each channel pair here trains a full neural MI estimator. For
   single-time-bin channels (no temporal structure within the window) this is
   more expensive and higher-variance than a classical (e.g. correlation- or
   histogram-based) estimator would be. Left as-is since neural estimation is
   what generalizes across modalities; consider a classical estimator instead
   if you know your channels are single-time-bin and need speed.
"""
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from neural_mi.analysis.estimate import Part, _streams_of, estimates, pair_plan
from neural_mi.models.io import with_model_labels
from neural_mi.data.plan import RowPlan, Stream, select_channels
from neural_mi.messages import logger


def _n_channels_of(data) -> int:
    """Channel count for any of the three accepted `x_data`/`y_data` shapes."""
    return len(data) if isinstance(data, list) else data.shape[1]


def pair_plans(x_data, y_data, params: Dict[str, Any], pairs: Optional[List[Tuple[int, int]]] = None,
               w: Optional[Stream] = None) -> Tuple[List[Tuple[int, int, RowPlan]], Tuple[int, int], bool]:
    """The plan of every channel pair: one channel of X and one channel of Y, with the stream ``w`` whole.

    Without Y the pairs are channels of X, each unique pair ``(i, j)`` with ``i < j`` once. With Y they are every
    channel of X with every channel of Y. ``pairs`` lists the pairs to estimate instead, in its order. The data
    of X and Y are raw ``(n_samples, n_channels)`` arrays, rows built already ``(n_samples, n_channels,
    window_size)`` or lists of spike-time arrays, one per neuron. Returns the plans of the pairs, the shape of
    the matrix and whether X and Y are two signals.
    """
    if not (isinstance(x_data, list) or (hasattr(x_data, 'ndim') and x_data.ndim in (2, 3))):
        raise ValueError(
            "mode='pairwise' expects x_data of shape (n_samples, n_channels, window_size), "
            "raw (n_samples, n_channels) or a list of per-neuron spike-time arrays. "
            f"Got {type(x_data).__name__}"
            + (f" with shape {tuple(x_data.shape)}." if hasattr(x_data, 'shape') else ".")
        )
    cross = y_data is not None
    if cross:
        same_kind = (isinstance(x_data, list) and isinstance(y_data, list)) or (
            hasattr(x_data, 'ndim') and hasattr(y_data, 'ndim') and x_data.ndim == y_data.ndim)
        if not same_kind:
            raise ValueError(
                "x_data and y_data must both be raw (n_samples, n_channels), both "
                "already-windowed (n_samples, n_channels, window_size) or both a "
                "list of per-neuron spike-time arrays."
            )
        shape = (_n_channels_of(x_data), _n_channels_of(y_data))
        if pairs is None:
            pairs = [(i, j) for i in range(shape[0]) for j in range(shape[1])]
        logger.info(f"Pairwise MI (cross): estimating {len(pairs)} pairs ({shape[0]} × {shape[1]} channels)...")
    else:
        n_channels = _n_channels_of(x_data)
        if n_channels < 2:
            raise ValueError(
                f"Pairwise MI requires at least 2 channels, got n_channels={n_channels}."
            )
        shape = (n_channels, n_channels)
        if pairs is None:
            pairs = [(i, j) for i in range(n_channels) for j in range(i + 1, n_channels)]
        logger.info(f"Pairwise MI (self): estimating {len(pairs)} channel pairs across {n_channels} channels...")
    # One plan of the whole pair. Each channel pair reads the plan of its two channels.
    whole = pair_plan(x_data, y_data if cross else x_data, params)
    plans = []
    for i, j in pairs:
        streams = OrderedDict(x=select_channels(whole.streams['x'], [i]))
        if w is not None:
            streams['w'] = w
        streams['y'] = select_channels(whole.streams['y'], [j])
        plans.append((i, j, RowPlan(streams, shift=whole.shift, phases=whole.phases)))
    return plans, shape, cross


# ---------------------------------------------------------------------------
# The producer of mode='pairwise' and its settings
# ---------------------------------------------------------------------------

def produce_pairwise(mode, x, y, w, base_params, grid, *, ctx, to_bits, n_workers):
    """mode='pairwise': the estimate of the call's quantity for every channel pair, plain or with the rigorous
    correction, for every configuration and repeat (:func:`estimates`). A stream W stays whole in every pair.

    ``details[config_id]['mi_matrix']`` holds the mean over the repeats of each pair. Without Y the matrix of a
    quantity that does not depend on the order of its two signals is mirrored. A quantity that does, such as
    transfer entropy, is estimated from the channel with the smaller index to the other one and is not mirrored.
    """
    kind = ctx['quantity']
    x_data, y_data = _streams_of(x, y)
    plans, shape, cross = pair_plans(x_data, y_data, base_params, ctx.get('pairs'),
                                     w=x.streams.get('w') if isinstance(x, RowPlan) else None)
    parts = [Part(plan, with_model_labels(base_params, ch_x=i, ch_y=j), {'ch_x': i, 'ch_y': j})
             for i, j, plan in plans]
    produced = estimates(parts, kind, grid, ctx, to_bits=to_bits, n_workers=n_workers)
    names_x, names_y = ctx.get('channel_names_x'), ctx.get('channel_names_y')
    for cid, entry in produced['details'].items():
        matrix = np.zeros(shape)
        for i, j, _ in plans:
            values = [row['mi'] for row in produced['rows']
                      if row['config_id'] == cid and row['ch_x'] == i and row['ch_y'] == j and row['mi'] is not None]
            matrix[i, j] = float(np.mean(values)) if values else float('nan')
            if not cross and kind.reverse is None:
                matrix[j, i] = matrix[i, j]
        entry.update(mi_matrix=matrix, n_channels=shape if cross else shape[0])
        if cross:
            if names_x is not None:
                entry['variable_names_y'] = list(names_x)[:shape[0]]
            if names_y is not None:
                entry['variable_names_x'] = list(names_y)[:shape[1]]
        elif names_x is not None:
            entry['variable_names_x'] = list(names_x)[:shape[0]]
            entry['variable_names_y'] = list(names_x)[:shape[0]]
    if ctx.get('rigorous') is None and len(kind.terms) == 1:
        produced['first_cols'] = ['eval_size']
    return produced


def _prepare_pairwise(call) -> Dict[str, Any]:
    return {'pairs': call.mode_settings.get('pairs'), 'channel_names_x': call.labels.get('channel_names_x'),
            'channel_names_y': call.labels.get('channel_names_y')}

