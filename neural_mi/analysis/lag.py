# neural_mi/analysis/lag.py
"""The lag analysis: the estimate of a quantity with X moved in time against the other streams.

:func:`lag_plans` gives the plan of every lag of a range. Each lag is then one estimate of the quantity
(neural_mi/analysis/modes.py, ``estimates``), plain or with the rigorous correction.
"""
import warnings
from collections import OrderedDict
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from neural_mi.analysis.estimate import Part, _plan_of, estimates
from neural_mi.data.plan import RowPlan
from neural_mi.models.io import with_model_labels
from neural_mi.messages import logger, user_stacklevel


def _shift_data(x_data: Any, y_data: Any, lag: int,
                x_processor_type: Optional[str], y_processor_type: str,
                sample_rate: Optional[float] = None) -> tuple:
    """X and Y with X moved against Y by ``lag`` (:func:`_shift_streams`)."""
    shifted = _shift_streams({'x': x_data, 'y': y_data}, {'x': x_processor_type, 'y': y_processor_type}, lag,
                             sample_rate=sample_rate)
    return shifted['x'], shifted['y']


def _as_array(data):
    if torch.is_tensor(data):
        return data.detach().cpu().numpy()
    return data if isinstance(data, np.ndarray) else np.array(data)


def _lag_in_samples(lag, kind: Optional[str], shape, sample_rate: Optional[float]) -> int:
    """The lag as an index offset along axis 0 of an array stream of ``kind``.

    Pre-processed data (``kind`` None) has no sample rate, so the lag is an index offset whose unit follows the
    array's shape: timepoints for 1-D and 2-D input, windows for 3-D input. The 3-D case warns, since the lag
    there means ``lag * step_size`` timepoints. A continuous or categorical stream reads the lag in seconds when
    ``sample_rate`` is given and as samples otherwise, and the second case warns.
    """
    if kind is None:
        if len(shape) >= 3:
            warnings.warn(
                f"Lag on pre-processed data with shape {tuple(shape)}. Axis 0 counts "
                f"windows. lag={lag} shifts by {lag} windows ({lag} x step_size "
                f"timepoints). Pass unwindowed data with "
                f"processing=Processing(x='continuous', ...) for a lag in timepoints.",
                UserWarning, stacklevel=user_stacklevel()
            )
        else:
            logger.info(
                f"Lag on pre-processed data with shape {tuple(shape)}. Axis 0 counts "
                f"timepoints and lag={lag} shifts by {lag} samples."
            )
        return int(lag)
    if kind not in ('continuous', 'categorical'):
        raise ValueError(
            f"_shift_data cannot apply a lag to y_processor_type={kind!r}. "
            f"Expected 'spike', 'continuous', 'categorical' or None (pre-processed). "
            f"Returning the data unshifted would report a lag analysis that never "
            f"applied a lag."
        )
    if sample_rate is not None:
        return int(round(lag * sample_rate))
    warnings.warn(
        f"Lag units for '{kind}' data are ambiguous without a sample_rate. "
        f"Treating lag={lag} as samples (index offset). "
        f"To specify lag in seconds, set 'sample_rate' in Processing(x_params=...). "
        f"Spike data always use seconds. Mixing processor types without "
        f"sample_rate gives inconsistent lag scales.",
        UserWarning, stacklevel=user_stacklevel()
    )
    return int(lag)


def _shift_streams(streams: Dict[str, Any], kinds: Dict[str, Optional[str]], lag,
                   sample_rate: Optional[float] = None) -> Dict[str, Any]:
    """The streams with X moved against every other stream by ``lag``.

    For ``lag > 0`` X at time t is paired with the other streams at time t + lag, so Y is compared against its
    own future relative to X. ``kinds`` gives each stream's processor: ``'spike'``, ``'continuous'``,
    ``'categorical'`` or None for rows built already. A lag is in seconds for spike streams. For the other
    streams it is in seconds when ``sample_rate`` is given and an index offset otherwise (:func:`_lag_in_samples`).

    A spike X beside a stream that holds no spike times moves its own spike times forward by ``lag``, and the
    other streams stay as they are. Otherwise X stays where it is in time. The spike times of the other streams
    move back by ``lag``. The array streams are cut so that their sample i + lag meets sample i of X, and X loses
    its last samples (or its first samples for a negative lag). An array cut at its start moves the origin of
    X, so with a negative lag the spike streams beside array streams keep their times.

    Any lag assumes axis 0 is in time order. It cannot be verified here. On rows in no order a shift breaks the
    pairing, which gives the full MI at lag 0 and roughly zero elsewhere.
    """
    others = [name for name in streams if name != 'x']
    out = dict(streams)
    if kinds['x'] == 'spike' and any(kinds[name] != 'spike' for name in others):
        named = ', '.join(f"{name.upper()} '{kinds[name]}'" for name in others)
        logger.info(f"Mixed-modality lag with X 'spike' and {named}. X's spike times are shifted by +{lag}s and "
                    f"the other streams stay at their original times.")
        out['x'] = [spikes + lag for spikes in streams['x']]
        return out
    spiking = [name for name in others if kinds[name] == 'spike']
    arrays = [name for name in others if kinds[name] != 'spike']
    if kinds['x'] != 'spike' and spiking:
        logger.info(f"Mixed-modality lag with {', '.join(name.upper() for name in spiking)} 'spike' and X "
                    f"'{kinds['x']}'. The spike times are shifted by -{lag}s and X stays at its original times.")
    samples = (_lag_in_samples(lag, kinds[arrays[0]], np.shape(streams['x']), sample_rate) if arrays else 0)
    for name in spiking:
        if not (arrays and samples < 0):
            out[name] = [spikes - lag for spikes in streams[name]]
    if not arrays or samples == 0:
        return out
    out['x'] = _as_array(streams['x'])[:-samples] if samples > 0 else _as_array(streams['x'])[-samples:]
    for name in arrays:
        data = _as_array(streams[name])
        out[name] = data[samples:] if samples > 0 else data[:samples]
    return out


def _n_items(data) -> int:
    """The number of samples, windows or spike trains of a stream."""
    return data.shape[0] if hasattr(data, 'shape') else len(data)


def lag_plans(plan: RowPlan, params: Dict[str, Any], lag_range, equalize_n: bool) -> List[Tuple[Any, RowPlan]]:
    """The plan of every lag of ``lag_range``, in its order: the streams of ``plan`` with X moved against every
    other stream (:func:`_shift_streams`).

    With ``equalize_n`` every lag keeps the first items of each stream, as many as the lag with the fewest has.
    The plan of a lag keeps the processors, the shift and the row geometry of ``plan``.
    """
    kinds = {name: stream.processor for name, stream in plan.streams.items()}
    params_x = params.get('processor_params_x') or {}
    sample_rate = params_x.get('sample_rate', (params.get('processor_params_y') or {}).get('sample_rate'))
    if sample_rate is not None:
        logger.info(f"Lag units: seconds (sample_rate={sample_rate} Hz). "
                    f"Lag range [{min(lag_range)}, {max(lag_range)}]s = "
                    f"[{int(round(min(lag_range)*sample_rate))}, "
                    f"{int(round(max(lag_range)*sample_rate))}] samples.")
    elif all(kind == 'spike' for kind in kinds.values()):
        logger.info("Lag units: seconds (the lags of a spike stream are in seconds).")
    else:
        logger.info("Lag units: samples (no sample_rate provided).")
    data = {name: stream.data for name, stream in plan.streams.items()}
    shifted = {lag: _shift_streams(data, kinds, lag, sample_rate=sample_rate) for lag in lag_range}
    if equalize_n:
        least = min(_n_items(streams['x']) for streams in shifted.values())
        logger.info(f"equalize_n=True: truncating all lags to {least} samples "
                    f"(limited by the largest lag in the range).")
        shifted = {lag: {name: values[:least] for name, values in streams.items()} for lag, streams in shifted.items()}
    return [(lag, RowPlan(OrderedDict((name, replace(stream, data=shifted[lag][name]))
                                      for name, stream in plan.streams.items()),
                          shift=plan.shift, row_geometry=plan.row_geometry, phases=plan.phases, kinds=plan.kinds))
            for lag in lag_range]


def check_lag_settings(call) -> None:
    """lag_range entries must be numeric (int for sample lags, float for time lags)."""
    lr = call.mode_settings.get('lag_range')
    if lr is not None:
        items = list(lr)
        non_numeric = [x for x in items
                       if not isinstance(x, (int, float, np.integer, np.floating))]
        if non_numeric:
            raise ValueError(
                f"lag_range entries must all be numeric. Non-numeric "
                f"values: {non_numeric[:5]}{'...' if len(non_numeric) > 5 else ''}. "
                f"Use range(-10, 11), a list of integers or np.arange(...) for "
                f"time-based lags (for example spike trains)."
            )


# ---------------------------------------------------------------------------
# The producer of mode='lag' and its settings
# ---------------------------------------------------------------------------

def produce_lag(mode, x, y, w, base_params, grid, *, ctx, to_bits, n_workers):
    """mode='lag': the estimate of the call's quantity at every lag of ``lag_range``, plain or with the rigorous
    correction, for every configuration and repeat (:func:`estimates`). X moves against the other streams
    (:func:`neural_mi.analysis.lag.lag_plans`)."""
    kind = ctx['quantity']
    parts = [Part(plan, with_model_labels({**base_params, 'lag': lag}, lag=lag), {'lag': lag})
             for lag, plan in lag_plans(_plan_of(x, y, base_params), base_params, ctx['lag_range'],
                                        bool(ctx.get('equalize_n')))]
    produced = estimates(parts, kind, grid, ctx, to_bits=to_bits, n_workers=n_workers)
    if ctx.get('rigorous') is None and len(kind.terms) == 1:
        produced['first_cols'] = ['n_windows_built']
    return produced


def _prepare_lag(call) -> Dict[str, Any]:
    return {'lag_range': call.mode_settings['lag_range'], 'equalize_n': call.mode_settings['equalize_n']}

