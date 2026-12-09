# neural_mi/analysis/lag.py
"""The shift of a lag: X moved in time against the other streams.

A lag of a call is a key of the grid (``lag=[...]`` of a function, or ``sweep_grid={'lag': [...]}``). The engine
shifts the streams of each lag with :func:`_shift_streams` and prepares the data of each lag apart
(``engine._lagged_streams``).
"""
import warnings
from typing import Any, Dict, Optional

import numpy as np
import torch

from neural_mi.config import SIGNALS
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
                f"timepoints). Pass the recording itself with a window of the call, as in "
                f"mi(x, y, window_size=..., lag=...), for a lag in timepoints.",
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
        f"Lag units of a {kind} signal are ambiguous without a sample_rate. "
        f"Treating lag={lag} as samples (index offset). "
        f"To specify lag in seconds, give the signal a sample_rate, as in "
        f"nmi.{SIGNALS[kind].__name__}(data, sample_rate=...). Spike times always use seconds. "
        f"Mixing kinds of signal without a sample_rate gives inconsistent lag scales.",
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
