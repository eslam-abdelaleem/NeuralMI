# neural_mi/analysis/lag.py
"""Implements the 'lag' analysis workflow for finding time-delayed relationships.

This module contains the `run_lag_analysis` function, which orchestrates the
process of estimating mutual information between two variables, X and Y, across
a range of specified time lags using the nonlinear cross-correlation method.
"""
import warnings
from typing import List, Dict, Any, Optional

import numpy as np
import torch

from neural_mi.analysis.grid import _product, merge_grid_values
from neural_mi.analysis.estimate import pair_plan
from neural_mi.analysis.runner import run_tasks
from neural_mi.data.plan import PAIR, TermRows
from neural_mi.messages import logger, user_stacklevel
from neural_mi.models.io import with_model_labels
from neural_mi.defaults import setting, stream_processing


def _shift_data(x_data: Any, y_data: Any, lag: int,
                x_processor_type: Optional[str], y_processor_type: str,
                sample_rate: Optional[float] = None) -> tuple:
    """Shifts data to apply a time lag between X and Y.

    Sign convention (shared by every branch below): for ``lag > 0``, Y is
    compared against its own future relative to X (X's early samples are
    paired with Y's later samples).

    Parameters
    ----------
    x_data : array-like
        Data for variable X.
    y_data : array-like
        Data for variable Y.
    lag : int or float
        The lag value. For 'spike' data, always seconds. For 'continuous'/
        'categorical' data, seconds if `sample_rate` is given, otherwise a raw
        sample-index offset. For pre-processed data (``y_processor_type`` is
        ``None``) always an index offset along axis 0, whose unit follows the
        array's shape: timepoints for 1-D/2-D input, **windows** for 3-D
        pre-windowed input. The 3-D case warns, since ``lag`` there means
        ``lag * step_size`` timepoints.

        Any lag assumes axis 0 is in time order. ``None`` means "already
        prepared, do not window", not "IID", so that assumption usually holds
        for a pre-processed recording and is the reason lagging static data is
        meaningful at all. It cannot be verified here; on genuinely unordered
        rows a shift simply breaks the pairing, giving full MI at lag 0 and
        roughly zero elsewhere.
    x_processor_type : str, optional
        X's processor type: one of 'continuous', 'categorical', 'spike', or
        None. Only consulted to detect the mixed-modality case (spike paired
        with non-spike); when both sides are non-spike, only
        `y_processor_type` determines how the shift is applied (both arrays
        get the same array-index treatment regardless of which specific
        non-spike type each one is).
    y_processor_type : str or None
        Y's processor type: one of 'continuous', 'categorical', 'spike', or
        ``None`` for pre-processed static data. Any other value raises instead of
        returning the data unshifted. A lag analysis that silently applied no
        lag would report a flat profile that looks like a real negative result.

    Raises
    ------
    ValueError
        If ``y_processor_type`` is not one of the recognised values.
    sample_rate : float, optional
        Samples per second for continuous/categorical data. If provided, lag is
        interpreted as seconds and converted to samples. If None, lag is treated
        as a raw sample-index offset and a warning is emitted, since the unit is
        then ambiguous relative to spike data (always seconds).
    """
    x_is_spike = x_processor_type == 'spike'
    y_is_spike = y_processor_type == 'spike'

    if x_is_spike and not y_is_spike:
        # Mixed modality: spike-X, non-spike-Y. Shift X's spike times forward
        # by `lag` (instead of shifting Y, which isn't spike data and has no
        # per-event timestamps to offset) -- this keeps the lag>0="Y is in
        # the future" convention: advancing X's clock by `lag` is equivalent
        # to comparing X's past against Y's present.
        logger.info(
            f"Mixed-modality lag with X 'spike' and Y '{y_processor_type}'. X's spike "
            f"times are shifted by +{lag}s and Y stays at its original times."
        )
        x_shifted = [spikes + lag for spikes in x_data]
        return x_shifted, y_data

    if y_is_spike:
        # Y is spike (X may be spike too, or non-spike -- either way only Y's
        # spike times need shifting; X is unaffected in both sub-cases).
        if not x_is_spike:
            logger.info(
                f"Mixed-modality lag with Y 'spike' and X '{x_processor_type}'. Y's spike "
                f"times are shifted by -{lag}s and X stays at its original times."
            )
        y_shifted = [spikes - lag for spikes in y_data]
        return x_data, y_shifted

    if y_processor_type in ('continuous', 'categorical') or y_processor_type is None:
        # `None` means pre-processed static data (create_single_dataset's
        # convention). It shifts along the same axis as the windowed types,
        # but the *unit* of that axis depends on what the caller supplied,
        # so it is resolved from ndim below instead of assumed.
        # Convert to numpy if needed
        if torch.is_tensor(x_data):
            x_data = x_data.detach().cpu().numpy()
        elif not isinstance(x_data, np.ndarray):
            x_data = np.array(x_data)

        if torch.is_tensor(y_data):
            y_data = y_data.detach().cpu().numpy()
        elif not isinstance(y_data, np.ndarray):
            y_data = np.array(y_data)

        if y_processor_type is None:
            # Static (pre-processed) data. There is no sample_rate to convert
            # with, so the lag is an index offset by construction. What that
            # index *means* depends on the array's shape, and the two cases
            # carry different units -- so name the unit instead of guess
            # silently. This mirrors how the sample_rate ambiguity above is
            # handled: pick the documented reading and say so.
            if x_data.ndim >= 3:
                warnings.warn(
                    f"Lag on pre-processed data with shape {x_data.shape}. Axis 0 counts "
                    f"windows. lag={lag} shifts by {lag} windows ({lag} x step_size "
                    f"timepoints). Pass unwindowed data with "
                    f"processing=Processing(x='continuous', ...) for a lag in timepoints.",
                    UserWarning, stacklevel=user_stacklevel()
                )
            else:
                logger.info(
                    f"Lag on pre-processed data with shape {x_data.shape}. Axis 0 counts "
                    f"timepoints and lag={lag} shifts by {lag} samples."
                )
            lag_samples = int(lag)
        elif sample_rate is not None:
            # Lag provided in seconds, convert to samples
            lag_samples = int(round(lag * sample_rate))
        else:
            # No sample_rate given: treat lag as a raw sample-index offset, but warn
            warnings.warn(
                f"Lag units for '{y_processor_type}' data are ambiguous without a sample_rate. "
                f"Treating lag={lag} as samples (index offset). "
                f"To specify lag in seconds, set 'sample_rate' in Processing(x_params=...). "
                f"Spike data always use seconds. Mixing processor types without "
                f"sample_rate gives inconsistent lag scales.",
                UserWarning, stacklevel=user_stacklevel()
            )
            lag_samples = int(lag)

        # Slice axis 0 only, so 1-D (which StaticDataset accepts), 2-D and 3-D
        # data are all handled.
        if lag_samples == 0:
            return x_data, y_data
        elif lag_samples > 0:
            # y is in the future of x
            return x_data[:-lag_samples], y_data[lag_samples:]
        else:
            # y is in the past of x
            return x_data[-lag_samples:], y_data[:lag_samples]

    raise ValueError(
        f"_shift_data cannot apply a lag to y_processor_type={y_processor_type!r}. "
        f"Expected 'spike', 'continuous', 'categorical' or None (pre-processed). "
        f"Returning the data unshifted would report a lag analysis that never "
        f"applied a lag."
    )


def run_lag_analysis(
    x_data: Any,
    y_data: Any,
    base_params: Dict[str, Any],
    lag_range: range,
    sweep_grid: Optional[Dict[str, Any]] = None,
    n_workers: int = 1,
    equalize_n: bool = False,
) -> List[Dict[str, Any]]:
    """
    Estimates MI across a range of lags via nonlinear cross-correlation.

    This function iterates through each specified lag, manually shifts the y_data
    relative to x_data, and then runs a full, independent MI estimation for that
    specific lag. This process is parallelized across `n_workers`.

    Parameters
    ----------
    x_data : Any
        The raw data for variable X.
    y_data : Any
        The raw data for variable Y.
    base_params : Dict[str, Any]
        A dictionary of fixed parameters for the MI estimator's trainer.
    lag_range : range
        A range of integer lags to test.
    sweep_grid : dict, optional
        An optional dictionary of other hyperparameters to sweep over, such as
        `{'run_id': range(5)}`.
    n_workers : int, optional
        The number of parallel processes to use for the analysis.
    equalize_n : bool, optional
        If True, will equalize the number of samples in each task by truncating according to the smallest.

    Returns
    -------
    List[Dict[str, Any]]
        A list of result dictionaries from all the runs in the sweep.
    """
    all_tasks = []

    proc_type_x = base_params.get('processor_type_x')
    params_x = base_params.get('processor_params_x') or {}
    proc_type_y, params_y = stream_processing(base_params.get('processor_type_y'),
                                              base_params.get('processor_params_y'), proc_type_x, params_x, y_data)

    # Infer sample_rate from processor_params to resolve unit ambiguity
    sample_rate = params_x.get('sample_rate', None)
    if sample_rate is None:
        sample_rate = (params_y or {}).get('sample_rate', None)

    # run() refuses a grid over 'lag', which the mode sets itself.
    other_sweep_grid = sweep_grid.copy() if sweep_grid is not None else {}

    param_combinations = _product(other_sweep_grid or {})

    logger.info(f"Preparing {len(lag_range) * len(param_combinations)} tasks for lag analysis.")
    if sample_rate is not None:
        logger.info(f"Lag units: seconds (sample_rate={sample_rate} Hz). "
                    f"Lag range [{min(lag_range)}, {max(lag_range)}]s = "
                    f"[{int(round(min(lag_range)*sample_rate))}, "
                    f"{int(round(max(lag_range)*sample_rate))}] samples.")
    elif proc_type_x == 'spike' and proc_type_y == 'spike':
        logger.info("Lag units: seconds (the lags of a spike stream are in seconds).")
    else:
        logger.info("Lag units: samples (no sample_rate provided).")

    # Pre-compute shifted arrays for all lags to measure n_windows per lag,
    # then optionally equalize to the minimum across lags.
    shifted_pairs = {}
    for lag in lag_range:
        x_sh, y_sh = _shift_data(x_data, y_data, lag, proc_type_x, proc_type_y, sample_rate=sample_rate)
        shifted_pairs[lag] = (x_sh, y_sh)

    def _n_items(data):
        """Return the number of samples/trials, supporting both arrays and lists."""
        return data.shape[0] if hasattr(data, 'shape') else len(data)

    if equalize_n:
        # Determine minimum number of samples/windows across all lags
        min_n = min(_n_items(x_sh) for x_sh, _ in shifted_pairs.values())
        logger.info(
            f"equalize_n=True: truncating all lags to {min_n} samples "
            f"(limited by the largest lag in the range)."
        )
        equalized = {}
        for lag, (x_sh, y_sh) in shifted_pairs.items():
            equalized[lag] = (x_sh[:min_n], y_sh[:min_n])
        shifted_pairs = equalized

    for lag in lag_range:
        x_shifted, y_shifted = shifted_pairs[lag]
        # One plan of the lag's shifted streams, whose rows each task cuts in its own process.
        rows = TermRows(pair_plan(x_shifted, y_shifted, base_params), PAIR)
        for i, other_params in enumerate(param_combinations):
            task_params = merge_grid_values(base_params, other_params)
            task_params.update({'lag': lag})
            task_params = with_model_labels(task_params, **other_params, lag=lag)
            run_id = other_params.get('run_id', f"lag{lag}_combo{i}")
            all_tasks.append((rows, None, task_params, run_id))

    # Every lag's task windows its data and reports the windows it trained on.
    return run_tasks(all_tasks, n_workers=n_workers, desc="Lag", show_progress=setting(base_params, 'show_progress'))


def check_lag_settings(validator) -> None:
    """lag_range entries must be numeric (int for sample lags, float for time lags)."""
    _, lr = validator._mode_kwarg('lag_range')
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
