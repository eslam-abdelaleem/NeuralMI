"""The data check: what a call tells about the rows that reach the estimator.

The check runs once the rows are known. It reports how many rows reach the estimator, how many each
configuration holds out and their scale, and it warns when the rows are few. It also warns when a call asks for
a shift of the windows that cannot take effect.
"""
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from neural_mi.data.rows import PHASES_KEY, row_geometry
from neural_mi.data.shift_windowing import resolve_step_size, safe_n_windows, seconds_to_samples
from neural_mi.defaults import norm_layer_of, setting
from neural_mi.logger import logger, user_stacklevel


def _spike_population_extent(spikes: list, base_params: dict, side: str = 'x') -> Tuple[float, float]:
    """``(t_start, t_end)`` of a raw spike-time population.

    Follows ``SpikeDataset.get_temporal_extent()``: ``t_start`` is the earliest
    spike across neurons, and ``t_end`` is ``processor_params_<side>['n_seconds']``
    when the caller set it (a recording can extend past its last spike),
    otherwise the latest spike across neurons.
    """
    valid = [np.asarray(st) for st in spikes if len(st) > 0]
    t_start = min((st[0] for st in valid), default=0.0)
    n_seconds = (base_params.get(f'processor_params_{side}') or {}).get('n_seconds')
    if n_seconds is not None:
        t_end = float(n_seconds)
    else:
        t_end = max((st[-1] for st in valid), default=0.0)
    return float(t_start), float(t_end)


def _grid_settings(base_params: dict, sweep_grid: Optional[dict], names) -> List[dict]:
    """The params of every configuration of `sweep_grid` that differs in the settings ``names``:
    `base_params` with the grid's values of those settings in place. A check or a message made once per
    call reads its settings through this, so that it judges every configuration of a grid rather than the
    base configuration alone."""
    from neural_mi.analysis.assemble import split_grid
    varied = {k: v for k, v in (sweep_grid or {}).items() if k in names}
    return [{**base_params, **combo} for combo in split_grid(varied)[0]]


def _listed(values) -> str:
    """The distinct values, in order, as a phrase: '64', '16 and 64', '16, 32 and 64'."""
    distinct = list(dict.fromkeys(str(v) for v in values))
    return distinct[0] if len(distinct) == 1 else f"{', '.join(distinct[:-1])} and {distinct[-1]}"


def _deferred_window_count(x_data, base_params: dict, largest_lag: float = 0.0):
    """``(count, unit)`` of the rows X yields once the tasks have windowed it,
    or None when X's shape does not say.

    A spike population is counted from its time span, a regular stream from its
    length, both in the stream's own units (seconds with a clock or a
    ``sample_rate``, samples otherwise). ``largest_lag`` is taken off the extent,
    since a lag shortens the stretch where X and Y overlap.
    """
    wp = base_params.get('processor_params_x') or {}
    window = wp.get('window_size')
    if isinstance(x_data, list):
        if window is None:
            return None
        t_start, t_end = _spike_population_extent(x_data, base_params, 'x')
        step = resolve_step_size(window, wp.get('step_size'))
        # A plan that shifts leaves one step at its end (neural_mi/data/plan.py).
        span = t_end - t_start - largest_lag - (step if base_params.get('shift_windows') else 0.0)
        return max(0, int((span - window) // step) + 1), 'windows'
    if getattr(x_data, 'ndim', None) is None:
        return None
    if window is None:
        return max(0, x_data.shape[0] - int(round(largest_lag))), 'samples'
    if getattr(x_data, 'ndim', None) != 2:
        return None
    period = 1.0 / wp['sample_rate'] if wp.get('sample_rate') else 1.0
    step = seconds_to_samples(resolve_step_size(window, wp.get('step_size')), period)
    n_rows = x_data.shape[0] - int(round(largest_lag / period))
    return safe_n_windows(max(n_rows, 0), seconds_to_samples(window, period), step,
                          step - 1 if base_params.get('shift_windows') else 0), 'windows'


def _held_out_count(n_rows: int, base_params: dict) -> int:
    """The held-out rows of ``n_rows``: the caller's own test indices when given, otherwise what
    ``train_fraction`` leaves (``trainer.held_out_rows``, the count the split itself takes)."""
    from neural_mi.training.trainer import held_out_rows
    test_indices = base_params.get('test_indices')
    if test_indices is not None:
        return len(test_indices)
    return held_out_rows(n_rows, setting(base_params, 'train_fraction'))


def _report_rows(n_samples: int, unit: str, base_params: dict, rows: Optional[dict],
                 processors: Optional[dict], sweep_grid: Optional[dict] = None,
                 encoder_scales: Optional[Dict[str, bool]] = None) -> None:
    """The part of the data check that needs the rows: how many reach the estimator, how many are held out,
    and their scale. The held-out rows are counted for every configuration of `sweep_grid`. Rows a spike
    processor built far from unit scale warn when the encoders leave them as they are; a continuous
    stream's scale was checked before its rows were built (neural_mi/preprocessing.py). A categorical
    processor's rows are one-hot or probabilities, with no unit to remove. `encoder_scales` says for each stream
    whether the encoders scale its input (:func:`neural_mi.models.factory._encoders_scale`)."""
    from neural_mi.estimators import NONPARAMETRIC
    from neural_mi.training.trainer import too_few_held_out
    scale_band, sample_rows = setting(base_params, 'scale_band'), setting(base_params, 'sample_rows')
    trained = [p for p in _grid_settings(base_params, sweep_grid, ('estimator_name', 'train_fraction',
                                                                   'batch_size'))
               if p.get('estimator_name') not in NONPARAMETRIC]
    counts = sorted({_held_out_count(n_samples, p) for p in trained})
    if not trained:
        held = "a nonparametric estimate holds none out"
    elif len(counts) == 1:
        held = f"{counts[0]} of them held out"
    else:
        held = f"{counts[0]} to {counts[-1]} of them held out, as train_fraction varies"
    short = sorted((_held_out_count(n_samples, p), setting(p, 'batch_size')) for p in trained
                   if too_few_held_out(_held_out_count(n_samples, p), setting(p, 'batch_size')))
    if short:
        # Not a warning: the curve warnings name the count when it matters.
        n_held_out, batch = short[0]
        held += (f", fewer than one training batch (batch_size={batch})"
                 + (" in some configurations of the grid" if len(short) < len(trained) else "")
                 + f", so the held-out curve's noise is large and its ceiling of log({n_held_out}) low")
    scales = []
    for name, data in (rows or {}).items():
        if not (torch.is_tensor(data) or isinstance(data, np.ndarray)) or len(data) == 0:
            continue
        # The first rows tell the scale; reading every row would copy a large dataset.
        sample = data[:sample_rows]
        scale = float(np.std(sample.detach().cpu().numpy() if torch.is_tensor(sample) else sample))
        scales.append(f"{name} {scale:.3g}")
        kind = (processors or {}).get(name)
        if (kind == 'spike' and not 1.0 / scale_band <= scale <= scale_band
                and not (encoder_scales or {}).get(name, False)):
            side = base_params.get(f'processor_params_{name}') or {}
            if side.get('bin_size') is not None:
                held_in = ("They hold spike counts per bin, divided by the bin width when normalize_bins is "
                           "set, which makes them rates. normalize_bins=False keeps the counts.")
            else:
                held_in = "They hold spike times within each window, in the stream's time unit."
            warnings.warn(
                f"The rows {name}'s spike processor builds have a typical scale of {scale:.3g}, more than "
                f"a factor of Preprocessing(scale_band={scale_band:g}) from unit scale, where the networks start. "
                f"{held_in} Model(input_scaling='auto'), the default, divides them by one number for the whole "
                f"stream. That removes the unit and keeps the neurons' relative scales.",
                UserWarning, stacklevel=user_stacklevel(),
            )
    logger.info(f"Data check: {n_samples} {unit} reach the estimator, {held}"
                + (f"; their scale is {', '.join(scales)}" if scales else "") + ".")


def _warn_small_sample(n_samples: int, unit: str, base_params: dict,
                       mode: str = 'estimate', rows: Optional[dict] = None,
                       processors: Optional[dict] = None, sweep_grid: Optional[dict] = None,
                       encoder_scales: Optional[Dict[str, bool]] = None) -> None:
    """The warning for a small dataset, whether the caller passed arrays or the
    library windowed the data (``unit`` is 'samples' or 'windows'): too few rows
    in all. The rows' part of the data check (:func:`_report_rows`) is reported
    here, where their count is known. It says when fewer rows are held out than
    one training batch, which is not a warning of its own: it costs the curve
    only where the curve then cannot be read, and every warning about the curve
    names the count (:func:`neural_mi.training.epochs.warn_about_curve`). The
    advice reads the settings of every configuration of `sweep_grid`."""
    _report_rows(n_samples, unit, base_params, rows, processors, sweep_grid, encoder_scales)
    small_sample = setting(base_params, 'small_sample')
    if not 0 < n_samples < small_sample:
        return
    configs = _grid_settings(base_params, sweep_grid, ('dropout', 'norm_layer', 'hidden_dim', 'embedding_dim',
                                                       'optimizer', 'optimizer_params'))
    tips = []
    if any(setting(p, 'dropout') == 0.0 for p in configs):
        tips.append("a dropout above 0")
    if any(norm_layer_of(p) is None for p in configs):
        tips.append("norm_layer='layer'")
    hidden = _listed(setting(p, 'hidden_dim') for p in configs)
    embed = _listed(setting(p, 'embedding_dim') for p in configs)
    tips.append(f"a smaller hidden_dim (now {hidden}) and embedding_dim (now {embed})")
    if any(not (setting(p, 'optimizer_params') or {}).get('weight_decay') for p in configs):
        tips.append("optimizer='adamw' with a weight_decay in optimizer_params")
    warnings.warn(
        f"Only {n_samples} {unit} reach the estimator, which is fewer than Training(small_sample="
        f"{small_sample}). "
        f"The samples an estimate needs grow "
        f"roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent "
        f"dimensions that carry the shared information and I is the information itself. "
        f"Neither is known before estimating. A few latent dimensions that carry several bits need "
        f"few samples. Many dimensions or little information need far more. "
        f"mode='rigorous' tests whether the estimate still moves with the sample size. At "
        f"this size regularisation also helps: {'; '.join(tips)}.",
        UserWarning, stacklevel=user_stacklevel(),
    )


def _warn_if_shift_windows_dead(base_params: dict, mode: str, shifts: bool,
                                user_set_keys: Optional[set] = None, offsets: bool = False) -> None:
    """Warn when an explicit shift_windows=True cannot take effect on this call.

    Rows a processor cuts from raw streams move in every mode but transfer
    entropy, and rows built by offset move when a stride above one thins them.
    ``shifts`` says whether this call's rows move. Only an explicit setting
    warns (a key in `user_set_keys`, the keys present before defaults were
    applied); the schema default stays silent.
    """
    if user_set_keys is not None and 'shift_windows' not in user_set_keys:
        return
    if base_params.get('shift_windows') is not True or shifts or base_params.get(PHASES_KEY):
        return
    if row_geometry(base_params) is not None or offsets:
        # Rows built by offset at every step of their series (stride=1).
        warnings.warn(
            "shift_windows=True has no effect here: the rows start one step apart, so a shift "
            "would only relabel them. The rows of a quantity built by time offsets shift when a "
            "stride above one thins them. Set Training(shift_windows=False) to silence this warning.",
            UserWarning, stacklevel=user_stacklevel(),
        )
        return
    warnings.warn(
        f"shift_windows=True has no effect for mode='{mode}' here: no processor windows the streams, so "
        "there are no windows to move. "
        f"Set Training(shift_windows=False) to silence this warning.",
        UserWarning, stacklevel=user_stacklevel(),
    )
