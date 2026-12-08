# neural_mi/utils.py

import warnings

import torch
from collections import OrderedDict
from typing import Dict, Any, Optional, Tuple
import numpy as np

import multiprocessing as mp
import os
import platform
import tempfile

from neural_mi.logger import logger, user_stacklevel

_mp_configured = False

def _configure_multiprocessing() -> None:
    """Lazily configure multiprocessing for parallel pool creation.

    Called once, lazily, just before any Pool is created. Guarded by
    _mp_configured so it is idempotent even if several pools are opened
    in the same process (``parallel.worker_pool`` calls it before each one).
    """
    global _mp_configured
    if _mp_configured:
        return
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        # Already set, e.g. user called set_start_method themselves; respect it.
        logger.debug("Multiprocessing start method already set; skipping.")
    if platform.system() == "Darwin":
        # macOS spawn workers inherit the parent's TMPDIR which may point to an
        # app sandbox directory not accessible to child processes.
        custom_temp = tempfile.mkdtemp()
        os.environ["TMPDIR"] = custom_temp
        logger.debug(f"macOS: set TMPDIR={custom_temp} for spawn workers.")
    _mp_configured = True


def validate_stride(stride: Any, quantity: str = "this quantity") -> int:
    """Check a ``stride`` argument and return it as an int.

    ``stride`` is the offset family's analogue of a processor's ``step_size``:
    the distance in samples between the start of one row and the start of the
    next. It is deliberately a separate parameter with a separate name, because
    ``step_size`` reads any value below 1 as a fraction of ``window_size``, and
    these quantities have no single window length for a fraction to refer to
    (``cross_predictive_information`` has its own ``k``,
    ``mi_rate`` has ``h`` and ``half_width``). Whole samples only, therefore, with no
    fractional reading.
    """
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)):
        raise ValueError(
            f"stride must be a whole number of samples, got {stride!r}. Unlike a "
            f"processor's step_size, stride has no fractional reading: {quantity} "
            f"has no single window length for a fraction to be taken of. For a "
            f"fractional step over a raw series, use block_mi with a step_size in the "
            f"x_params of its processing."
        )
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}.")
    return int(stride)


def validate_window(value: Any, name: str, quantity: str = "this quantity", minimum: int = 1) -> int:
    """Check a window parameter (``k``, ``h``, ``half_width``, ``history_window``...) and return it as
    an int, as :func:`validate_stride` checks ``stride``.

    A window counts steps of the series, so it is a whole number, at least
    ``minimum``: 1 for a window that has to hold something, 0 for one that
    may be empty, such as a conditioning history.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"{name} must be a whole number of steps, got {value!r}. {quantity} counts its "
            f"windows in steps of the series."
        )
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum} for {quantity}, got {value}.")
    return int(value)


def build_offset_arrays(data: Dict[str, Any], spec: Dict[str, Any],
                        dtype: torch.dtype = torch.float32,
                        stride: int = 1) -> Tuple[Any, Any, Any, int]:
    """Turn an offset specification into aligned, trainable arrays.

    Every quantity in the temporal taxonomy is ``I(A; B | C)`` under a
    different choice of which processes and time offsets go into each group.
    This turns such a choice into the three arrays :func:`neural_mi.run`
    consumes. Every named quantity defined by time offsets builds its rows
    here, and :func:`neural_mi.offset_quantity` runs any other spec the same
    way, with the rows' geometry, which arrays passed to :func:`neural_mi.run`
    by hand do not carry.

    Offsets are in time bins relative to a common reference: negative is past,
    zero is present, positive is future. All three groups are cut to the same
    valid range, the widest window over which every requested offset
    exists.

    ``stride`` thins that range, keeping every ``stride``-th reference position
    instead of all of them. It applies to the shared reference, never to the
    offsets themselves, so every group stays aligned on the same time points.

    Parameters
    ----------
    data : dict of str to array-like
        One entry per process, each of shape ``(n_timepoints, n_channels)``,
        the timepoints-first convention used throughout the library. All
        processes must share the same number of timepoints.
    spec : dict
        Keys ``'A'`` and ``'B'`` are required, ``'C'`` is optional. Each maps
        to a sequence of ``(process_name, offset)`` pairs.
    dtype : torch.dtype, optional
        Element type of the returned tensors. Defaults to ``torch.float32``.

    Returns
    -------
    tuple of (Tensor, Tensor, Tensor or None, int)
        Arrays for A, B and C, each of shape
        ``(n_valid, n_channels, n_offsets)``, plus ``n_valid``. C is ``None``
        when the group is empty or absent.

    Raises
    ------
    ValueError
        If a group mixes processes whose offset counts differ, since the
        result would have no single window length. Give each process in that
        group the same number of offsets. Groups may differ from one another:
        the joint term reads A and C as a pair, each part with its own window
        length.

    Examples
    --------
    Active information storage, ``I(X_past; X_0)``:

    >>> from neural_mi.utils import build_offset_arrays
    >>> spec = {'A': [('x', s) for s in range(-10, 0)], 'B': [('x', 0)]}
    >>> a, b, c, n = build_offset_arrays({'x': signal}, spec)   # doctest: +SKIP

    Transfer entropy from x to y, ``I(X_past; Y_0 | Y_past)``:

    >>> spec = {'A': [('x', s) for s in range(-10, 0)],
    ...         'B': [('y', 0)],
    ...         'C': [('y', s) for s in range(-10, 0)]}

    With ``C`` empty the pair goes to ``run(mode='estimate')``. With ``C``
    populated it goes to ``run(mode='conditional', conditional=Conditional(
    w_data=c))``, whose joint term reads the pair (A, C): the groups generally
    have different window lengths, and each part keeps its own.
    """
    if 'A' not in spec or 'B' not in spec:
        raise ValueError(f"spec needs both 'A' and 'B' keys, got {sorted(spec)}.")

    groups = {g: list(spec.get(g) or []) for g in ('A', 'B', 'C')}
    if not groups['A'] or not groups['B']:
        raise ValueError("Groups 'A' and 'B' must each list at least one (process, offset) pair.")

    tensors = {}
    lengths = set()
    for name, arr in data.items():
        t = arr if torch.is_tensor(arr) else torch.as_tensor(np.asarray(arr))
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        if t.ndim != 2:
            raise ValueError(
                f"Process {name!r} has shape {tuple(t.shape)}. Expected "
                f"(n_timepoints, n_channels)."
            )
        tensors[name] = t.to(dtype)
        lengths.add(t.shape[0])
    if len(lengths) > 1:
        raise ValueError(
            f"All processes must share a timepoint count and have {sorted(lengths)}. "
            f"Truncate them to a common length before building offsets."
        )

    requested = {v for g in groups.values() for (v, _) in g}
    unknown = requested - set(tensors)
    if unknown:
        raise ValueError(
            f"spec references {sorted(unknown)}. data provides only "
            f"{sorted(tensors)}."
        )

    stride = validate_stride(stride, 'build_offset_arrays')
    offsets = [o for g in groups.values() for (_, o) in g]
    lo, hi = min(offsets), max(offsets)
    total = lengths.pop()
    start = -lo
    n_positions = total - hi - start
    if n_positions <= 0:
        raise ValueError(
            f"Offsets span {lo} to {hi} and leave no valid samples in a series "
            f"of {total} timepoints. Shorten the offset range or use a longer recording."
        )
    # Reference positions are start, start+stride, ... within n_positions, so
    # the count is the number of strided steps that still fit.
    n_valid = (n_positions - 1) // stride + 1

    out = {}
    for group_name, entries in groups.items():
        if not entries:
            out[group_name] = None
            continue
        by_process = OrderedDict()
        for (v, o) in entries:
            by_process.setdefault(v, []).append(o)
        blocks = []
        for v, offs in by_process.items():
            # Stride the shared reference, not each offset: every column is
            # the same n_valid reference positions, read at its own offset.
            cols = [tensors[v][start + o::stride][:n_valid] for o in offs]
            blocks.append(torch.stack(cols, dim=-1))
        widths = {b.shape[-1] for b in blocks}
        if len(widths) > 1:
            counts = {v: len(o) for v, o in by_process.items()}
            raise ValueError(
                f"Group {group_name!r} gives different offset counts per process "
                f"({counts}) and has no single window length. Give each process in the "
                f"group the same number of offsets. Groups may differ from one another: "
                f"the joint term reads A and C as a pair, each part with its own window length."
            )
        out[group_name] = torch.cat(blocks, dim=1)

    return out['A'], out['B'], out['C'], n_valid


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

    
def warn_if_blocked_split_leaks(gap_size: int, block: int, step: float,
                                 span: float, gap_fraction: float,
                                 path_label: str = "") -> bool:
    """Warn if a blocked train/test split's gap doesn't fully separate rows in time.

    ``gap_size`` (a count of *rows* excluded on each side of a test block,
    already computed by the caller) buys a stretch of time ``gap_size * step``,
    where ``step`` is the distance between the starts of consecutive rows and
    ``span`` the stretch one row covers (:mod:`neural_mi.data.rows`). When rows
    overlap and the buffer is shorter than a row, a training row and a held-out
    row can share samples although their indices do not.

    Returns True if a leak was detected (and a warning raised), else False.
    """
    if step <= 0 or span <= 0:
        return False
    buffer = gap_size * step
    if buffer >= span:
        return False
    min_gap_fraction = (span / (block * step)) if (block > 0 and step > 0) else float('inf')
    _where = f" ({path_label})" if path_label else ""
    warnings.warn(
        f"Blocked split may leak raw samples between train and test{_where}. A gap of "
        f"{gap_size} rows, whose starts are {step:.3g} apart, buys {buffer:.3g} of separation "
        f"against the {span:.3g} one row covers, so a training row and a held-out row can share "
        f"up to {span - buffer:.3g} of it. Increase Split(gap_fraction=...) to at least "
        f"{min_gap_fraction:.4f} (currently {gap_fraction}) to eliminate this.",
        UserWarning, stacklevel=user_stacklevel()
    )
    return True


def warn_if_random_split_leaks(rows) -> None:
    """Warn that a random split of rows that share samples leaves each held-out row among training rows
    that nearly copy it (``rows`` is a :class:`neural_mi.data.rows.RowGeometry`).

    Whether the copies give the held-out rows away depends on the encoder. On the windows of tutorial 04,
    a recurrent encoder and a CNN that averages over positions gave estimates far above the exact value
    under a random split. The default MLP gave about the same estimate as under a blocked split."""
    warnings.warn(
        f"Random split of rows that share samples: consecutive rows start {rows.step:.3g} apart and "
        f"each covers {rows.span:.3g}, so a held-out row shares samples with up to "
        f"{2 * (rows.rows_per_span - 1)} rows around it, most of them in training. An encoder that "
        f"responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that "
        f"averages over positions, treats those rows as copies of the held-out one. Its held-out curve "
        f"then follows the training rows and keeps rising as the network overfits, so the library "
        f"chooses a late epoch with a value that is too high. An encoder that weights each position "
        f"separately, such as the default MLP, is less exposed. Split(mode='blocked') holds out "
        f"contiguous blocks with a gap around each.",
        UserWarning, stacklevel=user_stacklevel()
    )
