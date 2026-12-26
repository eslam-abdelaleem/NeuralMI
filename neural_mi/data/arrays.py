"""Small helpers that turn the data of a call into tensors.

A stream arrives as a numpy array, a tensor or a list of spike times. These helpers give it the form that the
library works with: a float32 tensor, on the CPU when it crosses to a worker process, with a trailing window
axis of 1 when it has none.
"""
from typing import List, Tuple

import numpy as np
import torch



def ensure_cpu(data):
    """Move *data* to CPU if it is a tensor on a non-CPU device.

    Multiprocessing workers receive data via pickle (spawn context), so all tensors must reside on CPU. CUDA and MPS shared-memory mechanisms are not available across process boundaries.  Call this on
    every tensor before adding it to a Pool task tuple.

    Non-tensor inputs (numpy arrays, None, etc.) are returned unchanged.
    A tuple (BranchedEncoder's compound "X-role" data) is mapped over
    element-wise, so a GPU/MPS-resident element inside it actually gets
    moved before crossing the spawn boundary too.
    """
    if isinstance(data, tuple):
        return tuple(ensure_cpu(d) for d in data)
    if isinstance(data, torch.Tensor) and data.device.type != 'cpu':
        return data.cpu()
    return data


def is_spike_input(data) -> bool:
    """Raw spike times arrive as a list of one ragged array per neuron."""
    return isinstance(data, (list, tuple)) and not isinstance(data, torch.Tensor) and (
        len(data) > 0 and all(np.ndim(np.asarray(d, dtype=object)) <= 1 for d in data)
        and not np.isscalar(data[0])
    )


def not_finite(data, spike_times: bool = False, in_single_precision: bool = True) -> Tuple[int, List[int]]:
    """The count of the values of ``data`` that are NaN or infinite in the rows of a call, and the channels that hold
    them.

    The rows of a call hold numbers of 32 bits, so a value beyond their range, such as 1e300, is infinite there and
    counts as well. ``in_single_precision=False`` is for a reader that computes in 64 bits, as an estimator without a
    network does in a direct call. Such a value is finite there and does not count. ``data`` is an array whose second
    axis holds the channels, of samples ``(n, channels)`` or of rows ``(n, channels, window)``, or, with
    ``spike_times``, a list with one array of spike times for each channel. A one-dimensional array is one channel.
    Data of objects is read as numbers, so None counts as NaN. Data that are no numbers have no such values here,
    because the check of their type refuses them.
    """
    finite = _in_rows if in_single_precision else np.isfinite
    if spike_times:
        counts = [int(np.size(times)) - int(finite(np.asarray(times, dtype=float)).sum()) for times in data]
    else:
        try:
            values = data.detach().cpu().numpy() if torch.is_tensor(data) else np.asarray(data)
        except (ValueError, TypeError):
            # Parts that form no single array, such as the two parts of the rows of a joint term, are read one by
            # one. Their channels are given by their place in each part.
            parts = [not_finite(part, in_single_precision=in_single_precision) for part in data]
            return sum(count for count, _ in parts), sorted({c for _, channels in parts for c in channels})
        if values.dtype == object:
            # Data of objects, such as a list that holds None, is read as numbers. None is then NaN.
            try:
                values = values.astype(float)
            except (TypeError, ValueError):
                return 0, []
        if not np.issubdtype(values.dtype, np.inexact):
            return 0, []
        bad = ~finite(values)
        counts = [int(bad.sum())] if bad.ndim < 2 else bad.sum(axis=tuple(a for a in range(bad.ndim) if a != 1)).tolist()
    return int(sum(counts)), [channel for channel, count in enumerate(counts) if count]


# The largest number of the rows of a call, which hold numbers of 32 bits.
_LARGEST = float(np.finfo(np.float32).max)


def _in_rows(values: np.ndarray) -> np.ndarray:
    """Whether each of ``values`` is a finite number in the rows of a call: finite, and within the range of 32 bits."""
    with np.errstate(invalid='ignore'):
        return np.isfinite(values) & (np.abs(values) <= _LARGEST)


def not_finite_text(count: int, channels: List[int], spike_times: bool = False) -> str:
    """The values of :func:`not_finite` as a message names them, as in '3 values that are NaN or infinite, in
    channels [0, 2]'."""
    kind = 'spike time' if spike_times else 'value'
    many = f"1 {kind} that is" if count == 1 else f"{count} {kind}s that are"
    where = f"channel {channels[0]}" if len(channels) == 1 else f"channels {channels}"
    return f"{many} NaN or infinite, in {where}"


def refuse_not_finite(named: str, data, spike_times: bool = False, in_single_precision: bool = True) -> None:
    """Stop when ``data`` has a value that is NaN or infinite (:func:`not_finite`). The message gives the argument
    that took the data, the count of such values and their channels. ``named`` is the argument as the message writes
    it, as in '`x`'."""
    count, channels = not_finite(data, spike_times, in_single_precision)
    if count:
        what = 'spike time' if spike_times else 'value'
        raise ValueError(f"{named} holds {not_finite_text(count, channels, spike_times)}. Remove "
                         f"{'' if spike_times else 'or fill '}each such {what} before the call.")


def refuse_rows_that_are_not_finite(**rows) -> None:
    """Refuse the rows of a direct call of an estimator without a network when they have a value that is NaN or
    infinite, as a call of the library refuses such a signal (:func:`refuse_not_finite`). ``rows`` gives the rows
    under the name of their argument. Such an estimator computes in 64 bits, so a value beyond the range of 32 bits
    is a finite number for it."""
    for name, data in rows.items():
        refuse_not_finite(f"`{name}`", data, in_single_precision=False)


def float_type_of(data) -> type:
    """The type of floats that keeps every value of ``data``, an array or a tensor: ``numpy.float32`` for floats of
    at most 32 bits, for whole numbers of at most 16 bits and for bools, and ``numpy.float64`` for every other
    type. A float of 32 bits has 24 bits for the digits of a value, so it loses digits of a float of 64 bits and
    of a whole number above 2**24."""
    if torch.is_tensor(data):
        floats, whole, size = data.is_floating_point(), not data.is_complex(), data.element_size()
    else:
        kind = np.asarray(data).dtype
        floats, whole, size = kind.kind == 'f', kind.kind in 'biu', kind.itemsize
    return np.float32 if (floats and size <= 4) or (not floats and whole and size <= 2) else np.float64


def float_tensor(data, in_single_precision: bool = True) -> torch.Tensor:
    """``data`` as a float32 tensor, converting a tensor rather than copying it. With ``in_single_precision=False``
    the tensor has the type of floats that keeps every value of ``data`` (:func:`float_type_of`). The series of a
    quantity over time have this type, because the preprocessing and the check of the signals read them before
    the rows of 32 bits are built."""
    if in_single_precision or float_type_of(data) is np.float32:
        if torch.is_tensor(data):
            return data.float()
        return torch.from_numpy(np.asarray(data, dtype=np.float32))
    if torch.is_tensor(data):
        return data.double()
    return torch.from_numpy(np.asarray(data).astype(np.float64))


def with_window_axis(t: torch.Tensor) -> torch.Tensor:
    """A 2-D ``(N, C)`` tensor with the trailing window axis of 1 every stream carries inside the library;
    any other tensor as it is."""
    return t.unsqueeze(-1) if t.ndim == 2 else t


def as_tensor(data) -> torch.Tensor:
    """The series of a quantity over time as a tensor. A tensor stays as it is. An array becomes floats of the type
    that keeps every value of it (:func:`float_type_of`), because the preprocessing and the check of the signals
    read the series before the rows of 32 bits are built. Raw spike times are no series, so they are refused."""
    if isinstance(data, torch.Tensor):
        return data
    if is_spike_input(data):
        raise TypeError(
            "Raw spike times were passed to a quantity that indexes by integer "
            "time offset. That needs a regularly sampled (n_samples, "
            "n_channels) series. nmi.Spikes(x, bin_size=b) puts the spikes on a "
            "grid of one bin per row first, keeping silent bins so that consecutive "
            "rows stay one bin apart. mi() with a window_size cuts windows of the "
            "spike times of nmi.Spikes(x) itself."
        )
    array = np.asarray(data)
    return torch.as_tensor(array, dtype=torch.float32 if float_type_of(array) is np.float32 else torch.float64)


def placed(rows, device: torch.device):
    """The rows on ``device``: a tensor, or the pair (rest of X, conditioning set) of the joint term of a
    difference."""
    if isinstance(rows, tuple):
        return tuple(part.to(device) for part in rows)
    return rows.to(device)
