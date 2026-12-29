"""Small helpers that turn the data of a call into tensors.

A stream arrives as a numpy array, a tensor or a list of spike times, because :func:`signal_array` makes an array of
every other form of a signal. These helpers give it the form that the library works with: a tensor of floats, on the
CPU when it crosses to a worker process, with a trailing window axis of 1 when it has none. The rows of a network are
float32. Data in double precision stay so where the caller of a helper keeps the precision.
"""
import warnings
from itertools import chain
from numbers import Number
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from neural_mi.config import shape_of
from neural_mi.exceptions import DataShapeError, InsufficientDataError
from neural_mi.messages import signal_name
from neural_mi.places import listed_as, wrong_value


def ensure_cpu(data):
    """``data`` with its tensors in the main memory, as a worker process and numpy need them.

    A worker process receives its data by pickling, and a tensor of a GPU cannot cross to it. Call this on every
    tensor that goes to a worker. A tensor on another device is copied to the CPU. A tuple is read part by part, as
    the two parts of the input of a joint term are. Every other object is returned as it is.
    """
    if isinstance(data, tuple):
        return tuple(ensure_cpu(d) for d in data)
    if isinstance(data, torch.Tensor) and data.device.type != 'cpu':
        return data.cpu()
    return data


# The types of floats that both torch and numpy have.
_FLOATS_OF_NUMPY = (torch.float16, torch.float32, torch.float64)


def _holds_arrays(data) -> bool:
    """Whether a list holds a tensor or an array, also inside its lists."""
    kinds = set(map(type, data))
    while kinds and kinds <= {list, tuple}:
        data = list(chain.from_iterable(data))
        kinds = set(map(type, data))
    return any(issubclass(kind, (torch.Tensor, np.ndarray)) for kind in kinds)


def _missing_where_masked(data: np.ma.MaskedArray) -> np.ndarray:
    """A masked array as a plain one. The caller marked each masked value as missing, so it is NaN here, None among
    words and NaT among dates. The checks of a call then refuse it like every other missing value
    (:func:`not_finite`)."""
    values, kind = np.ma.getdata(data), data.dtype.kind
    if not np.ma.is_masked(data):
        return values
    values = values.astype(float if kind in 'biu' else data.dtype if kind in 'fcmM' else object)
    values[np.ma.getmaskarray(data)] = np.nan if kind in 'biufc' else 'NaT' if kind in 'mM' else None
    return values


def plain_numbers(data):
    """``data`` in a form that numpy reads. Each place where a call takes numbers passes them through this function.

    A masked value of a masked array is a missing value (:func:`_missing_where_masked`). numpy reads no tensor that
    requires grad, so such a tensor is returned without its gradient. numpy has no type for the values of a tensor such
    as one of ``torch.bfloat16``, so such a tensor becomes one of 32 bits with the same values. A tensor stays on its
    device (:func:`as_array`). The tensors and arrays inside a list are read in the same way. A tensor of a GPU inside a
    list is copied to the main memory. A part of a list without an axis, such as ``torch.tensor(0.5)``, has no length,
    so it becomes a number of its type. Every other object is returned as it is.
    """
    if torch.is_tensor(data):
        data = data.detach() if data.requires_grad else data
        return data.float() if data.is_floating_point() and data.dtype not in _FLOATS_OF_NUMPY else data
    if isinstance(data, np.ma.MaskedArray):
        return _missing_where_masked(data)
    if isinstance(data, (list, tuple)) and _holds_arrays(data):
        parts = [ensure_cpu(plain_numbers(part)) for part in data]
        parts = [np.asarray(part)[()] if getattr(part, 'ndim', None) == 0 else part for part in parts]
        return tuple(parts) if isinstance(data, tuple) else parts
    return data


def signal_array(data):
    """The samples of a signal, or the rows that a call gives, as an array or a tensor of two or more axes with one
    row for each sample.

    A list, a tuple, a table of pandas and every other object that numpy reads as an array give the result of that
    array. numpy turns every value of a list with a word in it into a word, so that NaN becomes 'nan'. A list or a
    tuple that mixes words with other values therefore becomes an array of objects. This array keeps each value. An
    array of one axis is one channel, so it becomes a column. Data that form no array with an axis are returned as
    they are, such as None, a number, a text and a list of parts with different shapes. The checks of a signal refuse
    such data (:func:`neural_mi.data.plan.read_signal`)."""
    data = plain_numbers(data)
    if not isinstance(data, (np.ndarray, torch.Tensor)):
        try:
            array = np.asarray(data)
        except (TypeError, ValueError):
            return data
        if isinstance(data, (list, tuple)) and array.dtype.kind in 'SU':
            values = np.array(data, dtype=object)
            word = str if array.dtype.kind == 'U' else bytes
            if not all(issubclass(kind, word) for kind in set(map(type, values.flat))):
                array = values
        data = data if array.ndim == 0 else array
    return data.reshape(-1, 1) if getattr(data, 'ndim', 0) == 1 else data


def as_array(data, dtype=None) -> np.ndarray:
    """``data`` as an array of numpy, for the numbers that numpy reads: time stamps, labels, the indices of a split and
    the rows of a direct call of an estimator. A tensor of a GPU is copied to the main memory."""
    return np.asarray(ensure_cpu(plain_numbers(data)), dtype=dtype)


def _arrays_in(data) -> list:
    """The arrays that hold the values of ``data``: one for an array, a tensor or a list whose parts form one array, and
    one for each part of any other list, such as the two parts of the rows of a joint term."""
    if torch.is_tensor(data):
        return [data]
    try:
        return [np.asarray(data)]
    except (TypeError, ValueError, RuntimeError):
        return [array for part in data for array in _arrays_in(part)]


def _holds_complex(values) -> bool:
    """Whether ``values``, an array or a tensor, holds complex numbers, also as objects."""
    return values.is_complex() if torch.is_tensor(values) else _holds(values, 'c', (complex, np.complexfloating))


def _holds(values: np.ndarray, letters: str, kinds: tuple) -> bool:
    """Whether an array holds values of ``kinds``, also as objects. ``letters`` are the kinds as numpy writes them."""
    return values.dtype.kind in letters or (values.dtype == object and any(
        issubclass(kind, kinds) for kind in set(map(type, values.flat))))


def _runs(read) -> bool:
    """Whether ``read`` runs on values of their type. A whole number beyond the range of a float does not read as a
    float."""
    try:
        read()
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def refuse_values_that_are_no_numbers(named: str, data, spike_times: bool = False, text: bool = False) -> None:
    """Stop when ``data`` holds complex numbers, dates, durations, text or objects that are no numbers. ``named`` is
    the argument as the message writes it, as in '`x`'. A complex number is refused, because one value of a signal is
    one real number. A date is refused, because the number that numpy makes of it depends on the unit in which numpy
    keeps it. Text is no number, also where it spells one, as in ``'10'``. ``None`` among objects reads as NaN. Two
    kinds of data can hold text that spells numbers: time stamps, for which ``text`` is True, and a list of the spike
    times of one neuron. The labels of a categorical signal can be any of these
    (:func:`refuse_labels_without_an_order`)."""
    data = plain_numbers(data)
    for part in data if spike_times else [data]:
        spelled = text or (spike_times and not (isinstance(part, np.ndarray) and part.size))
        for values in _arrays_in(part):
            if _holds_complex(values):
                advice = ("A spike time is one real number." if spike_times else
                          "One value of a signal is one real number. Pass the real part and the imaginary part as two "
                          "channels, as in np.column_stack([np.real(data), np.imag(data)]).")
                raise TypeError(f"{named} must contain real numbers and holds complex numbers of type {values.dtype}. "
                                f"{advice}")
            if torch.is_tensor(values):
                continue
            plain = values.dtype.kind in 'biuf'
            numbers_only = plain or spelled or (values.dtype == object and all(
                issubclass(kind, (Number, np.bool_, type(None))) for kind in set(map(type, values.flat))))
            date = _holds(values, 'mM', (np.datetime64, np.timedelta64))
            if date or not numbers_only or not (plain or _runs(lambda: values.astype(float))):
                raise TypeError(f"{named} must contain numeric data and holds type {values.dtype}.")


def refuse_labels_without_an_order(named: str, labels) -> None:
    """Stop when the labels of a categorical signal cannot be sorted. Each distinct label is one category, so a label
    can be a number, a word or a date. The library numbers the labels in sorted order
    (:func:`neural_mi.data.processors.categorical.number_labels`). ``named`` is the argument as the message writes it,
    as in '`x`'."""
    values = as_array(labels)
    if values.dtype != object or _runs(lambda: np.unique(values)):
        return
    kinds = sorted({type(label).__name__ for label in values.flat})
    given = f"They are of the type {kinds[0]}." if len(kinds) == 1 else (
        f"They are of the types {', '.join(kinds[:-1])} and {kinds[-1]}.")
    raise TypeError(f"The labels of {named} cannot be sorted. The library numbers the labels in sorted order, so they "
                    f"must all be numbers, all be words or all be dates. {given}")


def not_finite(data, spike_times: bool = False, in_single_precision: bool = True) -> Tuple[int, List[int]]:
    """The count of the values of ``data`` that are NaN or infinite in the rows of a call, and the channels that hold
    them.

    The rows of a call hold numbers of 32 bits, so a value beyond their range, such as 1e300, is infinite there and
    counts as well. ``in_single_precision=False`` is for a reader that computes in 64 bits, as an estimator without a
    network does in a direct call. Such a value is finite there and does not count. ``data`` is an array whose second
    axis holds the channels, of samples ``(n, channels)`` or of rows ``(n, channels, window)``, or, with
    ``spike_times``, a list with one array of spike times for each channel. A one-dimensional array is one channel.
    Data of objects is read as numbers, so None counts as NaN. Labels can be words or dates. A missing one, such as None
    among words or a date that is NaT, counts as well.
    """
    finite = _in_rows if in_single_precision else np.isfinite
    if spike_times:
        counts = [int(np.size(times)) - int(finite(np.asarray(times, dtype=float)).sum()) for times in data]
    else:
        try:
            values = as_array(data)
        except (ValueError, TypeError):
            # Parts that form no single array, such as the two parts of the rows of a joint term, are read one by
            # one. Their channels are given by their place in each part.
            parts = [not_finite(part, in_single_precision=in_single_precision) for part in data]
            return sum(count for count, _ in parts), sorted({c for _, channels in parts for c in channels})
        if values.dtype.kind in 'biu':
            return 0, []
        if values.dtype == object:
            # Data of objects, such as a list that holds None, is read as numbers. None is then NaN. Labels that are
            # words or dates stay objects.
            try:
                values = values.astype(float)
            except (TypeError, ValueError, OverflowError):
                pass
        bad = ~finite(values) if np.issubdtype(values.dtype, np.inexact) else pd.isna(values)
        counts = [int(bad.sum())] if bad.ndim < 2 else bad.sum(axis=tuple(a for a in range(bad.ndim) if a != 1)).tolist()
    return int(sum(counts)), [channel for channel, count in enumerate(counts) if count]


# The largest number of the rows of a call, which hold numbers of 32 bits.
_LARGEST = float(np.finfo(np.float32).max)


def _in_rows(values: np.ndarray) -> np.ndarray:
    """Whether each of ``values`` is a finite number in the rows of a call: finite, and within the range of 32 bits. A
    finite float of at most 32 bits lies within that range, so only a longer type is compared with it."""
    if values.dtype.itemsize <= 4:
        return np.isfinite(values)
    with np.errstate(invalid='ignore'):
        return np.isfinite(values) & (np.abs(values) <= _LARGEST)


def not_finite_text(count: int, channels: List[int], spike_times: bool = False, given: bool = True,
                    beyond: int = 0) -> str:
    """The values of :func:`not_finite` as a message names them, as in '3 values that are NaN, infinite or masked, in
    channels [0, 2]'. ``given`` says that the values are those of the caller. An array of the caller can have a mask.
    ``beyond`` counts those of the values that are finite and too large for a row."""
    kind = 'spike time' if spike_times else 'value'
    many = f"1 {kind} that is" if count == 1 else f"{count} {kind}s that are"
    where = f"channel {channels[0]}" if len(channels) == 1 else f"channels {channels}"
    what = 'NaN, infinite or masked' if given else 'NaN or infinite'
    if beyond:
        first = 'finite and' if beyond == count else 'NaN, infinite, masked or'
        largest = f"{_LARGEST:.1e}".replace('+', '')
        what = f"{first} larger in size than {largest}, the largest number that a row can hold"
    return f"{many} {what}, in {where}"


def refuse_not_finite(named: str, data, spike_times: bool = False, in_single_precision: bool = True,
                      labels: bool = False) -> None:
    """Stop when ``data`` holds what is no real number (:func:`refuse_values_that_are_no_numbers`) or a value that is
    NaN or infinite (:func:`not_finite`). The message gives the argument that took the data, the count of such values
    and their channels. ``named`` is the argument as the message writes it, as in '`x`'. ``labels`` says that the
    values are the labels of a categorical signal. A label can be a word or a date, so the check of their order
    (:func:`refuse_labels_without_an_order`) takes the place of the first one. It follows the count, because a missing
    label has no place in an order. The rows are built from the numbers of the labels, so a label can lie beyond the
    range of 32 bits."""
    if not labels:
        refuse_values_that_are_no_numbers(named, data, spike_times)
    count, channels = not_finite(data, spike_times, in_single_precision and not labels)
    if count:
        what = 'spike time' if spike_times else 'value'
        # The values that are too large for a row and finite in 64 bits.
        beyond = count - not_finite(data, spike_times, False)[0]
        raise ValueError(f"{named} holds {not_finite_text(count, channels, spike_times, beyond=beyond)}. Remove "
                         f"{'' if spike_times else 'or fill '}each such {what} before the call.")
    if labels:
        refuse_labels_without_an_order(named, data)


def uneven_shapes(data) -> Optional[Tuple[tuple, tuple]]:
    """The shapes of two parts of a list that numpy reads as no array, because its parts have different shapes. None
    for every other signal."""
    if not isinstance(data, (list, tuple)):
        return None
    try:
        np.asarray(data)
        return None
    except ValueError:
        shapes = []
    for part in data:
        shape = shape_of(part)
        if shape is None:
            return uneven_shapes(part)
        if shape not in shapes:
            shapes.append(shape)
        if len(shapes) == 2:
            return shapes[0], shapes[1]
    return None


def refuse_uneven_parts(name: str, data) -> None:
    """Refuse a signal that is a list of parts with different shapes, such as recordings with different numbers of
    channels, because such a list is no array of rows. ``name`` is the name of its stream."""
    uneven = uneven_shapes(data)
    if uneven:
        raise DataShapeError(f"{signal_name(name)} is a {type(data).__name__} of parts with different shapes, such as "
                             f"{uneven[0]} and {uneven[1]}, so it has no rows. A signal has the shape (n_samples, "
                             f"n_channels).")


def refuse_no_rows(name: str, data) -> None:
    """Refuse an argument that has no rows. ``name`` is the argument of a function that reads its rows as they are, such
    as a direct call of an estimator. An array without a value is too little data. An array of a single value and a
    list of parts with different shapes have a wrong shape. A number, None, a text and a record are no arrays."""
    refuse_uneven_parts(name, data)
    if not np.shape(data) or 0 in np.shape(data):
        refusal = (InsufficientDataError if np.shape(data) else
                   DataShapeError if isinstance(data, (np.ndarray, torch.Tensor)) else TypeError)
        raise refusal(wrong_value(f"`{name}`", data, "an array of one or more rows"))


def rows_of_a_direct_call(**rows) -> List[np.ndarray]:
    """The rows of a direct call of an estimator without a network as arrays of 64 bits. ``rows`` gives them under the
    name of their argument. An argument without rows is refused (:func:`refuse_no_rows`), and so are arguments with
    different numbers of rows. Rows that hold a value that is NaN or infinite are refused, as a call of the library
    refuses such a signal (:func:`refuse_not_finite`). Such an estimator computes in 64 bits, so a value beyond the
    range of 32 bits is a finite number for it. Every column gets a finite variance
    (:func:`_with_finite_variances`). The values of a row follow each other in memory, because the last digits of a
    product of two matrices depend on this order."""
    arrays = []
    for name, data in rows.items():
        data = plain_numbers(data)
        refuse_no_rows(name, data)
        refuse_not_finite(f"`{name}`", data, in_single_precision=False)
        arrays.append(_with_finite_variances(np.ascontiguousarray(as_array(data, float))))
    counts = [len(array) for array in arrays]
    if len(set(counts)) > 1:
        raise DataShapeError(f"Every argument must have the same number of rows, because one row of each is one "
                             f"observation. {listed_as([f'`{name}` has {n}' for name, n in zip(rows, counts)])}.")
    return arrays


def _with_finite_variances(rows: np.ndarray) -> np.ndarray:
    """``rows`` with a finite variance in every column. A value above 1.3e154 has an infinite square in 64 bits, so its
    column has an infinite variance. Such a column is divided by the power of two above its largest value. An
    estimator that reads the correlations or the standardized columns has the same value on every scale of a column.
    The divisor is a power of two, so the division rounds only values below 1e-307 of the largest one. Every other
    column stays as it is."""
    with np.errstate(over='ignore', invalid='ignore'):
        infinite = ~np.isfinite(rows.var(axis=0))
    if not infinite.any():
        return rows
    power = np.frexp(np.abs(rows).max(axis=0))[1]
    return np.ldexp(rows, np.where(infinite, -power, 0))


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


def _tensor_of(array: np.ndarray, kind: type) -> torch.Tensor:
    """``array`` as a tensor of the floats ``kind``. torch reads no array of objects, of long doubles, of the other
    order of bytes or with a negative stride, so the tensor of such an array holds a copy of it. torch warns about an
    array that is read-only, such as the values of a table of pandas or a file that numpy maps into the memory. The
    library writes into no signal, so it leaves this warning out and copies nothing."""
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='The given NumPy array is not writable')
            return torch.as_tensor(array, dtype=torch.float32 if kind is np.float32 else torch.float64)
    except (TypeError, ValueError):
        return torch.from_numpy(array.astype(kind))


def float_tensor(data, in_single_precision: bool = True) -> torch.Tensor:
    """``data`` as a float32 tensor, converting a tensor rather than copying it. With ``in_single_precision=False``
    the tensor has the type of floats that keeps every value of ``data`` (:func:`float_type_of`). The series of a
    quantity over time have this type, because the preprocessing and the check of the signals read them before
    the rows of 32 bits are built."""
    data = plain_numbers(data)
    if in_single_precision or float_type_of(data) is np.float32:
        if torch.is_tensor(data):
            return data.float()
        return _tensor_of(np.asarray(data, dtype=np.float32), np.float32)
    if torch.is_tensor(data):
        return data.double()
    return torch.from_numpy(np.asarray(data).astype(np.float64))


def form_of(value) -> str:
    """What a network or a function of the caller took or returned, as a message names it: the shape of a tensor, or
    the type."""
    if isinstance(value, torch.Tensor):
        return f"a tensor of shape {tuple(value.shape)}"
    if isinstance(value, (tuple, list)):
        return f"a {type(value).__name__} ({', '.join(form_of(item) for item in value)})"
    return f"an object of the type {type(value).__name__!r}"


def with_window_axis(t: torch.Tensor) -> torch.Tensor:
    """A 2-D ``(N, C)`` tensor with the trailing window axis of 1 every stream carries inside the library;
    any other tensor as it is."""
    return t.unsqueeze(-1) if t.ndim == 2 else t


def as_tensor(data) -> torch.Tensor:
    """The series of a quantity over time as a tensor. A tensor stays as it is. An array becomes floats of the type
    that keeps every value of it (:func:`float_type_of`), because the preprocessing and the check of the signals
    read the series before the rows of 32 bits are built."""
    return data if isinstance(data, torch.Tensor) else _tensor_of(data, float_type_of(data))


def placed(rows, device: torch.device):
    """The rows on ``device``: a tensor, or the pair (rest of X, conditioning set) of the joint term of a
    difference."""
    if isinstance(rows, tuple):
        return tuple(part.to(device) for part in rows)
    return rows.to(device)
