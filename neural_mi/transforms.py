# neural_mi/transforms.py
"""Changes to the streams before rows are built, made only when asked.

``Preprocessing(channel_transform=..., time_transform=...)`` transforms each continuous stream (X,
Y and W apart) before the library builds rows from it. A channel transform acts
across a stream's channels at each time point, a time transform along each
channel's time axis. The built-in ones are invertible, so they leave the
information a stream carries in place:

- channel: :class:`Standardize`, :class:`ZCA`, :class:`PCA` and :class:`Copula`,
  which leave every quantity unchanged (``PCA(n_components=k)`` below the
  channel count drops components, and warns);
- time: :class:`ARWhitening`, which leaves the rate quantities unchanged in the
  limit of long windows and changes every other quantity, which warns.

A transform of your own subclasses :class:`Transform`: it declares its
``domain``, learns from a stream in ``fit`` and applies in ``transform``. The
library cannot check that it preserves information and says so.

The check of the streams, which changes nothing, is in :mod:`neural_mi.data.check`. Three names of the module
serve other parts as well. :func:`constant_channels` says which channels are constant for the transforms, for the
scaling of the input of an encoder and for the data check. :func:`columns_without_variance` says which columns have
one value in every row, for an estimator that divides by the spread of a column. :data:`RATE_QUANTITIES` lists the
quantities that a time transform leaves unchanged.
"""
import copy
import inspect
import math
import warnings
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from scipy.signal import lfilter
from scipy.stats import norm

from neural_mi.config import SIGNALS
from neural_mi.data.arrays import as_array
from neural_mi.data.processors import builds_its_rows
from neural_mi.messages import signal_name, user_stacklevel
from neural_mi.places import check_value, listed_as, read_as, register_transform, wrong_value

# The public names of the module: the transforms. The helpers that other modules import are no public names.
__all__ = ['Transform', 'Standardize', 'ZCA', 'PCA', 'Copula', 'ARWhitening']

# The rate quantities: their value is unchanged when each process is filtered invertibly by its own past.
RATE_QUANTITIES = ('mi_rate', 'transfer_entropy', 'conditional_transfer_entropy',
                   'directed_information_rate', 'instantaneous_exchange')


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

class Transform:
    """A change to one stream, learned from that stream and applied to it.

    ``domain`` is ``'channel'``, a transform across channels at each time
    point, or ``'time'``, a transform along each channel's time axis. ``fit``
    and ``transform`` take a 2-D array of shape ``(n, n_channels)``: a series,
    or for a channel transform every time point of every row of a stream passed
    in rows. The library fits a fresh copy on each stream. ``invertible`` says
    whether the transform keeps the information a stream carries. The
    transforms of the library set it. The library reads it on :class:`PCA`
    alone, to warn when a fit drops components. It does not read it on a
    transform of your own and warns about every such transform.
    """
    domain = 'channel'
    invertible = False

    def fit(self, data: np.ndarray) -> 'Transform':
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    def label(self) -> str:
        """The name ``result.settings`` records."""
        return type(self).__name__


# A channel counts as constant when its standard deviation is no more than this share of the largest of its
# stream, a numerical tolerance well below any variation that a recording in any unit carries.
CONSTANT_SHARE = 1e-8


def _one_value(lowest, highest) -> np.ndarray:
    """Which channels have one value: those whose largest value ``highest`` is their smallest ``lowest``. The two
    ends are compared in place of the standard deviation. In 64 bits the mean of 2000 values of 0.1 is not 0.1, so
    the standard deviation of such a channel comes out as 1.4e-17 and not as zero."""
    return np.asarray(highest) == np.asarray(lowest)


def constant_channels(std: np.ndarray, lowest: Optional[np.ndarray] = None,
                      highest: Optional[np.ndarray] = None) -> np.ndarray:
    """Which channels are constant: those whose spread is no more than :data:`CONSTANT_SHARE` of the largest,
    and every channel when none varies.

    ``std`` is the standard deviation of each channel, ``lowest`` its smallest value and ``highest`` its largest. A
    channel of one value (:func:`_one_value`) does not vary, so its spread counts as 0 whatever the arithmetic gives
    as its standard deviation. The two ends are for a spread that is the standard deviation about the mean.
    :meth:`neural_mi.models.embeddings.ChannelScaling.fit` without centring measures the root mean square about
    zero, so it passes neither."""
    std = np.asarray(std, dtype=float)
    if lowest is not None and highest is not None:
        std = np.where(_one_value(lowest, highest), 0.0, std)
    floor = CONSTANT_SHARE * float(std.max()) if std.size and std.max() > 0 else 0.0
    return std <= floor


def columns_without_variance(rows: np.ndarray) -> np.ndarray:
    """Which columns of the 2-D array ``rows`` have one value in every row (:func:`_one_value`), for an estimator that
    divides by the spread of each column. A column that varies, however little, is no such column.
    :func:`constant_channels` is the wider judgement of the transforms. It compares the spread of a channel with the
    largest of its stream."""
    rows = np.asarray(rows, dtype=float)
    return _one_value(rows.min(axis=0), rows.max(axis=0)) if len(rows) else np.ones(rows.shape[1], dtype=bool)


def _ends(data) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """The smallest and the largest value of each channel of ``data``. Data without a row have neither."""
    columns = as_array(data)
    return (columns.min(axis=0), columns.max(axis=0)) if len(columns) else (None, None)


def _mean(data) -> np.ndarray:
    """The mean of each channel of ``data``, the value that a transform subtracts before it scales or filters. The
    mean of a channel of one value (:func:`_one_value`) is that value, whatever the arithmetic gives, so such a channel
    is 0 in every row once it is centred and has no variance to scale or to filter."""
    mean = data.mean(axis=0)
    lowest, highest = _ends(data)
    flat = None if lowest is None else _one_value(lowest, highest)
    return mean if flat is None or not flat.any() else np.where(flat, lowest, mean)


def _spread(std: np.ndarray, lowest: Optional[np.ndarray] = None, highest: Optional[np.ndarray] = None) -> np.ndarray:
    """The standard deviations to divide by: a constant channel (:func:`constant_channels`) keeps its scale
    instead of being divided by it."""
    return np.where(constant_channels(std, lowest, highest), 1.0, std)


class Standardize(Transform):
    """Each channel centred and divided by its standard deviation. A constant channel is centred only."""
    invertible = True
    label = 'std'

    def fit(self, data):
        self.mean_ = _mean(data)
        self.scale_ = _spread(data.std(axis=0), *_ends(data))
        return self

    def transform(self, data):
        return (data - self.mean_) / self.scale_


class ZCA(Transform):
    """The channels sphered: centred and multiplied by the inverse square root of their covariance, which
    keeps them as close to the originals as sphering can. A principal direction whose variance is below 1e-8 of the
    largest, so its standard deviation is below a ten-thousandth of the largest, is not sphered. Its variance is
    raised to that share before the inverse root is taken, so it comes out with a standard deviation below 1. A
    constant channel is 0 in every row once it is centred. It stays 0."""
    invertible = True
    label = 'zca'

    def fit(self, data):
        self.mean_ = _mean(data)
        centred = data - self.mean_
        cov = centred.T @ centred / max(len(data) - 1, 1)
        u, s, _ = np.linalg.svd(cov)
        s = np.maximum(s, 1e-8 * float(s.max()) if s.size and s.max() > 0 else 1e-8)
        self.matrix_ = u @ np.diag(1.0 / np.sqrt(s)) @ u.T
        return self

    def transform(self, data):
        return (data - self.mean_) @ self.matrix_.T


class PCA(Transform):
    """The channels rotated onto their principal axes, largest variance first, after centring.

    With ``n_components`` below the channel count only the first components are
    kept. A cut by variance can drop the information, which need not lie in the
    directions of largest variance, so the library warns. An ``n_components``
    above the channel count keeps every component. The library warns there too.
    A constant channel is 0 in every row once it is centred, so it adds no
    variance to any axis.
    """
    invertible = True

    def __init__(self, n_components: Optional[int] = None):
        # A count of components, with the one check of a count (places.check_value).
        entry = {'type': int, 'min': 1, 'default': None}
        check_value("PCA(n_components=...)", entry, n_components)
        self.n_components = read_as(entry, n_components)

    @property
    def label(self) -> str:
        return 'pca' if self.n_components is None else f'pca(n_components={self.n_components})'

    def fit(self, data):
        self.mean_ = _mean(data)
        centred = data - self.mean_
        cov = centred.T @ centred / max(len(data) - 1, 1)
        u, _, _ = np.linalg.svd(cov)
        k = u.shape[1] if self.n_components is None else min(self.n_components, u.shape[1])
        self.components_ = u[:, :k]
        self.invertible = k == u.shape[1]
        return self

    def transform(self, data):
        return (data - self.mean_) @ self.components_


class Copula(Transform):
    """Each channel mapped through its own empirical distribution to a standard normal (its ranks, mid-ranks
    for ties). The map is monotone in every channel, so it keeps the information and removes the scale and
    the shape of each channel's distribution."""
    invertible = True
    label = 'copula'

    def fit(self, data):
        self.sorted_ = np.sort(data, axis=0)
        return self

    def transform(self, data):
        n = len(self.sorted_)
        out = np.empty_like(data, dtype=float)
        for j in range(data.shape[1]):
            below = np.searchsorted(self.sorted_[:, j], data[:, j], side='left')
            through = np.searchsorted(self.sorted_[:, j], data[:, j], side='right')
            rank = below + (through - below + 1) / 2.0
            out[:, j] = norm.ppf(np.clip((rank - 0.5) / n, 0.5 / n, 1.0 - 0.5 / n))
        return out


def _autocovariance(x: np.ndarray, max_lag: int) -> np.ndarray:
    """The biased autocovariance of a centred series at lags 0 to ``max_lag``, by FFT. A NaN marks a row
    without a value: the sums skip every pair that contains one, and the count of the rows with a value
    divides them."""
    present = np.isfinite(x)
    n = int(present.sum()) if not present.all() else len(x)
    x = np.where(present, x, 0.0)
    size = 1 << (2 * len(x) - 1).bit_length()
    spectrum = np.fft.rfft(x, size)
    return np.fft.irfft(spectrum * np.conj(spectrum), size)[:max_lag + 1] / max(n, 1)


def _levinson(r: np.ndarray) -> Tuple[list, np.ndarray]:
    """The autoregressive fits of every order to ``len(r) - 1`` from an autocovariance: the coefficients of
    each order and the variance each leaves unpredicted (Levinson-Durbin)."""
    max_order = len(r) - 1
    coefficients, errors = [np.zeros(0)], [r[0]]
    a = np.zeros(0)
    error = r[0]
    for p in range(1, max_order + 1):
        if error <= 0:
            break
        k = (r[p] - np.dot(a, r[p - 1:0:-1])) / error
        a = np.concatenate([a - k * a[::-1], [k]])
        error = error * (1.0 - k * k)
        coefficients.append(a)
        errors.append(error)
    return coefficients, np.asarray(errors)


def max_ar_order(n: int) -> int:
    """The largest order the AIC search considers for a series of ``n`` samples: ``10 log10(n)``, the default
    of R's ``ar``, and below ``n``."""
    return max(1, min(n - 1, int(10 * math.log10(max(n, 2)))))


class ARWhitening(Transform):
    """Each channel filtered by its own autoregressive fit, leaving what its past does not predict.

    The order is chosen per channel by AIC among the fits of Levinson-Durbin up
    to :func:`max_ar_order`, unless ``order`` fixes it. The filter starts from
    rest, so the series keeps its length and every stream stays aligned with
    the others and with its clock. Its first ``order`` samples are predicted
    from a partial past. A row without a value (NaN) takes no part in the fit,
    and the filter gives NaN to each row whose past reaches it. A constant
    channel is 0 in every row once it is centred. Its fit has the order 0, so
    the channel is centred only.

    Filtering each process invertibly by its own past leaves the rate
    quantities unchanged in the limit of long windows (``mi_rate``, transfer
    entropy, conditional transfer entropy, the directed information rate,
    instantaneous exchange). Every other quantity changes.
    """
    domain = 'time'
    invertible = True

    def __init__(self, order: Optional[int] = None):
        # A count of past steps, with the one check of a count (places.check_value).
        entry = {'type': int, 'min': 0, 'default': None}
        check_value("ARWhitening(order=...)", entry, order)
        self.order = read_as(entry, order)

    @property
    def label(self) -> str:
        return 'ar' if self.order is None else f'ar(order={self.order})'

    def fit(self, data):
        present = np.isfinite(data).all(axis=1)
        self.mean_ = _mean(data if present.all() else data[present])
        n = int(present.sum())
        cap = max_ar_order(n) if self.order is None else min(self.order, n - 1)
        self.coefficients_, self.predicted_ = [], []
        for j in range(data.shape[1]):
            r = _autocovariance(data[:, j] - self.mean_[j], cap)
            fits, errors = _levinson(r)
            if r[0] <= 0:
                chosen = 0
            elif self.order is None:
                aic = n * np.log(np.maximum(errors, 1e-300)) + 2 * np.arange(len(errors))
                chosen = int(np.argmin(aic))
            else:
                chosen = len(fits) - 1
            self.coefficients_.append(fits[chosen])
            self.predicted_.append(float(1.0 - errors[chosen] / r[0]) if r[0] > 0 else 0.0)
        return self

    def transform(self, data):
        out = np.empty_like(data, dtype=float)
        for j, a in enumerate(self.coefficients_):
            out[:, j] = lfilter(np.r_[1.0, -a], [1.0], data[:, j] - self.mean_[j])
        return out


CHANNEL_TRANSFORMS = {'std': Standardize, 'zca': ZCA, 'pca': PCA, 'copula': Copula}
TIME_TRANSFORMS = {'ar': ARWhitening}
# The rule on a name that a place does not have reads the arguments of the transforms (neural_mi/places.py).
for _setting, _table in (('channel_transform', CHANNEL_TRANSFORMS), ('time_transform', TIME_TRANSFORMS)):
    for _transform in _table.values():
        register_transform(_transform.__name__, tuple(inspect.signature(_transform).parameters), _setting)


def _resolve(value, table: Dict[str, type], domain: str) -> Optional[Transform]:
    if value is None:
        return None
    if isinstance(value, str):
        if value not in table:
            raise ValueError(wrong_value(f"nmi.Preprocessing({domain}_transform=...)", value,
                                         f"{listed_as([repr(n) for n in sorted(table)], 'or')} or a Transform of "
                                         f"your own"))
        return table[value]()
    if isinstance(value, type) and issubclass(value, Transform):
        value = value()
    if not isinstance(value, Transform):
        raise TypeError(wrong_value(f"nmi.Preprocessing({domain}_transform=...)", value, "a name or a Transform"))
    if value.domain != domain:
        raise ValueError(f"Preprocessing({domain}_transform=...) got {value.label}, whose domain is "
                         f"{value.domain!r}. Pass it as Preprocessing({value.domain}_transform=...).")
    return value


def resolve(preprocessing) -> Dict[str, Optional[Transform]]:
    """The transforms a ``Preprocessing`` asks for, by domain: ``{'time': ..., 'channel': ...}``."""
    settings = preprocessing.settings() if preprocessing is not None else {}
    return {'time': _resolve(settings.get('time_transform'), TIME_TRANSFORMS, 'time'),
            'channel': _resolve(settings.get('channel_transform'), CHANNEL_TRANSFORMS, 'channel')}


def describe(preprocessing) -> Optional[Dict[str, str]]:
    """What ``result.settings`` records of a ``Preprocessing``: the label of each transform it applies, under the
    name of its setting."""
    if preprocessing is None:
        return None
    transforms = resolve(preprocessing)
    return {f'{domain}_transform': t.label for domain, t in transforms.items() if t is not None} or None


# ---------------------------------------------------------------------------
# Applying them to the streams of a call
# ---------------------------------------------------------------------------

def _as_array(data) -> np.ndarray:
    if torch.is_tensor(data):
        return data.detach().cpu().numpy().astype(float)
    return np.asarray(data, dtype=float)


def _like(original, array: np.ndarray):
    """``array`` as a tensor or as an array, as ``original`` is. It takes the dtype of ``original`` when that is a
    type of floats with 32 bits or more. The transformed values of integers or of bools are no whole numbers, and
    floats of 16 bits have fewer digits than the rows of a call, so both stay the floats that the transform returns."""
    if torch.is_tensor(original):
        keeps = original.is_floating_point() and original.element_size() >= 4
        return torch.as_tensor(array, dtype=original.dtype if keeps else None)
    if isinstance(original, np.ndarray) and np.issubdtype(original.dtype, np.floating) and original.itemsize >= 4:
        return array.astype(original.dtype)
    return array


def _channels_last(array: np.ndarray) -> Tuple[np.ndarray, tuple]:
    """A stream's channels as columns: a series as it is, rows with every time point of every row a sample."""
    if array.ndim == 1:
        return array[:, None], (array.shape, None)
    if array.ndim == 2:
        return array, (array.shape, None)
    moved = np.moveaxis(array, 1, -1)
    return moved.reshape(-1, array.shape[1]), (array.shape, moved.shape)


def _restore(columns: np.ndarray, layout: tuple) -> np.ndarray:
    shape, moved = layout
    if moved is None:
        return columns.reshape(shape[0], -1) if len(shape) == 2 else columns[:, 0] if columns.shape[1] == 1 \
            else columns
    return np.moveaxis(columns.reshape(*moved[:-1], columns.shape[1]), -1, 1)


def apply_preprocessing(streams: Dict[str, Any], processors: Dict[str, Optional[str]], preprocessing, *,
                        quantity: str, rate: bool, trains: bool = True,
                        missing: Optional[Dict[str, np.ndarray]] = None) -> 'OrderedDict[str, Any]':
    """The streams of a call, each transformed as ``preprocessing`` asks before rows are built from it.

    ``processors`` names each stream's processor (``None`` for a regularly
    sampled series or rows passed in). Each transform is fitted on one stream
    at a time, the time transform first and the channel transform on what it
    leaves. A spike-time or categorical stream takes neither, and rows passed in
    built take the channel transform only; both say so. ``quantity`` names the
    call in messages and ``rate`` says whether it is a rate quantity, which a
    time transform leaves unchanged; any other quantity warns. ``trains`` says
    whether the call trains a network, whose encoder scales the rows of a spike
    signal.

    ``missing`` marks the rows of a series that have no sample of their own,
    whose values are NaN (:func:`neural_mi.data.offsets.grid_rows`). A time
    transform reads them as NaN, and a row that it computes from one of them is
    missing as well. The channel transform is fitted on the other rows. Every
    missing row is NaN in the result.
    """
    out = OrderedDict(streams)
    if preprocessing is None:
        return out
    transforms = resolve(preprocessing)
    if transforms['time'] is None and transforms['channel'] is None:
        return out
    for t in transforms.values():
        if t is not None and type(t) not in (*CHANNEL_TRANSFORMS.values(), *TIME_TRANSFORMS.values()):
            warnings.warn(
                f"Preprocessing applies {t.label}, a transform of your own. The library cannot check that "
                f"it keeps the information that the signals carry. An invertible transform keeps it. A transform "
                f"that drops, merges or clips values does not.",
                UserWarning, stacklevel=user_stacklevel())
    if transforms['time'] is not None and not rate:
        warnings.warn(
            f"Preprocessing(time_transform={transforms['time'].label!r}) filters each channel by its own past, which "
            f"changes what {quantity} measures. Only the rate quantities ({', '.join(RATE_QUANTITIES)}) "
            f"are unchanged by it, in the limit of long windows.",
            UserWarning, stacklevel=user_stacklevel())
    for name, data in streams.items():
        if data is None:
            continue
        processor = processors.get(name)
        if builds_its_rows(processor, data):
            if processor is None:
                warnings.warn(
                    f"Preprocessing leaves {signal_name(name)} as it is, because its rows are a list. A transform "
                    f"reads an array, as in np.asarray(data).",
                    UserWarning, stacklevel=user_stacklevel())
                continue
            settings = ("its bin_size and convert_counts_to_rates" if processor == 'spike' else "its encoding_method")
            warnings.warn(
                f"Preprocessing leaves {signal_name(name)}, a nmi.{SIGNALS[processor].__name__}() signal, as it is. "
                f"The settings of its record ({settings}) set the values of its rows."
                + (" Model(use_input_scaling=True), the default, divides the rows of a spike signal by one "
                   "number for the whole signal inside the network." if processor == 'spike' and trains else ""),
                UserWarning, stacklevel=user_stacklevel())
            continue
        array = _as_array(data)
        if array.ndim > 2 and transforms['time'] is not None:
            warnings.warn(
                f"Preprocessing(time_transform=...) leaves {signal_name(name)} as it is in time: it arrived as rows "
                f"built already, {tuple(array.shape)}, and has no single series to filter. Pass the series, so "
                f"that the window of the call or a named quantity builds the rows.",
                UserWarning, stacklevel=user_stacklevel())
        columns, layout = _channels_last(array)
        marks = None if missing is None or missing.get(name) is None else np.asarray(missing[name], dtype=bool)
        if marks is not None and marks.all():
            # No row is left to fit a transform on. The rows of the quantity give the reason, because every one of them
            # reads a missing row (neural_mi.data.offsets).
            continue
        if array.ndim <= 2 and transforms['time'] is not None:
            recorded = np.isfinite(columns).all(axis=1)
            columns = copy.deepcopy(transforms['time']).fit(columns).transform(columns)
            if marks is not None:
                # A row whose filter reads a missing row has no value of its own either.
                marks = marks | (recorded & ~np.isfinite(columns).all(axis=1))
        channel = transforms['channel']
        # A time transform can leave no row either, when each row that it computes reads a missing one.
        if channel is not None and (marks is None or not marks.all()):
            fitted = copy.deepcopy(channel).fit(columns if marks is None else columns[~marks])
            n_channels = columns.shape[1]
            if isinstance(fitted, PCA) and (fitted.n_components or 0) > n_channels:
                warnings.warn(
                    f"PCA(n_components={fitted.n_components}) exceeds the {n_channels} "
                    f"channel{'' if n_channels == 1 else 's'} of {signal_name(name)}, so PCA keeps every component. A "
                    f"signal has as many components as channels.",
                    UserWarning, stacklevel=user_stacklevel())
            if isinstance(fitted, PCA) and not fitted.invertible:
                warnings.warn(
                    f"PCA keeps {fitted.components_.shape[1]} of the {columns.shape[1]} components of "
                    f"{signal_name(name)}, those of largest variance. The information need not lie in them: a signal "
                    f"shared under larger private ones is cut first. n_components=None keeps every "
                    f"component and leaves every quantity unchanged.",
                    UserWarning, stacklevel=user_stacklevel())
            columns = fitted.transform(columns)
        if marks is not None:
            columns = np.array(columns, dtype=float)
            columns[marks] = np.nan
        out[name] = _like(data, _restore(columns, layout))
    return out
