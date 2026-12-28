# neural_mi/estimators/gaussian.py
"""The information between Gaussian variables that have the covariance of the rows, in nats.

Each row is one vector. A row that is a window is flattened, so the covariance holds the cross-covariance at
every lag inside the window. The value has a closed form in the log-determinants of three or four covariance
matrices. On one channel and one sample per side it is ``-0.5 * log(1 - r**2)`` for the correlation coefficient
``r``. On several channels it is the same sum over the canonical correlations. Given a conditioning group it reads
the partial correlations given that group. The estimator trains nothing and takes milliseconds, so it gives the
linear answer beside a trained estimate on the same rows.

Every log-determinant reads a block of one matrix, the correlation matrix of all the channels with a ridge on its
diagonal. The value is invariant to the scale of each channel, so the correlation matrix gives the value of the
covariance. The ridge keeps each logarithm finite when channels are collinear. A direction without variance then
has the ridge as its eigenvalue in every block that holds it, so its logarithm cancels between the blocks. The
log-determinants come from a triangular factor of the rows. The matrix itself would have rounding errors that reach
the size of the default ridge when hundreds of channels are collinear. The information is never below 0, so a value
that rounding puts below 0 is returned as 0.

Rows with a value that is NaN or infinite have no covariance, so :func:`gaussian_mi` and :func:`gaussian_cmi` refuse
them. The message gives the argument, the count of such values and their channels.
"""
import warnings
from typing import Optional, Sequence

import numpy as np

from neural_mi.data.arrays import rows_of_a_direct_call
from neural_mi.defaults import default_of
from neural_mi.exceptions import InsufficientDataError
from neural_mi.messages import user_stacklevel
from neural_mi.places import check_options
from neural_mi.transforms import constant_columns


def _flat(rows) -> np.ndarray:
    """The rows as vectors in double precision. A row that is a window becomes one vector."""
    array = np.asarray(rows, dtype=np.float64)
    return array.reshape(len(array), -1)


def _factor(parts: Sequence[np.ndarray]) -> np.ndarray:
    """The triangular factor ``R`` of the channels of ``parts`` side by side, each centred and scaled to a sum of
    squares of 1. ``R.T @ R`` is the correlation matrix of the channels. A constant channel
    (:func:`neural_mi.transforms.constant_columns`) is a column of zeros."""
    rows = np.hstack(parts)
    flat = constant_columns(rows)
    rows -= rows.mean(axis=0)
    rows[:, flat] = 0.0
    scale = np.sqrt((rows ** 2).sum(axis=0))
    rows /= np.where(scale > 0, scale, 1.0)
    return np.linalg.qr(rows, mode='r')


def _logdet(factor: np.ndarray, ridge_fraction: float, *blocks: np.ndarray) -> float:
    """The log-determinant of the correlation matrix of the channels of ``blocks`` with ``ridge_fraction`` added to its
    diagonal, from the ``factor`` of all the channels (:func:`_factor`). It is the sum of the logarithms of the
    variance that the channels before each channel leave unexplained. A singular block occurs only without a ridge.
    The value is then undefined, so the estimator refuses the block. An unexplained variance of the size of the
    rounding counts as 0 there."""
    index = np.concatenate(blocks)
    with_ridge = np.vstack([factor[:, index], np.sqrt(ridge_fraction) * np.eye(len(index))])
    unexplained = np.diag(np.linalg.qr(with_ridge, mode='r')) ** 2
    rounding = 0.0 if ridge_fraction else len(index) * np.finfo(float).eps * unexplained.max()
    if unexplained.min() <= rounding:
        raise ValueError("The covariance of the rows is singular, because some channels are linear combinations of "
                         "the others. nmi.Estimator('gaussian', ridge_fraction=0) adds no ridge. A ridge_fraction "
                         f"above 0, as in nmi.Estimator('gaussian', ridge_fraction={default_of('ridge_fraction'):g}), "
                         "keeps every log-determinant finite.")
    return float(np.log(unexplained).sum())


def _channels(*widths: int):
    """The indices of the channels of each part, for parts of ``widths`` channels side by side."""
    edges = np.cumsum((0,) + widths)
    return [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:])]


def _check_rows(n_rows: int, dimension: int, warn_rows_per_dimension_below: float) -> None:
    """Refuse rows that are not more numerous than the dimensions of a row, and warn about too few rows."""
    if n_rows <= dimension:
        raise InsufficientDataError(
            f"The Gaussian estimator needs more rows than the dimensions of a row. It got {n_rows} "
            f"{'row' if n_rows == 1 else 'rows'} of {dimension} dimensions, so their covariance is singular and the "
            f"ridge alone would decide the value. "
            f"Use fewer channels, a shorter window or more data.")
    if n_rows < warn_rows_per_dimension_below * dimension:
        warnings.warn(
            f"The Gaussian estimator reads {n_rows} rows of {dimension} dimensions, fewer than "
            f"nmi.Estimator('gaussian', warn_rows_per_dimension_below={warn_rows_per_dimension_below:g}) times the dimensions. Its value is "
            f"then biased upward. A row of a window has the channels times the samples of the window as its "
            f"dimensions.", UserWarning, stacklevel=user_stacklevel())


def gaussian_mi(x, y, ridge_fraction: float = default_of('ridge_fraction'),
                warn_rows_per_dimension_below: float = default_of('warn_rows_per_dimension_below'),
                seed: Optional[int] = None) -> float:
    """``I(X; Y)`` of Gaussian variables with the covariance of the rows, in nats, one row per observation.

    ``0.5 * (log det C_X + log det C_Y - log det C_XY)``, where ``C`` is the correlation matrix of the flattened
    rows with the ridge ``ridge_fraction`` on its diagonal. ``seed`` is unused, since the value has no random part.
    The task passes it to every estimator without a network.
    """
    check_options('gaussian_mi', ridge_fraction=ridge_fraction,
                  warn_rows_per_dimension_below=warn_rows_per_dimension_below)
    x, y = map(_flat, rows_of_a_direct_call(x=x, y=y))
    _check_rows(len(x), x.shape[1] + y.shape[1], warn_rows_per_dimension_below)
    factor = _factor([x, y])
    ix, iy = _channels(x.shape[1], y.shape[1])
    return max(0.5 * (_logdet(factor, ridge_fraction, ix) + _logdet(factor, ridge_fraction, iy)
                      - _logdet(factor, ridge_fraction, ix, iy)), 0.0)


def gaussian_cmi(x, y, z, ridge_fraction: float = default_of('ridge_fraction'),
                 warn_rows_per_dimension_below: float = default_of('warn_rows_per_dimension_below'),
                 seed: Optional[int] = None) -> float:
    """``I(X; Y | Z)`` of Gaussian variables with the covariance of the rows, in nats, one row per observation.

    ``0.5 * (log det C_XZ + log det C_YZ - log det C_Z - log det C_XYZ)``, with ``C`` as for :func:`gaussian_mi`.
    For transfer entropy this value is half the Granger causality statistic.
    """
    check_options('gaussian_cmi', ridge_fraction=ridge_fraction,
                  warn_rows_per_dimension_below=warn_rows_per_dimension_below)
    x, y, z = map(_flat, rows_of_a_direct_call(x=x, y=y, z=z))
    _check_rows(len(x), x.shape[1] + y.shape[1] + z.shape[1], warn_rows_per_dimension_below)
    factor = _factor([x, y, z])
    ix, iy, iz = _channels(x.shape[1], y.shape[1], z.shape[1])
    return max(0.5 * (_logdet(factor, ridge_fraction, ix, iz) + _logdet(factor, ridge_fraction, iy, iz)
                      - _logdet(factor, ridge_fraction, iz) - _logdet(factor, ridge_fraction, ix, iy, iz)), 0.0)
