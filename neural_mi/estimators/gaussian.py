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
has the ridge as its eigenvalue in every block that holds it, so its logarithm cancels between the blocks.

Rows with a value that is NaN or infinite have no covariance, so :func:`gaussian_mi` and :func:`gaussian_cmi` refuse
them. The message gives the argument, the count of such values and their channels.
"""
import warnings
from typing import Optional, Sequence

import numpy as np

from neural_mi.data.arrays import refuse_rows_that_are_not_finite
from neural_mi.defaults import BASE_PARAMS_SCHEMA, default_of
from neural_mi.messages import user_stacklevel
from neural_mi.places import check_value
from neural_mi.transforms import columns_without_variance


def _flat(rows) -> np.ndarray:
    """The rows as vectors in double precision. A row that is a window becomes one vector."""
    array = np.asarray(rows, dtype=np.float64)
    return array.reshape(len(array), -1)


def _check_options(function: str, ridge_fraction, warn_rows_per_dimension_below) -> None:
    """Refuse a value of an option that its entry does not take (``places.check_value``), as a call through
    ``nmi.Estimator('gaussian', ...)`` does before any work. ``function`` names the function in the message."""
    for name, value in (('ridge_fraction', ridge_fraction),
                        ('warn_rows_per_dimension_below', warn_rows_per_dimension_below)):
        check_value(f"{function}({name}=...)", BASE_PARAMS_SCHEMA[name], value)


def _correlation(parts: Sequence[np.ndarray], ridge_fraction: float) -> np.ndarray:
    """The correlation matrix of the channels of ``parts`` side by side, with ``ridge_fraction`` added to its
    diagonal. A channel without variance (:func:`neural_mi.transforms.columns_without_variance`) has a row and a
    column of zeros, so the ridge alone is its entry on the diagonal."""
    rows = np.hstack(parts)
    covariance = np.atleast_2d(np.cov(rows, rowvar=False))
    flat = columns_without_variance(rows)
    covariance[flat, :] = 0.0
    covariance[:, flat] = 0.0
    scale = np.sqrt(np.diag(covariance))
    scale = np.where(scale > 0, scale, 1.0)
    return covariance / np.outer(scale, scale) + ridge_fraction * np.eye(len(covariance))


def _logdet(matrix: np.ndarray, *blocks: np.ndarray) -> float:
    """The log-determinant of the block of ``matrix`` on the channels of ``blocks``. A singular block occurs only
    without a ridge, and the value is then undefined, so the estimator refuses it."""
    index = np.concatenate(blocks)
    sign, value = np.linalg.slogdet(matrix[np.ix_(index, index)])
    if sign <= 0:
        raise ValueError("The covariance of the rows is singular, because some channels are linear combinations of "
                         "the others. nmi.Estimator('gaussian', ridge_fraction=0) adds no ridge. A ridge_fraction "
                         "above 0, as in "
                         "nmi.Estimator('gaussian', ridge_fraction=1e-6), keeps every log-determinant "
                         "finite.")
    return float(value)


def _channels(*widths: int):
    """The indices of the channels of each part, for parts of ``widths`` channels side by side."""
    edges = np.cumsum((0,) + widths)
    return [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:])]


def _check_rows(n_rows: int, dimension: int, warn_rows_per_dimension_below: float) -> None:
    """Refuse rows that are not more numerous than the dimensions of a row, and warn about too few rows."""
    if n_rows <= dimension:
        raise ValueError(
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
    The task passes it to every estimator.
    """
    _check_options('gaussian_mi', ridge_fraction, warn_rows_per_dimension_below)
    refuse_rows_that_are_not_finite(x=x, y=y)
    x, y = _flat(x), _flat(y)
    _check_rows(len(x), x.shape[1] + y.shape[1], warn_rows_per_dimension_below)
    matrix = _correlation([x, y], ridge_fraction)
    ix, iy = _channels(x.shape[1], y.shape[1])
    return 0.5 * (_logdet(matrix, ix) + _logdet(matrix, iy) - _logdet(matrix, ix, iy))


def gaussian_cmi(x, y, z, ridge_fraction: float = default_of('ridge_fraction'),
                 warn_rows_per_dimension_below: float = default_of('warn_rows_per_dimension_below'),
                 seed: Optional[int] = None) -> float:
    """``I(X; Y | Z)`` of Gaussian variables with the covariance of the rows, in nats, one row per observation.

    ``0.5 * (log det C_XZ + log det C_YZ - log det C_Z - log det C_XYZ)``, with ``C`` as for :func:`gaussian_mi`.
    For transfer entropy this value is half the Granger causality statistic.
    """
    _check_options('gaussian_cmi', ridge_fraction, warn_rows_per_dimension_below)
    refuse_rows_that_are_not_finite(x=x, y=y, z=z)
    x, y, z = _flat(x), _flat(y), _flat(z)
    _check_rows(len(x), x.shape[1] + y.shape[1] + z.shape[1], warn_rows_per_dimension_below)
    matrix = _correlation([x, y, z], ridge_fraction)
    ix, iy, iz = _channels(x.shape[1], y.shape[1], z.shape[1])
    return 0.5 * (_logdet(matrix, ix, iz) + _logdet(matrix, iy, iz) - _logdet(matrix, iz)
                  - _logdet(matrix, ix, iy, iz))
