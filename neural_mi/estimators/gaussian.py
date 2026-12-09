# neural_mi/estimators/gaussian.py
"""The information between Gaussian variables that have the covariance of the rows, in nats.

Each row is one vector. A row that is a window is flattened, so the covariance holds the cross-covariance at
every lag inside the window. The value has a closed form in the log-determinants of three or four covariance
matrices. On one channel and one sample per side it is ``-0.5 * log(1 - r**2)`` for the correlation coefficient
``r``. On several channels it is the same sum over the canonical correlations. Given a conditioning group it reads
the partial correlations given that group. The estimator trains nothing and takes milliseconds, so it gives the
linear answer beside a trained estimate on the same rows.
"""
import warnings
from typing import Optional, Sequence

import numpy as np

from neural_mi.messages import user_stacklevel


def _flat(rows) -> np.ndarray:
    """The rows as vectors in double precision. A row that is a window becomes one vector."""
    array = np.asarray(rows, dtype=np.float64)
    return array.reshape(len(array), -1)


def _logdet(parts: Sequence[np.ndarray], ridge_fraction: float) -> float:
    """The log-determinant of the covariance of ``parts`` side by side. The diagonal gets a ridge of
    ``ridge_fraction`` of the mean variance, so that the logarithm stays finite for channels that are nearly
    collinear."""
    data = np.hstack(parts)
    covariance = np.atleast_2d(np.cov(data, rowvar=False))
    covariance = covariance + ridge_fraction * float(np.trace(covariance)) / len(covariance) * np.eye(len(covariance))
    sign, value = np.linalg.slogdet(covariance)
    return float(value) if sign > 0 else float('-inf')


def _check_rows(n_rows: int, dimension: int, warn_rows_per_dimension_below: float) -> None:
    """Refuse rows that are not more numerous than the dimensions of a row, and warn about too few rows."""
    if n_rows <= dimension:
        raise ValueError(
            f"The Gaussian estimator needs more rows than the dimensions of a row. The call gives {n_rows} rows of "
            f"{dimension} dimensions, so their covariance is singular and the ridge alone would decide the value. "
            f"Use fewer channels, a shorter window or more data.")
    if n_rows < warn_rows_per_dimension_below * dimension:
        warnings.warn(
            f"The Gaussian estimator reads {n_rows} rows of {dimension} dimensions, fewer than "
            f"warn_rows_per_dimension_below={warn_rows_per_dimension_below:g} times the dimensions. Its value is "
            f"then biased upward. A row of a window has the channels times the samples of the window as its "
            f"dimensions.", UserWarning, stacklevel=user_stacklevel())


def gaussian_mi(x, y, ridge_fraction: float = 1e-6, warn_rows_per_dimension_below: float = 10.0,
                seed: Optional[int] = None) -> float:
    """``I(X; Y)`` of Gaussian variables with the covariance of the rows, in nats, one row per observation.

    ``0.5 * (log det C_X + log det C_Y - log det C_XY)``, where ``C`` is the covariance of the flattened rows.
    ``seed`` is unused, since the value has no random part. The task passes it to every estimator.
    """
    x, y = _flat(x), _flat(y)
    _check_rows(len(x), x.shape[1] + y.shape[1], warn_rows_per_dimension_below)
    return 0.5 * (_logdet([x], ridge_fraction) + _logdet([y], ridge_fraction) - _logdet([x, y], ridge_fraction))


def gaussian_cmi(x, y, z, ridge_fraction: float = 1e-6, warn_rows_per_dimension_below: float = 10.0,
                 seed: Optional[int] = None) -> float:
    """``I(X; Y | Z)`` of Gaussian variables with the covariance of the rows, in nats, one row per observation.

    ``0.5 * (log det C_XZ + log det C_YZ - log det C_Z - log det C_XYZ)``. For transfer entropy this value is half
    the Granger causality statistic.
    """
    x, y, z = _flat(x), _flat(y), _flat(z)
    _check_rows(len(x), x.shape[1] + y.shape[1] + z.shape[1], warn_rows_per_dimension_below)
    return 0.5 * (_logdet([x, z], ridge_fraction) + _logdet([y, z], ridge_fraction)
                  - _logdet([z], ridge_fraction) - _logdet([x, y, z], ridge_fraction))
