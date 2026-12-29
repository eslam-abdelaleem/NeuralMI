"""The units of information.

Every MI in the library is computed in nats. A result reports it in the units that the caller chose with
``Output(units=...)``, nats or bits. One bit is log(2) nats. This module is the one place that writes the
conversion, so every value and every message uses the same factor. It also names the fields of a result that are in
units of information (:func:`is_information`).
"""
import math
from typing import Any, Dict, Optional, Tuple

from neural_mi.defaults import BASE_PARAMS_SCHEMA, setting

# One bit is LN2 nats, so a value in nats times NATS_TO_BITS is the value in bits.
LN2 = math.log(2)
NATS_TO_BITS = 1.0 / LN2

# The units in which a result can report an MI.
UNITS = ('bits', 'nats')

# The fields that a network, a combination of terms or a fit reports in nats. analysis.assemble.convert_record converts
# them once when the caller asked for bits.
# The coefficients of a fit of the MI against gamma are MI values for each step of gamma: the slope of the linear fit
# and the two coefficients of the quadratic fit with the standard error of its quadratic term (analysis/ladder.py).
# The test statistic curvature_t is the absolute value of the quadratic coefficient divided by its standard error, so
# it has no unit. Saturations and participation ratios have none either.
MI_KEYS: Tuple[str, ...] = (
    'estimate', 'estimate_raw', 'train_mi', 'test_mi', 'train_mi_raw', 'train_mi_at_peak', 'band_train_mi_low',
    'band_train_mi_high', 'estimate_error', 'estimate_prediction_error', 'slope', 'curvature_slope',
    'curvature_coefficient', 'curvature_se', 'estimate_reverse', 'estimate_reverse_raw', 'estimate_reverse_error',
    'estimate_reverse_prediction_error',
)
MI_HISTORY_KEYS: Tuple[str, ...] = ('test_mi_history', 'train_mi_history')
# The fields that convert_record does not find in nats. A ceiling arrives in the units of the call. The spread of the
# training values at each gamma is converted where it is formed (analysis/estimate.py). An analysis computes the others
# from converted values.
MI_DERIVED_KEYS: Tuple[str, ...] = (
    'test_mi_ceiling', 'train_mi_ceiling', 'per_n_chunks_train_mi_ceiling', 'per_n_chunks_train_mi_ceiling_reverse',
    'per_n_chunks_train_mi_spread', 'per_n_chunks_train_mi_spread_reverse', 'null_distribution',
    'null_distribution_raw', 'estimate_matrix', 'baseline_mi', 'threshold_mi', 'best_restart_mi', 'mi_running_max',
    'plateau_mi',
)


def is_information(name: str) -> bool:
    """Whether the column ``name`` of a table of a result, or the entry ``name`` of its ``details``, is in units of
    information. ``dataframe`` has the mean and the spread of a field over the repeats under ``<field>_mean`` and
    ``<field>_std``. The key of each term of a quantity of several terms starts with ``mi_``, such as ``mi_xw_y``
    (``neural_mi/analysis/quantity.py``). The column of a swept setting contains the values of the setting, so a
    setting such as ``mi_weight`` is no such field."""
    field = name.removesuffix('_mean').removesuffix('_std')
    return (field in (*MI_KEYS, *MI_HISTORY_KEYS, *MI_DERIVED_KEYS)
            or (field.startswith('mi_') and field not in BASE_PARAMS_SCHEMA))


def units_of(to_bits: bool) -> Tuple[float, str]:
    """The factor that turns a value in nats into the reported units, and the name of those units: bits with
    ``to_bits``, nats otherwise."""
    return (NATS_TO_BITS if to_bits else 1.0), ('bits' if to_bits else 'nats')


def mi_report_units(settings: Optional[Dict[str, Any]] = None,
                    units: Optional[str] = None) -> Tuple[float, str]:
    """Scale factor and label for reporting an internal MI value to the caller.

    Every MI in this library is computed in nats and converted to the caller's
    ``units`` at the boundary. Anything that prints a value before that
    boundary, a warning or a log line, has to apply the same conversion, or the
    number it shows will not match the number the caller reads back.

    Parameters
    ----------
    settings : dict, optional
        The ``settings`` of the run. They have the setting ``units``.
    units : str, optional
        Used directly when the caller has the value but not the dict.

    Returns
    -------
    scale : float
        Multiply a nats value by this before displaying it.
    label : str
        ``'bits'`` or ``'nats'``, for the message.

    Examples
    --------
    >>> scale, units = mi_report_units({'units': 'bits'})
    >>> f"{0.6931 * scale:.3f} {units}"
    '1.000 bits'
    """
    return units_of((units or setting(settings or {}, 'units')) == 'bits')
