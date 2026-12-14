"""The units of information.

Every MI in the library is computed in nats. A result reports it in the units that the caller chose with
``Output(units=...)``, nats or bits. One bit is log(2) nats. This module is the one place that writes the
conversion, so every value and every message uses the same factor.
"""
import math
from typing import Any, Dict, Optional, Tuple

from neural_mi.defaults import setting

# One bit is LN2 nats, so a value in nats times NATS_TO_BITS is the value in bits.
LN2 = math.log(2)
NATS_TO_BITS = 1.0 / LN2

# The units in which a result can report an MI.
UNITS = ('bits', 'nats')


def units_of(to_bits: bool) -> Tuple[float, str]:
    """The factor that turns a value in nats into the reported units, and the name of those units: bits with
    ``to_bits``, nats otherwise."""
    return (NATS_TO_BITS if to_bits else 1.0), ('bits' if to_bits else 'nats')


def mi_report_units(base_params: Optional[Dict[str, Any]] = None,
                    output_units: Optional[str] = None) -> Tuple[float, str]:
    """Scale factor and label for reporting an internal MI value to the caller.

    Every MI in this library is computed in nats and converted to the caller's
    ``output_units`` at the boundary. Anything that prints a value before that
    boundary, a warning or a log line, has to apply the same conversion, or the
    number it shows will not match the number the caller reads back.

    Parameters
    ----------
    base_params : dict, optional
        The run's ``base_params``, which carries ``output_units``.
    output_units : str, optional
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
    return units_of((output_units or setting(base_params or {}, 'units')) == 'bits')
