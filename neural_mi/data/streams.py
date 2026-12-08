"""The streams of a call made ready for the rows: transformed, then checked."""
from collections import OrderedDict
from typing import Any, Dict, Optional

from neural_mi.data.check import check_streams
from neural_mi.preprocessing import apply_preprocessing


def prepare(streams: Dict[str, Any], processors: Dict[str, Optional[str]], preprocessing, *, quantity: str,
            rate: bool, check: bool = True, encoder_scales=False) -> 'OrderedDict[str, Any]':
    """The streams of a call transformed as ``preprocessing`` asks (:func:`apply_preprocessing`), and
    checked as the networks will receive them (:func:`check_streams`, which reads ``encoder_scales``): the
    one step every path of a call takes before rows are built. ``check=False`` leaves the check to a caller
    that ran it already."""
    out = apply_preprocessing(streams, processors, preprocessing, quantity=quantity, rate=rate)
    if check:
        check_streams(out, processors, quantity=quantity, rate=rate, preprocessing=preprocessing,
                      encoder_scales=encoder_scales)
    return out
