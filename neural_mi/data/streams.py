"""The streams of a call made ready for the rows: transformed, then checked."""
from collections import OrderedDict
from typing import Any, Dict, Optional

import numpy as np
import torch

from neural_mi.data.check import DirectReading, check_streams
from neural_mi.transforms import apply_preprocessing


def prepare(streams: Dict[str, Any], processors: Dict[str, Optional[str]], preprocessing, *, quantity: str,
            rate: bool, encoder_scales: Dict[str, bool], direct: Optional[DirectReading],
            covariance_reader: Optional[str],
            missing: Optional[Dict[str, np.ndarray]] = None) -> 'OrderedDict[str, Any]':
    """The streams of a call transformed as ``preprocessing`` asks (:func:`apply_preprocessing`), and
    checked as the rows will read them (:func:`check_streams`, which reads ``encoder_scales``, ``direct`` and
    ``covariance_reader``): the one step every path of a call takes before rows are built. ``missing`` marks the
    rows of a series that have no sample of their own. The transforms fit on the other rows, and the check reads the
    other rows (:func:`missing_after`)."""
    out = apply_preprocessing(streams, processors, preprocessing, quantity=quantity, rate=rate,
                              trains=direct is None, missing=missing)
    check_streams(out, processors, quantity=quantity, rate=rate, preprocessing=preprocessing,
                  encoder_scales=encoder_scales, direct=direct, covariance_reader=covariance_reader,
                  missing=missing_after(streams, out, missing))
    return out


def _rows_of(data) -> np.ndarray:
    array = data.detach().cpu().numpy() if torch.is_tensor(data) else np.asarray(data, dtype=float)
    return array.reshape(len(array), -1)


def missing_after(before: Dict[str, Any], after: Dict[str, Any],
                  missing: Optional[Dict[str, np.ndarray]]) -> Optional[Dict[str, np.ndarray]]:
    """The rows of each stream of ``missing`` that have no sample of their own after the preprocessing: the
    rows of ``missing``, and each row with a value before the preprocessing that the preprocessing made NaN.
    A time transform does so with the rows that it computes from a missing row (:func:`apply_preprocessing`)."""
    if missing is None:
        return None
    out = OrderedDict()
    for name, marks in missing.items():
        recorded = np.isfinite(_rows_of(before[name])).all(axis=1)
        out[name] = np.asarray(marks, dtype=bool) | (recorded & np.isnan(_rows_of(after[name])).all(axis=1))
    return out
