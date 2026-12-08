# neural_mi/data/handler.py
import warnings

import numpy as np
from typing import Optional

from .processors import PROCESSORS
from .shift_windowing import resolve_step_size
from neural_mi.messages import user_stacklevel


def report_retention(per_stream_valid, kept):
    """``(built, retained, retention)`` for windows kept where every stream is valid, and the streams that
    dropped windows, each with the number of windows it dropped.

    Retention is part of the result, not just an internal detail: it says what
    fraction of the recording the estimate covers, and so whether a per-window
    figure is per window or per kept window.
    """
    built, retained = int(kept.size), int(kept.sum())
    retention = retained / built if built else 0.0
    # Named per stream, so a bundle of three says which of the three did the dropping.
    dropped_by = [f"{name.upper()} ({int((~valid).sum())})"
                  for name, valid in per_stream_valid.items() if not valid.all()]
    return (built, retained, retention), dropped_by


def warn_low_retention(rows) -> None:
    """Warn when the windows that every stream is valid on are fewer than half of the windows of the grid.
    ``rows`` are the rows of a plan (``RowPlan.rows``). A call plans its rows once and warns there."""
    if rows.get('retention') is None:
        return
    built, retained, retention = rows['retention']
    dropped_by = rows.get('dropped') or []
    if retention < 0.5 and built:
        warnings.warn(
            f"Window coverage validation kept {retained} of "
            f"{built} windows ({retention:.1%}). "
            f"Dropped per stream: {' and '.join(dropped_by) or 'coverage rules'}. "
            f"The estimate describes the retained windows only. A per-window "
            f"figure is per retained window. For spike data, "
            f"{{'drop_empty_windows': False}} in the stream's processor "
            f"parameters keeps silent windows and estimates the unrestricted "
            f"quantity. Retention falls quickly as more variables are required "
            f"to be simultaneously valid. This is reported once per run. The "
            f"per-task values are in result.runs as 'window_retention'.",
            UserWarning, stacklevel=user_stacklevel()
        )


class WindowManager:
    """Centralized manager for creating and aligning temporal windows."""

    def __init__(self, window_size, t_start=None, t_end=None, step_size=None):
        self.window_size = window_size
        self.step_size = step_size  # None = step of one whole window, so windows tile
        self.t_start = t_start
        self.t_end = t_end
        self.window_times = None
        self.valid_windows = None
        self.n_windows = 0
        if t_start is not None and t_end is not None:
            self.create_windows()
        
    def resolve_step(self):
        """The step between two window starts in time units: ``step_size`` as given, or one window when it
        is ``None`` (:func:`neural_mi.data.shift_windowing.resolve_step_size`)."""
        return resolve_step_size(self.window_size, self.step_size)

    def create_windows(self):
        """Create window times for a given temporal range."""
        if self.t_start is None or self.t_end is None:
            raise RuntimeError("t_start and t_end parameters need to be set to create windows")
        step = self.resolve_step()
        self.window_times = np.arange(self.t_start, self.t_end, step)
        self.n_windows = len(self.window_times)
        # Initialize all windows as valid - will be updated by datasets
        self.valid_windows = np.full(self.window_times.size, True, dtype=bool)

    def __len__(self):
        """len() will return however many valid windows there are"""
        return self.n_windows


def create_single_dataset(stream, device=None, data_device='cpu'):
    """The windower of one stream with every setting of its processor (:func:`neural_mi.data.plan.resolve_stream`),
    from the form of its processor that its settings choose. ``data_device='auto'`` stores the windows on the
    compute device ``device``."""
    return PROCESSORS[stream.processor].form(stream.params).build(stream, device=device, data_device=data_device)


def _written_step(prm) -> Optional[str]:
    """The step that the settings ``prm`` of one stream write, as they write it, or ``None``."""
    for key in ('step_size', 'step_fraction'):
        if prm.get(key) is not None:
            return f"{key}={prm[key]}"
    return None


def one_grid(params):
    """``(window_size, step)`` of the one grid the streams with ``params`` share, the step as a distance in
    the unit of the window.

    The grid's window and step are those of the first stream that names a
    ``window_size``. Its step is its ``step_size``, its ``step_fraction`` of the
    window, or one window when it names neither
    (:func:`~neural_mi.data.shift_windowing.resolve_step_size`). A stream asking
    for another window, or for a step that comes to another distance on that
    window, is refused, because one grid has one window and one step. A stream
    cut otherwise would sit on rows of its own. A step written as a distance and
    a step written as a fraction that come to one distance share the grid.
    """
    named = [(name, prm or {}) for name, prm in params.items()]
    owner = next((name for name, prm in named if prm.get('window_size') is not None), None)
    if owner is None:
        return None, None
    window_size = params[owner]['window_size']
    step = resolve_step_size(window_size, params[owner].get('step_size'), params[owner].get('step_fraction'))
    for name, prm in named:
        if name == owner:
            continue
        clash = None
        if prm.get('window_size') is not None and prm['window_size'] != window_size:
            clash = (f"window_size={prm['window_size']}", f"window_size={window_size}")
        elif _written_step(prm) is not None and abs(
                resolve_step_size(window_size, prm.get('step_size'), prm.get('step_fraction')) - step
        ) > 1e-12 * max(1.0, step):
            clash = (_written_step(prm), _written_step(params[owner]) or f"a step of one window ({step:g})")
        if clash is not None:
            asked, current = clash
            raise ValueError(
                f"Stream {name!r} asks for {asked} and stream {owner!r} for "
                f"{current}. The streams of one quantity share one grid, with one "
                f"window and one step. Set them equal, or place the stream yourself with "
                f"nmi.offset_quantity, whose spec says where each group of rows sits."
            )
    return window_size, step
