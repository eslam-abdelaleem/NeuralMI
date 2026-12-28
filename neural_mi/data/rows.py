# neural_mi/data/rows.py
"""How the rows of a call lie in time.

Rows built from a time series follow each other in time, and neighbouring rows
can share samples. Whatever builds them records how, once: the distance between
the starts of consecutive rows (``row_step``) and the stretch one row covers,
from its first sample to its last (``row_span``), both in one unit. The
processors record their windows, the named quantities the offsets they slice
(through :func:`neural_mi.engine.run`), and transfer entropy its histories. Rows
without the record are not known to be in time order: arrays passed in already
built, or samples in no order.

What depends on the time order reads the record and nothing else: the leak
checks of the split (``Trainer``), the chunks of a rigorous ladder
(:mod:`neural_mi.analysis.ladder`) and the blocks of a block shuffle
(:mod:`neural_mi.analysis.permutation`).

Each training task also reports which rows it read
(:meth:`neural_mi.data.plan.RowPlan.identity`), so that the terms of a
difference, trained in separate tasks, can be checked to have read the same
rows (:func:`neural_mi.analysis.quantity.combine_terms`).

The module also says which streams of a plan a term reads as X and as Y (:class:`Roles` and :data:`PAIR`), and
:func:`pack` gives a term its rows from them.
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from neural_mi.data.grid import samples_in

STEP_KEY = 'row_step'
SPAN_KEY = 'row_span'
# Rows built by offset at every step of their series, of which each task keeps
# one in every _row_phases, at a phase drawn each epoch when windows shift.
PHASES_KEY = '_row_phases'
# The rows that every point of a grid, every pair of channels and each direction of a transfer entropy keep with
# equalize_rows=True: the first ones, as many as the one with the fewest has (engine._equalized).
ROWS_AT_MOST_KEY = '_rows_at_most'
# A task's result carries the identity of its rows under this key.
IDENTITY_KEY = '_row_identity'


@dataclass(frozen=True)
class RowGeometry:
    """Rows in time order: consecutive rows start ``step`` apart, and each covers ``span``, in one unit."""
    step: float
    span: float

    @property
    def rows_per_span(self) -> int:
        """The consecutive rows that one row's span takes in, itself included: the rows it can share
        samples with on one side, plus one."""
        return samples_in(self.span, self.step)

    @property
    def overlapping(self) -> bool:
        """Whether neighbouring rows share samples. The span of a row then takes in the row after it
        (:attr:`rows_per_span`)."""
        return self.rows_per_span > 1


def offset_rows(n_steps: int, stride: int = 1) -> RowGeometry:
    """The rows sliced by offset from a series: each covers ``n_steps`` consecutive samples of the series,
    and consecutive rows start ``stride`` samples apart. The geometry is counted in samples."""
    return RowGeometry(step=float(stride), span=float(n_steps))


def record_rows(params: Dict[str, Any], geometry: Optional[RowGeometry]) -> None:
    """Write ``geometry`` into ``params``, where every reader finds it. ``None`` writes nothing."""
    if geometry is not None:
        params[STEP_KEY] = geometry.step
        params[SPAN_KEY] = geometry.span


def row_geometry(params: Dict[str, Any]) -> Optional[RowGeometry]:
    """The geometry recorded in ``params``, or ``None`` when its rows are not known to be in time order."""
    step, span = params.get(STEP_KEY), params.get(SPAN_KEY)
    if step is None or span is None:
        return None
    return RowGeometry(float(step), float(span))


def rows_in_time(params: Dict[str, Any]) -> bool:
    """Whether the rows ``params`` describes are known to be in time order."""
    return row_geometry(params) is not None


def kept_rows(n_rows: int, params: Dict[str, Any]) -> int:
    """How many of ``n_rows`` passed rows a task keeps: all of them, or, for rows built at every step of
    their series so that they can shift (``_row_phases``), one in every ``_row_phases`` at any phase."""
    phases = int(params.get(PHASES_KEY) or 1)
    return n_rows if phases <= 1 else max(0, (n_rows - phases) // phases + 1)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def same_rows(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Whether the identities of two tasks (:meth:`neural_mi.data.plan.RowPlan.identity`) name the same rows: equal
    counts, and equal origins, steps, kept rows and windows of Y wherever both identities have them."""
    if a['count'] != b['count']:
        return False
    for key in ('origin', 'step'):
        if a.get(key) is not None and b.get(key) is not None and not _close(a[key], b[key]):
            return False
    if a.get('kept') and b.get('kept') and a['kept'] != b['kept']:
        return False
    span_a, span_b = (a.get('spans') or {}).get('y'), (b.get('spans') or {}).get('y')
    return span_a is None or span_b is None or _close(span_a, span_b)


def describe_rows(identity: Dict[str, Any]) -> str:
    """The identity of the rows of a task (:meth:`neural_mi.data.plan.RowPlan.identity`) in words, for a message."""
    text = f"{identity['count']} rows"
    if identity.get('origin') is not None:
        text += f" starting at {identity['origin']:.6g}"
    if identity.get('step') is not None:
        text += f", one every {identity['step']:.6g}"
    span = (identity.get('spans') or {}).get('y')
    if span is not None:
        text += f", Y over {span:.6g}"
    return text


@dataclass(frozen=True)
class Roles:
    """Which of a plan's streams a term reads as X and as Y. Two X streams travel as the pair
    ``(rest of X, conditioning set)``, the joint term's X of a difference. ``halves`` names the channels that X and Y
    read when both read one stream, as the two halves of X of ``dimensionality(x)`` do. The two halves then have the
    same rows."""
    x: Tuple[str, ...] = ('x',)
    y: str = 'y'
    halves: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None


PAIR = Roles()


def pack(windows, roles: Roles):
    """A term's ``(x, y)`` from the rows by stream name: one X stream as it is, two as a pair, and the channels of each
    half where the two sides divide one stream."""
    if roles.halves is not None:
        first, second = roles.halves
        return windows[roles.x[0]][:, list(first)], windows[roles.y][:, list(second)]
    parts = tuple(windows[name] for name in roles.x)
    return (parts[0] if len(parts) == 1 else parts), windows[roles.y]
