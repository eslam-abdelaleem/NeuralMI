# tests/plan_factory.py
"""Plans of rows (:class:`neural_mi.data.plan.RowPlan`) and windowed datasets for the tests that call a part of the
library below the public functions.

A call builds one plan of the records of its streams (:class:`neural_mi.data.plan.Stream`). Every part below the
call reads that plan. These helpers build the plan from arrays, so that a test can call such a part directly.
"""
from collections import OrderedDict

import numpy as np

from neural_mi.data.grid import WindowManager, resolve_step_size
from neural_mi.data.plan import PAIR, RowPlan, Stream, TermRows
from neural_mi.data.rows import PHASES_KEY, pack, row_geometry
from neural_mi.data.shifters import attach


def plan_of(x, y=None, params=None, *, w=None):
    """The plan of the rows ``x``, ``w`` and ``y``, built already, with the settings ``params``. A call builds the
    plan of rows that arrive built in the same way (engine._estimate)."""
    params = dict(params or {})
    streams = OrderedDict((name, Stream(data)) for name, data in (('x', x), ('w', w), ('y', y)) if data is not None)
    return RowPlan(streams, phases=int(params.get(PHASES_KEY) or 1), row_geometry=row_geometry(params))


def rows_of(x, y, params=None):
    """The rows of a task on ``x`` and ``y`` (:class:`neural_mi.data.plan.TermRows`)."""
    return TermRows(plan_of(x, y, params), PAIR)


def halves_of(x, params=None, channel_split_method='random', n_channel_splits=1, temporal_lag=1,
              first_side_channels=None, **chosen):
    """The two views of every split of ``dimensionality(x)`` as its fits read them from the rows of the call, and the
    parameters that fit them (analysis.dimensionality)."""
    from neural_mi.analysis.dimensionality import _views, lagged_streams
    own = dict(channel_split_method=channel_split_method, temporal_lag=temporal_lag,
               first_side_channels=first_side_channels)
    plan = RowPlan(lagged_streams(OrderedDict(x=Stream(x)), own))
    views = _views(plan, dict(params or {}), channel_split_method, n_channel_splits, first_side_channels, **chosen)
    return [(*pack(rows.plan.rows()['windows'], rows.roles), fitted) for rows, fitted in views]


def windowed(dataset, window_size, t_start, t_end, step_size=None):
    """``dataset`` cut into windows that start from ``t_start`` up to ``t_end``, one step apart. A plan attaches its
    grid of starts to its datasets in the same way (data.shifters.attach). The step is one window unless
    ``step_size`` is given."""
    manager = WindowManager(window_size)
    attach({'stream': dataset}, {'stream': manager},
           np.arange(t_start, t_end, resolve_step_size(window_size, step_size)))
    return dataset


def estimates_of(plan, quantity, params=None, grid=None, rigorous=None):
    """The estimates of ``quantity`` (a kind or its name) on ``plan``, as a call makes them
    (analysis.estimate.estimate_steps): plain, or the fits of the gamma ladders with the resolved settings ``rigorous``
    of the correction."""
    from neural_mi.analysis.estimate import Part, estimate_steps
    from neural_mi.analysis.quantity import QUANTITIES
    from neural_mi.analysis.runner import drive
    kind = QUANTITIES[quantity] if isinstance(quantity, str) else quantity
    return drive([estimate_steps([Part(plan, dict(params or {}))], kind, grid, {'rigorous': rigorous},
                                 to_bits=False)], n_workers=1)[0]
