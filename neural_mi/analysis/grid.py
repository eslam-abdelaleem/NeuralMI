"""The grid of a call: its configurations, its repeats, and the configuration that a task belongs to.

A ``sweep_grid`` maps each setting to the values to run. Every combination of the values of the settings other
than ``run_id`` is one configuration, and its position is its ``config_id``. ``run_id`` gives the repeats.
"""
import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neural_mi.defaults import PREPARATION_SETTINGS, PROCESSOR_PARAMS_SCHEMA, stream_processing


def _product(grid: Dict[str, Sequence]) -> List[Dict[str, Any]]:
    """Every combination of the values of `grid`, as one dict each, in the order of :func:`itertools.product`
    over the keys of `grid` in their order. An empty grid gives one empty combination."""
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def _hashable(value: Any) -> Any:
    """`value` as a key of a dict: a dict as its sorted items, a list, a tuple or an array as a tuple, each
    element in the same way."""
    if isinstance(value, dict):
        return tuple(sorted((k, _hashable(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(_hashable(v) for v in value)
    return value


def split_grid(sweep_grid: Optional[Dict[str, Sequence]]) -> Tuple[List[Dict[str, Any]], List[Any]]:
    """Split a ``sweep_grid`` into its configurations and its repeat indices.

    Configurations are every combination of the grid's keys other than
    ``run_id``, in the order :func:`itertools.product` produces them; their
    position is their ``config_id``. Repeats are the ``run_id`` values, or
    ``[0]`` when the grid has none.
    """
    grid = dict(sweep_grid or {})
    run_ids = list(grid.pop('run_id', [0]))
    configs = _product(grid) if grid else [{}]
    return configs, run_ids


def config_lookup(sweep_grid: Optional[Dict[str, Sequence]]):
    """Map a task's grid values back to its ``config_id``.

    Returns ``(config_keys, configs, find)``, where ``find(task_params)`` reads
    the configuration keys out of a task's parameter dict and returns the
    ``config_id`` they belong to.
    """
    configs, _ = split_grid(sweep_grid)
    config_keys = [k for k in (sweep_grid or {}) if k != 'run_id']
    index = {tuple(_hashable(c[k]) for k in config_keys): i for i, c in enumerate(configs)}

    def find(task_params: Dict[str, Any]) -> int:
        return index[tuple(_hashable(task_params.get(k)) for k in config_keys)]

    return config_keys, configs, find


def split_preparation(sweep_grid: Optional[Dict[str, Sequence]]
                      ) -> Tuple[Dict[str, Sequence], Dict[str, Sequence]]:
    """The keys of ``sweep_grid`` that a call reads while it prepares its data
    (:data:`neural_mi.defaults.PREPARATION_SETTINGS`), and the rest of the grid, each in the grid's order.
    Every value of the first needs a preparation of its own."""
    grid = dict(sweep_grid or {})
    prepared = {key: grid.pop(key) for key in list(grid) if key in PREPARATION_SETTINGS}
    return prepared, grid


def merge_grid_values(base_params: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
    """One task's parameters: `base_params` with one grid point applied.

    Every grid value lands at the top level. A value whose key is a processor
    parameter (``window_size``, ``step_size``, ``bin_size``, ...) also lands in
    ``processor_params_x``/``processor_params_y``, since that is where the
    processors read it. Only keys the side's processor accepts are copied, so a
    model setting such as ``embedding_dim`` never reaches a processor. A side
    with no processor accepts any processor key.
    """
    params = {**base_params, **values}
    proc_type_x = base_params.get('processor_type_x', None)
    # Y reads with X's processor and settings when it has none of its own.
    proc_type_y, params_y = stream_processing(base_params.get('processor_type_y'),
                                              base_params.get('processor_params_y'),
                                              proc_type_x, base_params.get('processor_params_x'))
    own = {'x': base_params.get('processor_params_x'), 'y': params_y}
    all_keys = set().union(*PROCESSOR_PARAMS_SCHEMA.values())
    for side, proc_type in (('x', proc_type_x), ('y', proc_type_y)):
        accepted = set(PROCESSOR_PARAMS_SCHEMA.get(proc_type, all_keys if proc_type is None else []))
        merged = dict(own[side] or {})
        merged.update({k: v for k, v in values.items() if k in accepted})
        params[f'processor_params_{side}'] = merged
    return params


def grid_settings(base_params: dict, sweep_grid: Optional[dict], names) -> List[dict]:
    """The params of every configuration of `sweep_grid` that differs in the settings ``names``:
    `base_params` with the grid's values of those settings in place. A check or a message made once per
    call reads its settings through this, so that it judges every configuration of a grid rather than the
    base configuration alone."""
    varied = {k: v for k, v in (sweep_grid or {}).items() if k in names}
    return [{**base_params, **combo} for combo in split_grid(varied)[0]]
