"""The grid of a call: its configurations, its repeats, and the configuration that a task belongs to.

A ``sweep_grid`` maps each setting to the values to run. Every combination of the values of the settings other
than ``repeat_id`` is one configuration, and its position is its ``config_id``. ``repeat_id`` gives the repeats.
"""
import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple

from neural_mi.defaults import BASE_PARAMS_SCHEMA, PREPARATION_SETTINGS
from neural_mi.models.io import Numbered, label_text
from neural_mi.places import is_list


def product(grid: Dict[str, Sequence]) -> List[Dict[str, Any]]:
    """Every combination of the values of `grid`, as one dict each, in the order of :func:`itertools.product`
    over the keys of `grid` in their order. An empty grid gives one empty combination."""
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def hashable(value: Any) -> Any:
    """`value` as a key of a dict: a dict as its sorted items, a list, a tuple or an array as a tuple, each
    element in the same way."""
    if isinstance(value, dict):
        return tuple(sorted((k, hashable(v)) for k, v in value.items()))
    if is_list(value):
        return tuple(hashable(v) for v in value)
    return value


# The place of the configuration of a task among the configurations of its grid. Two written values that are equal
# are two configurations, so a task carries its place, and the lookup of a configuration reads the place before the
# values (config_lookup).
CONFIG_KEY = '_config_id'


def config_place(grid: Optional[Dict[str, Sequence]], places: Dict[str, int]) -> int:
    """The place of a configuration among the configurations of ``grid`` (:func:`split_grid`). ``places`` gives for
    each key other than ``repeat_id`` the place of its value among the written values of the key."""
    place = 0
    for key in [k for k in (grid or {}) if k != 'repeat_id']:
        place = place * len(grid[key]) + places[key]
    return place


def value_places(grid: Optional[Dict[str, Sequence]], place: int) -> Dict[str, int]:
    """For each key of ``grid`` other than ``repeat_id``, the place of its value in the configuration at ``place``:
    the inverse of :func:`config_place`."""
    places = {}
    for key in reversed([k for k in (grid or {}) if k != 'repeat_id']):
        place, places[key] = divmod(place, len(grid[key]))
    return places


def network_labels(grid: Optional[Dict[str, Sequence]], place: int) -> Dict[str, Any]:
    """The labels of every network of the configuration at ``place`` of ``grid`` (:func:`split_grid`), for
    :func:`neural_mi.models.io.with_model_labels`: its value of each key other than ``repeat_id``. A value whose text
    an earlier value of the key has is numbered (:class:`neural_mi.models.io.Numbered`), so that the networks of the
    two are saved to files of their own."""
    places, labels = value_places(grid, place), {}
    for key in [k for k in (grid or {}) if k in places]:
        *earlier, value = grid[key][:places[key] + 1]
        number = sum(label_text(other) == label_text(value) for other in earlier)
        labels[key] = Numbered(value, number) if number else value
    return labels


def placed_points(grid: Optional[Dict[str, Sequence]]) -> List[Tuple[int, Dict[str, Any]]]:
    """Every point of ``grid`` in the order of :func:`product`, with the place of its configuration among the
    configurations of :func:`split_grid`. Two equal values of a key are two configurations."""
    keys = list(grid or {})
    points = []
    for at in itertools.product(*(range(len(grid[k])) for k in keys)):
        places = dict(zip(keys, at))
        points.append((config_place(grid, places), {k: grid[k][places[k]] for k in keys}))
    return points


def written_twice(grid: Optional[Dict[str, Sequence]]) -> List[Tuple[str, Any, int]]:
    """Each value that a key of ``grid`` other than ``repeat_id`` holds more than once, as ``(key, value, count)``,
    in the order of the keys and of the values. A setting of several kinds reads True, the count 1 and the share 1.0
    as three requests, although Python takes them as equal."""
    found = []
    for key, values in (grid or {}).items():
        if key == 'repeat_id':
            continue
        counts, several = {}, 'kinds' in BASE_PARAMS_SCHEMA.get(key, {})
        for value in values:
            entry = counts.setdefault((type(value) if several else None, hashable(value)), [value, 0])
            entry[1] += 1
        found.extend((key, value, count) for value, count in counts.values() if count > 1)
    return found


def split_grid(sweep_grid: Optional[Dict[str, Sequence]]) -> Tuple[List[Dict[str, Any]], List[Any]]:
    """Split a ``sweep_grid`` into its configurations and its repeat indices.

    Configurations are every combination of the grid's keys other than
    ``repeat_id``, in the order :func:`itertools.product` produces them; their
    position is their ``config_id``. Repeats are the ``repeat_id`` values, or
    ``[0]`` when the grid has none.
    """
    grid = dict(sweep_grid or {})
    repeat_ids = list(grid.pop('repeat_id', [0]))
    configs = product(grid) if grid else [{}]
    return configs, repeat_ids


# The settings that a trained network reports under their own name with their resolved value: the rows that an
# evaluation scored. A task keeps its values of these settings under GRID_VALUES_KEY, so that its result still
# finds its configuration when a grid varies one of them.
RESOLVED_SETTINGS = ('test_eval_rows', 'train_eval_rows')
GRID_VALUES_KEY = '_grid_values'


def config_lookup(sweep_grid: Optional[Dict[str, Sequence]]):
    """Map a task's grid values back to its ``config_id``.

    Returns ``(config_keys, configs, find)``, where ``find(task_params)`` reads
    the ``config_id`` of a task: the place that the task carries (``CONFIG_KEY``), or else the configuration
    that the values of its keys belong to.
    """
    configs, _ = split_grid(sweep_grid)
    config_keys = [k for k in (sweep_grid or {}) if k != 'repeat_id']
    index = {tuple(hashable(c[k]) for k in config_keys): i for i, c in enumerate(configs)}

    def find(task_params: Dict[str, Any]) -> int:
        if task_params.get(CONFIG_KEY) is not None:
            return int(task_params[CONFIG_KEY])
        point = {**task_params, **(task_params.get(GRID_VALUES_KEY) or {})}
        return index[tuple(hashable(point.get(k)) for k in config_keys)]

    return config_keys, configs, find


def split_preparation(sweep_grid: Optional[Dict[str, Sequence]]
                      ) -> Tuple[Dict[str, Sequence], Dict[str, Sequence]]:
    """The keys of ``sweep_grid`` that a call reads while it prepares its data
    (:data:`neural_mi.defaults.PREPARATION_SETTINGS`), and the rest of the grid, each in the grid's order.
    Every value of the first needs a preparation of its own."""
    grid = dict(sweep_grid or {})
    prepared = {key: grid.pop(key) for key in list(grid) if key in PREPARATION_SETTINGS}
    return prepared, grid


def merge_grid_values(settings: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
    """One task's parameters: `settings` with one grid point applied. Every grid value lands at the top level.
    A value of a setting of a signal never reaches this point, because the preparation loop gives it to the
    records of each part (engine._run_preparation_grid)."""
    return {**settings, **values}


def grid_settings(settings: dict, sweep_grid: Optional[dict], names) -> List[dict]:
    """The params of every configuration of `sweep_grid` that differs in the settings ``names``:
    `settings` with the grid's values of those settings in place. A check or a message made once per
    call reads its settings through this, so that it judges every configuration of a grid rather than the
    base configuration alone."""
    varied = {k: v for k, v in (sweep_grid or {}).items() if k in names}
    return [{**settings, **combo} for combo in split_grid(varied)[0]]
