# neural_mi/places.py
"""One rule for a name that a place of the library does not have.

A call writes the names of the library in five kinds of place: an argument of a function, a setting of a group or
of a step, a setting of a stream, an option of an estimator and a key of a sweep grid. When a place does not have
a name, the call stops with the ``TypeError`` of :func:`refuse`. Its message has one of three forms.

1. Another place of the library has the name. The message says which place, with the form to write.
2. No place has the name, and a name of the library is close to it. The message asks whether that name was meant.
3. Neither. The message says that no part of the library has the name and where the names of the place are listed.

Each place registers its names where it is defined: the named functions in :mod:`neural_mi.quantities`, the groups
and the steps in :mod:`neural_mi.config` and the estimators in :mod:`neural_mi.estimators`. The settings of a stream
and the keys of a grid come from the schemas of :mod:`neural_mi.defaults`. The rule reads the registers when it
writes a message, so a module of a lower layer can refuse a name that only a higher layer knows.
"""
import difflib
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from neural_mi.defaults import BASE_PARAMS_SCHEMA, PROCESSOR_PARAMS_SCHEMA

# The arguments of each named function, in the order of its signature, and the arguments of its quantity.
FUNCTIONS: Dict[str, Tuple[str, ...]] = {}
OWN: Dict[str, Tuple[str, ...]] = {}
# The settings of each group and step, and the argument of a call that takes an object of it.
CLASSES: Dict[str, Tuple[Tuple[str, ...], str]] = {}
# The options of each estimator.
ESTIMATORS: Dict[str, Tuple[str, ...]] = {}
# The key of a grid that adds repeats.
REPEATS_KEY = 'run_id'
# The settings of a group that a grid takes under another name, the name of the schema.
GRID_NAMES = {'mode': 'split_mode', 'gap_fraction': 'split_gap_fraction',
              'name': 'estimator_name', 'params': 'estimator_params'}


def register_function(name: str, parameters: Sequence[str], own: Sequence[str]) -> None:
    """Register the named function ``name`` with its arguments and with ``own``, the arguments of its quantity:
    its windows, its stride and its flags."""
    FUNCTIONS[name] = tuple(parameters)
    OWN[name] = tuple(own)


def register_class(name: str, settings: Sequence[str], keyword: str) -> None:
    """Register the group or the step ``name`` with its settings and the argument ``keyword`` that takes it."""
    CLASSES[name] = (tuple(settings), keyword)


def register_estimator(name: str, options: Sequence[str]) -> None:
    """Register the estimator ``name`` with its options."""
    ESTIMATORS[name] = tuple(options)


def stream_settings(kind: str) -> Tuple[str, ...]:
    """The settings of a stream of the kind ``kind`` (``'continuous'``, ``'spike'`` or ``'categorical'``)."""
    return tuple(PROCESSOR_PARAMS_SCHEMA[kind])


def grid_keys(function: str) -> Tuple[str, ...]:
    """The keys that a sweep grid of ``function`` takes: the repeats, a setting of the schema, a setting of a stream
    and an argument of the quantity of ``function``. ``function`` is ``'run'`` for a call of :func:`neural_mi.run`.
    A key that a call must write elsewhere is refused later, with a message of its own."""
    streams = tuple(name for kind in PROCESSOR_PARAMS_SCHEMA for name in PROCESSOR_PARAMS_SCHEMA[kind])
    return tuple(dict.fromkeys((REPEATS_KEY,) + tuple(BASE_PARAMS_SCHEMA) + streams + OWN.get(function, ())))


def _taken_elsewhere() -> set:
    """The names that a function, a group, a step, an estimator or a stream has."""
    return ({p for parameters in FUNCTIONS.values() for p in parameters}
            | {s for settings, _ in CLASSES.values() for s in settings}
            | {o for options in ESTIMATORS.values() for o in options}
            | {s for kind in PROCESSOR_PARAMS_SCHEMA for s in PROCESSOR_PARAMS_SCHEMA[kind]})


def grid_only() -> Tuple[str, ...]:
    """The keys of a grid that no other place has, such as ``run_id`` and ``split_mode``."""
    elsewhere = _taken_elsewhere()
    return tuple(key for key in grid_keys('run') if key not in elsewhere)


def all_names() -> Tuple[str, ...]:
    """Every name that a place of the library has."""
    return tuple(dict.fromkeys(
        [p for parameters in FUNCTIONS.values() for p in parameters]
        + [s for settings, _ in CLASSES.values() for s in settings]
        + [o for options in ESTIMATORS.values() for o in options]
        + [s for kind in PROCESSOR_PARAMS_SCHEMA for s in PROCESSOR_PARAMS_SCHEMA[kind]]
        + list(grid_only())))


def belongs(name: str) -> Dict[str, Tuple[str, ...]]:
    """Every place of the library that has ``name``: the functions that take it, the groups and the steps that
    have it as a setting, the estimators that have it as an option, the kinds of stream that have it as a setting
    and, for a name that no other place has, the grid."""
    return {'functions': tuple(f for f, parameters in FUNCTIONS.items() if name in parameters),
            'classes': tuple(c for c, (settings, _) in CLASSES.items() if name in settings),
            'estimators': tuple(e for e, options in ESTIMATORS.items() if name in options),
            'streams': tuple(k for k in PROCESSOR_PARAMS_SCHEMA if name in PROCESSOR_PARAMS_SCHEMA[k]),
            'grid': (name,) if name in grid_only() else ()}


def _listed_as(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def where(name: str, function: Optional[str] = None) -> str:
    """The sentences that say where ``name`` belongs, with the form to write. ``function`` is the function of the
    place that refused the name. The sentences leave it out of the functions that take the name."""
    found, parts = belongs(name), []
    takers = [f for f in found['functions'] if f != function]
    if function and f"conditional_{function}" in takers:
        parts.append(f"nmi.conditional_{function}() is the same quantity with `{name}`.")
    elif takers:
        others = [f for f in FUNCTIONS if f != function]
        without = [f"{f}()" for f in others if f not in takers]
        every = 'every other function' if function else 'every function'
        if not without:
            parts.append(f"It is an argument of {every}.")
        elif len(takers) > len(others) / 2:
            parts.append(f"It is an argument of {every} but {_listed_as(without)}.")
        else:
            parts.append(f"It is an argument of {_listed_as([f'{f}()' for f in takers])}.")
    if found['classes']:
        first = found['classes'][0]
        classes = ' and of '.join(f"nmi.{cls}()" for cls in found['classes'])
        keyword = CLASSES[first][1]
        # A class of a signal takes its data first, and no keyword of a call takes the record.
        form = f"nmi.{first}(data, {name}=...)" if keyword is None else f"{keyword}=nmi.{first}({name}=...)"
        parts.append(f"It is a setting of {classes}, as in {form}.")
    if found['estimators']:
        first = found['estimators'][0]
        estimators = _listed_as([repr(e) for e in found['estimators']])
        parts.append(f"It is an option of the estimator {estimators}, as in "
                     f"estimator=nmi.Estimator(name={first!r}, params={{{name!r}: ...}}).")
    if found['streams']:
        first = found['streams'][0]
        kinds = _listed_as([repr(k) for k in found['streams']])
        parts.append(f"It is a setting of a {kinds} stream, as in "
                     f"processing=nmi.Processing(x={first!r}, x_params={{{name!r}: ...}}).")
    if found['grid']:
        parts.append(f"It is a key of sweep_grid, as in sweep_grid={{{name!r}: [...]}}.")
    return ' '.join(parts)


@dataclass(frozen=True)
class Place:
    """A place where a call writes names. ``start`` is the first sentence of the message, with ``{name}`` for the
    name. ``has`` are the names of the place, and ``listed_by`` says where a user reads them. ``function`` is the
    function of a place that is a function."""
    start: str
    has: Tuple[str, ...]
    listed_by: str
    function: Optional[str] = None


def function_place(function: str) -> Place:
    """The arguments of the named function ``function``."""
    return Place(f"{function}() takes no `{{name}}`.", FUNCTIONS[function],
                 f"help(nmi.{function}) lists the arguments of {function}().", function)


def class_place(cls: str) -> Place:
    """The settings of the group or the step ``cls``."""
    return Place(f"nmi.{cls}() has no setting `{{name}}`.", CLASSES[cls][0],
                 f"help(nmi.{cls}) lists the settings of nmi.{cls}().")


def estimator_place(estimator: str) -> Place:
    """The options of the estimator ``estimator``."""
    return Place(f"The estimator {estimator!r} has no option `{{name}}`.", ESTIMATORS[estimator],
                 "reference/PARAMETERS.md lists the options of each estimator.")


def stream_place(kind: str, where: str) -> Place:
    """The settings of a stream of the kind ``kind``. ``where`` names the settings in the message, as in
    ``'Processing(x_params=...)'``."""
    return Place(f"A {kind!r} stream has no setting `{{name}}` in {where}.", stream_settings(kind),
                 "reference/PARAMETERS.md lists the settings of each kind of stream.")


def grid_place(function: str) -> Place:
    """The keys of a sweep grid of ``function``, or of :func:`neural_mi.run` for ``'run'``. An argument of the
    function itself is a key of its grid, so no function is left out of the functions that take a name."""
    return Place(f"sweep_grid of {function}() takes no key `{{name}}`.", grid_keys(function),
                 "reference/PARAMETERS.md lists the settings that a grid can vary.")


def refuse(place: Place, name: str) -> TypeError:
    """The error for ``name`` in a place that does not have it."""
    start = place.start.format(name=name)
    told = where(name, place.function)
    if place.start.startswith('sweep_grid') and name in GRID_NAMES:
        told += f" In a grid it is the key `{GRID_NAMES[name]}`."
    if told:
        return TypeError(f"{start} {told}")
    close = (difflib.get_close_matches(name, place.has, n=1, cutoff=0.75)
             or difflib.get_close_matches(name, all_names(), n=1, cutoff=0.75))
    if close:
        elsewhere = '' if close[0] in place.has else f" {where(close[0], place.function)}"
        return TypeError(f"{start} Did you mean `{close[0]}`?{elsewhere}")
    return TypeError(f"{start} No other part of the library has it. {place.listed_by}")
