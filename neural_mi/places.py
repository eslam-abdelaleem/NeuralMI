# neural_mi/places.py
"""One rule for a name that a place of the library does not have.

A call writes the names of the library in four kinds of place: an argument of a function, a setting of a group,
of a step or of a record of a signal, an option of an estimator and a key of a sweep grid. When a place does not
have a name, the call stops with the ``TypeError`` of :func:`name_error`. Its message has one of three forms.

1. Another place of the library has the name. The message says which place, with the form to write.
2. No place has the name, and a name of the library is close to it. The message asks whether that name was meant.
3. Neither. The message says that no part of the library has the name and where the names of the place are listed.

Each place registers its names where it is defined: the named functions in :mod:`neural_mi.quantities`, the
groups, the steps and the records of a signal in :mod:`neural_mi.config` and the estimators in
:mod:`neural_mi.estimators`. The keys of a grid come from the schemas of :mod:`neural_mi.defaults`. The rule reads
the registers when it writes a message, so a module of a lower layer can refuse a name that only a higher layer
knows.
"""
import difflib
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

from neural_mi.defaults import BASE_PARAMS_SCHEMA, PROCESSOR_PARAMS_SCHEMA

# The arguments of each named function, in the order of its signature, and the arguments of its quantity.
FUNCTIONS: Dict[str, Tuple[str, ...]] = {}
OWN: Dict[str, Tuple[str, ...]] = {}
# The settings of each group, step and record of a signal, and the argument of a call that takes an object of it
# (None for a record, which a call takes as a signal).
CLASSES: Dict[str, Tuple[Tuple[str, ...], str]] = {}
# The options of each estimator.
ESTIMATOR_OPTIONS: Dict[str, Tuple[str, ...]] = {}
# The settings of a group that a grid takes under another name, the name of the schema.
GRID_NAMES = {'name': 'estimator'}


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
    ESTIMATOR_OPTIONS[name] = tuple(options)


# The arguments of a function that cuts windows: the window of the call.
WINDOW_KEYS = ('window_size', 'step_size', 'step_fraction')


# The settings of the schema that are arguments of every function of a call. A grid does not vary them, and the rule
# on names answers each as it answers n_workers. random_seed is the setting of the argument seed.
_ARGUMENTS_OF_THE_CALL = ('verbose', 'show_progress', 'device', 'warn_networks_above', 'random_seed')


def grid_keys(function: str) -> Tuple[str, ...]:
    """The keys that a sweep grid of ``function`` takes: a setting of the schema that is no argument of the call, a
    setting of a signal, the window of a function that cuts windows, an argument of the quantity of ``function`` and
    ``lag``. A key that a call must write elsewhere is refused later, with a message of its own."""
    cuts = 'window_size' in FUNCTIONS.get(function, ())
    signals = tuple(name for kind in PROCESSOR_PARAMS_SCHEMA for name in PROCESSOR_PARAMS_SCHEMA[kind]
                    if cuts or name not in WINDOW_KEYS)
    schema = tuple(key for key in BASE_PARAMS_SCHEMA if key not in _ARGUMENTS_OF_THE_CALL)
    return tuple(dict.fromkeys(schema + signals + OWN.get(function, ())))


def _taken_elsewhere() -> set:
    """The names that a function, a group, a step, a record of a signal or an estimator has."""
    return ({p for parameters in FUNCTIONS.values() for p in parameters}
            | {s for settings, _ in CLASSES.values() for s in settings}
            | {o for options in ESTIMATOR_OPTIONS.values() for o in options})


def grid_only() -> Tuple[str, ...]:
    """The keys of a grid that no other place has, such as ``split_method``."""
    elsewhere = _taken_elsewhere()
    every = dict.fromkeys(key for function in FUNCTIONS for key in grid_keys(function))
    return tuple(key for key in every if key not in elsewhere)


def all_names() -> Tuple[str, ...]:
    """Every name that a place of the library has."""
    return tuple(dict.fromkeys(
        [p for parameters in FUNCTIONS.values() for p in parameters]
        + [s for settings, _ in CLASSES.values() for s in settings]
        + [o for options in ESTIMATOR_OPTIONS.values() for o in options]
        + list(grid_only())))


def belongs(name: str) -> Dict[str, Tuple[str, ...]]:
    """Every place of the library that has ``name``: the functions that take it, the groups, the steps and the
    records of a signal that have it as a setting, the estimators that have it as an option and, for a name that no
    other place has, the grid."""
    return {'functions': tuple(f for f, parameters in FUNCTIONS.items() if name in parameters),
            'classes': tuple(c for c, (settings, _) in CLASSES.items() if name in settings),
            'estimators': tuple(e for e, options in ESTIMATOR_OPTIONS.items() if name in options),
            'grid': (name,) if name in grid_only() else ()}


def listed_as(items: Sequence[str], word: str = 'and') -> str:
    """``items`` as a sentence lists them: 'a, b and c', or 'a, b or c' with ``word='or'``."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {word} {items[-1]}"


def setting_place(name: str) -> str:
    """How a message writes the setting ``name``: in the call of its group or step, as
    ``nmi.Training(max_epochs=...)``, in the call of the record or of the estimator that has it, or as the argument
    of the function where none of them has it."""
    holders = [(cls, keyword) for cls, (settings, keyword) in CLASSES.items() if name in settings]
    for cls, keyword in holders:
        if keyword is not None:
            return f"nmi.{cls}({name}=...)"
    if holders:
        return f"nmi.{holders[0][0]}({name}=...)"
    for estimator, options in ESTIMATOR_OPTIONS.items():
        if name in options:
            return f"nmi.Estimator({estimator!r}, {name}=...)"
    return f"{name}=..."


def channel_names_key(axis_key: str) -> str:
    """The key of the details of a result of pairs that holds the names of the channels on the axis ``axis_key`` of
    its matrix: ``channel_names_x`` for the rows of ``channel_x``, ``channel_names_target`` for the columns of
    ``channel_target``."""
    return f"channel_names_{axis_key.split('_', 1)[1]}"


def setting_with(name: str, value: Any) -> str:
    """The setting ``name`` at ``value`` in a message, in the call of its group, as ``nmi.Model(use_decoder=True)``
    (:func:`setting_place`)."""
    place = setting_place(name)
    return place[:-len('...)')] + f"{value!r})" if place.endswith(')') else place[:-len('...')] + repr(value)


def wrong_value(place: str, value: Any, what: str) -> str:
    """The one form of a message for a value that a setting does not take: where the setting is written
    (:func:`setting_place`), what it must be and what it is."""
    return f"{place} must be {what}. It is {value!r}."


def where(name: str, function: Optional[str] = None) -> str:
    """The sentences that say where ``name`` belongs, with the form to write. ``function`` is the function of the
    place that refused the name. The sentences leave it out of the functions that take the name."""
    found, parts = belongs(name), []
    takers = [f for f in found['functions'] if f != function]
    if function and f"conditional_{function}" in takers:
        parts.append(f"nmi.conditional_{function}() is the same quantity with `{name}`.")
    elif takers:
        others = [f for f in FUNCTIONS if f != function]
        # The functions without the name, the function of the refusal among them, so the list is complete.
        without = [f"{f}()" for f in FUNCTIONS if f not in takers]
        if not [f for f in others if f not in takers]:
            parts.append(f"It is an argument of {'every other function' if function else 'every function'}.")
        elif len(takers) > len(others) / 2:
            parts.append(f"It is an argument of every function but {listed_as(without)}.")
        else:
            parts.append(f"It is an argument of {listed_as([f'{f}()' for f in takers])}.")
    if found['classes']:
        first = found['classes'][0]
        classes = ' and of '.join(f"nmi.{cls}()" for cls in found['classes'])
        keyword = CLASSES[first][1]
        # A class of a signal takes its data first, and no keyword of a call takes the record.
        form = f"nmi.{first}(data, {name}=...)" if keyword is None else f"{keyword}=nmi.{first}({name}=...)"
        parts.append(f"It is a setting of {classes}, as in {form}.")
    if found['estimators']:
        first = found['estimators'][0]
        estimators = listed_as([repr(e) for e in found['estimators']])
        parts.append(f"It is an option of the estimator {estimators}, as in "
                     f"estimator=nmi.Estimator({first!r}, {name}=...).")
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
    """The settings of the group, the step or the record of a signal ``cls``."""
    return Place(f"nmi.{cls}() has no setting `{{name}}`.", CLASSES[cls][0],
                 f"help(nmi.{cls}) lists the settings of nmi.{cls}().")


def estimator_place(estimator: str) -> Place:
    """The options of the estimator ``estimator``."""
    return Place(f"The estimator {estimator!r} has no option `{{name}}`.", ESTIMATOR_OPTIONS[estimator],
                 "help(nmi.Estimator) lists the options of each estimator.")


def grid_place(function: str) -> Place:
    """The keys of a sweep grid of ``function``. An argument of the function itself is a key of its grid, so no
    function is left out of the functions that take a name."""
    return Place(f"sweep_grid of {function}() takes no key `{{name}}`.", grid_keys(function),
                 "reference/PARAMETERS.md lists the settings that a grid can vary.")


def name_error(place: Place, name: str) -> TypeError:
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
