# neural_mi/places.py
"""One rule for a name that a place of the library does not have.

A call writes the names of the library in six kinds of place: an argument of a function, a setting of a group,
of a step or of a record of a signal, an argument of a transform, an option of an estimator, an augmentation with
its settings and a key of a sweep grid. When a place does not have a name, the call stops with the ``TypeError`` of
:func:`name_error`. Only a transform leaves this refusal to Python. The message has one of three forms.

1. Another place of the library has the name. The message says which place, with the form to write.
2. No place has the name, and a name of the library is close to it. The message asks whether that name was meant.
3. Neither. The message says that no part of the library has the name and where the names of the place are listed.

Each place registers its names where it is defined: the named functions in :mod:`neural_mi.quantities`, the
groups, the steps and the records of a signal in :mod:`neural_mi.config`, the transforms in
:mod:`neural_mi.transforms`, the estimators in :mod:`neural_mi.estimators` and the augmentations in
:mod:`neural_mi.training.augmentations`. The keys of a grid come from the schemas of :mod:`neural_mi.defaults`. The
rule reads the registers when it writes a message, so a module of a lower layer can refuse a name that only a higher
layer knows.

The module also holds the one check of a value (:func:`check_value`). It reads the entry of the setting in
:mod:`neural_mi.defaults`: the type, the bounds, the words, the choices and the items of a list. A refusal names the
setting at its place with the one form of :func:`wrong_value`.
"""
import datetime
import difflib
import math
import os
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from neural_mi.defaults import BASE_PARAMS_SCHEMA, PROCESSOR_PARAMS_SCHEMA

# The arguments of each named function, in the order of its signature, and the arguments of its quantity.
FUNCTIONS: Dict[str, Tuple[str, ...]] = {}
OWN: Dict[str, Tuple[str, ...]] = {}
# The reason of each argument of every other function that a function does not take (register_function).
REFUSED: Dict[str, Dict[str, str]] = {}
# The settings that a function sets itself, so that its grid cannot vary them.
SETS_ITSELF: Dict[str, Tuple[str, ...]] = {}
# The settings of each group, step and record of a signal, and the argument of a call that takes an object of it
# (None for a record, which a call takes as a signal).
CLASSES: Dict[str, Tuple[Tuple[str, ...], str]] = {}
# The arguments of each transform of the data, and the setting of nmi.Preprocessing that takes the transform.
TRANSFORMS: Dict[str, Tuple[Tuple[str, ...], str]] = {}
# The options of each estimator.
ESTIMATOR_OPTIONS: Dict[str, Tuple[str, ...]] = {}
# The settings of each augmentation of a training.
AUGMENTATIONS: Dict[str, Tuple[str, ...]] = {}
# The settings of a group that a grid takes under another name, the name of the schema.
GRID_NAMES = {'name': 'estimator'}


def register_function(name: str, parameters: Sequence[str], own: Sequence[str],
                      refused: Optional[Mapping[str, str]] = None, sets_itself: Sequence[str] = ()) -> None:
    """Register the named function ``name`` with its arguments and with ``own``, the arguments of its quantity:
    its windows, its stride and its flags. ``refused`` gives the reason for each argument of every other function
    that ``name`` does not take, as the table of the analyses gives it. ``sets_itself`` names the settings that the
    function sets itself."""
    FUNCTIONS[name] = tuple(parameters)
    OWN[name] = tuple(own)
    REFUSED[name] = dict(refused or {})
    SETS_ITSELF[name] = tuple(sets_itself)


def register_class(name: str, settings: Sequence[str], keyword: str) -> None:
    """Register the group or the step ``name`` with its settings and the argument ``keyword`` that takes it."""
    CLASSES[name] = (tuple(settings), keyword)


def register_transform(name: str, parameters: Sequence[str], setting: str) -> None:
    """Register the transform ``name`` with its arguments and ``setting``, the setting of ``nmi.Preprocessing`` that
    takes it."""
    TRANSFORMS[name] = (tuple(parameters), setting)


def register_estimator(name: str, options: Sequence[str]) -> None:
    """Register the estimator ``name`` with its options."""
    ESTIMATOR_OPTIONS[name] = tuple(options)


def register_augmentation(name: str, settings: Sequence[str]) -> None:
    """Register the augmentation ``name`` with its settings."""
    AUGMENTATIONS[name] = tuple(settings)


# The arguments of a function that cuts windows: the window of the call.
WINDOW_KEYS = ('window_size', 'step_size', 'step_fraction')


# The settings of the schema that are arguments of every function of a call. A grid does not vary them, and the rule
# on names answers each as it answers n_workers.
# Each has the type that the signature of a function gives it, and the signatures list them in this order
# (quantities.SHARED).
ARGUMENTS_OF_THE_CALL = {'warn_networks_above': int, 'seed': Optional[int], 'device': Optional[str],
                         'verbose': Optional[bool], 'show_progress': bool}


def grid_keys(function: str) -> Tuple[str, ...]:
    """The keys that a sweep grid of ``function`` takes: a setting of the schema that is no argument of the call, a
    setting of a signal, the window of a function that cuts windows, an argument of the quantity of ``function`` and
    ``lag`` for a function that takes a lag. A key that a call must write elsewhere is refused later, with a message
    of its own."""
    cuts = 'window_size' in FUNCTIONS.get(function, ())
    signals = tuple(name for kind in PROCESSOR_PARAMS_SCHEMA for name in PROCESSOR_PARAMS_SCHEMA[kind]
                    if cuts or name not in WINDOW_KEYS)
    lags = 'lag' in FUNCTIONS.get(function, ())
    schema = tuple(key for key in BASE_PARAMS_SCHEMA if key not in ARGUMENTS_OF_THE_CALL and (lags or key != 'lag'))
    return tuple(dict.fromkeys(schema + signals + OWN.get(function, ())))


def all_names() -> Tuple[str, ...]:
    """Every name that a place of the library has. A key of a grid is a name of one of these places."""
    return tuple(dict.fromkeys(
        [p for parameters in FUNCTIONS.values() for p in parameters]
        + [s for settings, _ in CLASSES.values() for s in settings]
        + [p for parameters, _ in TRANSFORMS.values() for p in parameters]
        + [o for options in ESTIMATOR_OPTIONS.values() for o in options]
        + [name for augmentation, settings in AUGMENTATIONS.items() for name in (augmentation, *settings)]))


def belongs(name: str) -> Dict[str, Tuple[str, ...]]:
    """Every place of the library that has ``name``: the functions that take it, the groups, the steps and the
    records of a signal that have it as a setting, the transforms that take it, the estimators that have it as an
    option, the augmentations that have it as a setting and the augmentation of this name."""
    return {'functions': tuple(f for f, parameters in FUNCTIONS.items() if name in parameters),
            'classes': tuple(c for c, (settings, _) in CLASSES.items() if name in settings),
            'transforms': tuple(t for t, (parameters, _) in TRANSFORMS.items() if name in parameters),
            'estimators': tuple(e for e, options in ESTIMATOR_OPTIONS.items() if name in options),
            'augmentations': tuple(a for a, settings in AUGMENTATIONS.items() if name in settings),
            'augmentation': (name,) if name in AUGMENTATIONS else ()}


def listed_as(items: Sequence[str], word: str = 'and') -> str:
    """``items`` as a sentence lists them: 'a, b and c', or 'a, b or c' with ``word='or'``."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {word} {items[-1]}"


def setting_place(name: str) -> str:
    """How a message writes the setting ``name``: in the call of its group or step, as
    ``nmi.Training(max_epochs=...)``, in the call of the record or of the estimator that has it, or as the argument
    of the function where none of them has it. A name of the schema that a group writes under another name, such as
    ``estimator``, is written with the name of the group (:data:`GRID_NAMES`)."""
    name = next((own for own, key in GRID_NAMES.items() if key == name), name)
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


def empty_list(name: str) -> str:
    """The refusal of the list of values ``name`` that holds no value."""
    return f"{name} is an empty list. It needs one value at least."


def wrong_value(place: str, value: Any, what: str) -> str:
    """The one form of a message for a value that a setting does not take: where the setting is written
    (:func:`setting_place`), what it must be and what it is."""
    return f"{place} must be {what}. It is {value!r}."


# How a message names each type that a setting takes, in the singular and in the plural.
_KINDS = {int: ('a whole number', 'whole numbers'), float: ('a number', 'numbers'), str: ('a string', 'strings'),
          bool: ('True or False', 'True or False'), list: ('a list', 'lists'),
          dict: ('a dictionary', 'dictionaries'), type: ('a class', 'classes'), type(None): ('None', 'None'),
          os.PathLike: ('a path', 'paths'), Callable: ('a function', 'functions')}


def is_list(value: Any) -> bool:
    """Whether ``value`` is a list of values: a list, a tuple, a range or an array with at least one axis. An array
    without an axis, as ``np.load`` returns for a saved number, is one value, and the check of the value reads it."""
    return isinstance(value, (list, tuple, range)) or (isinstance(value, np.ndarray) and value.ndim > 0)


# The errors of torch.load and pickle.load for a file that they cannot read, such as a text file, an empty file or a
# file that is cut in half. A class of the file that cannot be imported raises another error. That error stays as it
# is.
UNREADABLE = (pickle.UnpicklingError, EOFError, RuntimeError, ValueError, OverflowError)


# What a call writes to, as a message says it.
WRITABLE = "a path that this process can write to"


def names_a_folder(path: str) -> bool:
    """Whether ``path`` is a folder for a call that writes a file: an existing folder, or a path that ends in a
    separator."""
    return path.endswith(('/', os.sep)) or os.path.isdir(path)


def file_to_write(place: str, value: Any, name: str, extension: str) -> str:
    """The path of the file that a call writes for the path ``value`` at ``place``. A file name gets ``extension`` when
    it has none. In a folder (:func:`names_a_folder`) the file is named ``neuralmi_<name>_<timestamp>``, where ``name``
    is the name of the function of the call. An empty text names no file and is refused, and so is anything that is no
    path."""
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(wrong_value(place, value, f"{WRITABLE}, as a string or an os.PathLike"))
    path = os.fspath(value)
    if not path:
        raise ValueError(f"{wrong_value(place, path, WRITABLE)} An empty text names no file.")
    if names_a_folder(path):
        return os.path.join(path, f"neuralmi_{name}_{datetime.datetime.now():%Y%m%d_%H%M%S}{extension}")
    root, given = os.path.splitext(path)
    return path if given else root + extension


def refuse_unwritable(place: str, given: Any, folder: str, file: Optional[str] = None) -> None:
    """Refuse a path ``given`` at ``place`` that a call could not write to: an existing ``file`` that this process may
    not write, or a ``folder`` whose nearest existing part is no folder or one that this process may not write to. The
    call creates the parts of the folder that do not exist."""
    refused = wrong_value(place, given, WRITABLE)
    if file is not None and os.path.exists(file) and not (os.path.isfile(file) and os.access(file, os.W_OK)):
        raise ValueError(f"{refused} The file exists and this process may not write to it.")
    existing = os.path.abspath(folder)
    while not os.path.exists(existing):
        existing = os.path.dirname(existing)
    if not os.path.isdir(existing):
        raise ValueError(f"{refused} The part {existing} of the path is a file and not a folder.")
    if not os.access(existing, os.W_OK):
        raise ValueError(f"{refused} The nearest folder of the path that exists, {existing}, does not let this process "
                         f"write to it.")


def saved_file(place: str, value: Any, writer: str) -> str:
    """The path ``value`` of a file that ``writer`` writes and that the call reads at ``place``. Anything that is no
    path is refused, and so is a folder. A path without a file is left to ``open``. The error of ``open`` names it."""
    what = f"the path of a file that {writer} writes, as a string or an os.PathLike"
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(wrong_value(place, value, what))
    path = os.fspath(value)
    if os.path.isdir(path):
        raise IsADirectoryError(f"'{path}' is a folder. {place} must be {what}.")
    return path


def _types(entry: Mapping[str, Any]) -> Tuple[type, ...]:
    """The types of a value that ``entry`` takes. An entry of words alone takes strings."""
    allowed = entry.get('type', str)
    return allowed if isinstance(allowed, tuple) else (allowed,)


def _bounds(entry: Mapping[str, Any]) -> str:
    """The bounds of a number of ``entry`` as a message says them, as 'of at least 0 and at most 1'."""
    parts = [text.format(entry[key]) for key, text in (('min', 'at least {}'), ('above', 'above {}'),
                                                        ('max', 'at most {}'), ('below', 'below {}')) if key in entry]
    if not parts:
        return ''
    joined = ' and '.join(parts)
    return f" of {joined}" if joined.startswith('at') else f" {joined}"


def describe(entry: Mapping[str, Any], choices: Optional[Sequence[Any]] = None, plural: bool = False,
             finite: bool = False) -> str:
    """What a value of ``entry`` must be, as a message says it: the types that the entry takes, the bounds of a
    number, the words that a number setting also takes, the items of a list and the ``choices``. A whole number
    is a number, so an entry that takes both names only the number. ``finite`` names a number a finite number."""
    if 'kinds' in entry:
        return listed_as([describe(kind, plural=plural, finite=finite) for kind in entry['kinds']], 'or')
    choices = entry.get('choices') if choices is None else choices
    allowed = _types(entry)
    parts = []
    if choices is not None:
        # None is listed where the entry takes it.
        taken = [c for c in choices if c is not None or _takes(entry, None, choices) is None]
        parts.append(f"one of {listed_as([repr(c) for c in taken], 'or')}")
        allowed = tuple(t for t in allowed if t in (type, Callable))
    for t in allowed:
        if t is int and float in allowed:
            continue
        if t in (int, float):
            name = _KINDS[t][1 if plural else 0]
            if finite and t is float:
                name = 'finite numbers' if plural else 'a finite number'
            parts.append(f"{name}{_bounds(entry)}")
        elif t is str and 'words' in entry:
            parts += [repr(word) for word in entry['words']]
        elif t is list and 'items' in entry:
            least, different = entry.get('min_items'), entry.get('min_different')
            many = 'one or more ' if least == 1 else f"at least {least} " if least else ''
            holds = f" that holds at least {different} different values" if different else ''
            parts.append(f"a list of {many}{describe(entry['items'], plural=True)}{holds}")
        else:
            parts.append(_KINDS.get(t, (f"a {t.__name__}", f"{t.__name__}s"))[1 if plural else 0])
    return listed_as(parts, 'or')


def _is_number(value: Any) -> bool:
    """Whether ``value`` is a number of Python. A bool is no number."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def values_text(values: Mapping[str, Any]) -> str:
    """How a message names one configuration, one pair or one network: its values, as in ``embedding_dim=8, lag=2``."""
    return ', '.join(f"{name}={value!r}" for name, value in values.items())


def plain(value: Any) -> Any:
    """``value`` with each NumPy number, bool or string as the one of Python, also inside a list or a tuple. A call
    checks and reads its values in this form, whichever kind the caller gave."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list):
        return [plain(item) for item in value]
    if isinstance(value, tuple):
        return tuple(plain(item) for item in value)
    return value


def _counts(entry: Optional[Mapping[str, Any]]) -> bool:
    """Whether ``entry`` takes whole numbers and no other numbers: an entry of a count."""
    allowed = _types(entry) if entry else ()
    return int in allowed and float not in allowed


def _whole(value: Any) -> bool:
    """Whether ``value`` is a float with a whole value, such as 2.0."""
    return isinstance(value, float) and math.isfinite(value) and value.is_integer()


def _items(value: Any) -> list:
    """The values of a list of values (:func:`is_list`), each as a value of Python."""
    return value.tolist() if isinstance(value, np.ndarray) else plain(list(value))


def read_as(entry: Optional[Mapping[str, Any]], value: Any) -> Any:
    """``value`` as a call reads it after the one check (:func:`check_value`): a value of Python (:func:`plain`),
    every kind of list of values (:func:`is_list`) as a list where ``entry`` takes one, and a float with a whole value
    as the whole number where ``entry`` counts, also inside a list. Of an entry with kinds, the kind that takes the
    value decides. A share comes before a count, so 1.0 stays the share of every row and 100.0 is the count 100."""
    value = plain(value)
    if entry and 'kinds' in entry:
        taken = [kind for kind in entry['kinds'] if _takes(kind, value, None) is None]
        entry = next((kind for kind in taken if not _counts(kind)), taken[0] if taken else None)
    if _counts(entry) and _whole(value):
        return int(value)
    if entry and list in _types(entry) and is_list(value):
        return [read_as(entry.get('items'), item) for item in _items(value)]
    return value


def _in(value: Any, choices: Sequence[Any]) -> bool:
    """Whether ``value`` is one of ``choices``, as a value of the same type: True is no choice 1."""
    return any(value is choice or (type(value) is type(choice) and value == choice) for choice in choices)


def _takes(entry: Mapping[str, Any], value: Any, choices: Optional[Sequence[Any]]) -> Optional[type]:
    """None when ``entry`` takes ``value``, or else the class of the error that refuses it: TypeError for a value
    of a type that the entry does not take, ValueError for a value of the right type outside the entry."""
    value = plain(value)
    if _counts(entry) and _whole(value):
        # A count takes a float with a whole value, such as 2.0.
        value = int(value)
    if 'kinds' in entry:
        errors = [_takes(kind, value, None) for kind in entry['kinds']]
        return None if None in errors else (TypeError if all(e is TypeError for e in errors) else ValueError)
    allowed = _types(entry)
    choices = entry.get('choices') if choices is None else choices
    if value is None:
        # None means unset where the setting takes None or has no default of its own.
        return None if type(None) in allowed or ('default' in entry and entry['default'] is None) else TypeError
    if isinstance(value, bool) and bool not in allowed and not (choices is not None and _in(value, choices)):
        return TypeError
    if not (isinstance(value, allowed) or (float in allowed and _is_number(value))
            or (list in allowed and is_list(value))):
        return TypeError
    if choices is not None and not callable(value) and not _in(value, choices):
        return ValueError
    if isinstance(value, str) and 'words' in entry and value not in entry['words']:
        return ValueError
    if _is_number(value):
        if not math.isfinite(value) and not (value == math.inf and entry.get('infinite')):
            return ValueError
        for key, inside in (('min', lambda v, b: v >= b), ('above', lambda v, b: v > b),
                            ('max', lambda v, b: v <= b), ('below', lambda v, b: v < b)):
            if key in entry and not inside(value, entry[key]):
                return ValueError
    if 'items' in entry and is_list(value):
        items = _items(value)
        if len(items) < entry.get('min_items', 0):
            return ValueError
        if any(_takes(entry['items'], item, None) is not None for item in items):
            return ValueError
        if len({read_as(entry['items'], item) for item in items}) < entry.get('min_different', 0):
            return ValueError
    return None


def check_value(place: str, entry: Mapping[str, Any], value: Any, choices: Optional[Sequence[Any]] = None) -> None:
    """The one check of a value against its entry, before any work reads the value.

    An entry of :mod:`neural_mi.defaults` gives the types of a setting (``'type'``) and the bounds of a number.
    ``'min'`` and ``'max'`` take their bound, and ``'above'`` and ``'below'`` do not. An entry of whole numbers, a count,
    also takes a float with a whole value, such as 2.0 (:func:`read_as`). An entry of a list takes every kind of list
    of values (:func:`is_list`). ``'words'`` lists the words that a
    setting of numbers also takes, and ``'choices'`` the values that a setting of choices takes. ``'items'`` is the
    entry of each item of a list, ``'min_items'`` the fewest items and ``'min_different'`` the fewest different items.
    An entry with ``'kinds'`` takes a value that one of its kinds takes. ``'reason'`` says why a bound is where it is,
    after the refusal. ``choices`` gives the choices that a registry of a higher layer holds. A bool is no number. An
    int is a number. Every number must be finite, but an entry with ``'infinite'`` also takes infinity, as a limit that
    the code only compares with a measured value does. NaN is no value of any entry. A NumPy number counts as the
    number of Python (:func:`plain`). A
    class passes a setting of choices that takes a class, such as a custom optimiser. The refusal names the setting
    at ``place`` (:func:`setting_place`), with the form of :func:`wrong_value`. It is a TypeError for a value of a
    type that the setting does not take and a ValueError for any other value that the setting does not take."""
    error = _takes(entry, value, choices)
    if error is not None:
        value = plain(value)
        finite = _is_number(value) and not math.isfinite(value) and not entry.get('infinite')
        reason = f" {entry['reason']}" if 'reason' in entry else ''
        raise error(wrong_value(place, value, describe(entry, choices, finite=finite)) + _near_word(entry, value, choices)
                    + reason)


def check_options(function: str, **options: Any) -> None:
    """Refuse a value of an option of an estimator that its entry does not take (:func:`check_value`), as a call
    through ``nmi.Estimator`` does before any work. ``function`` names the function in the message."""
    for name, value in options.items():
        check_value(f"{function}({name}=...)", BASE_PARAMS_SCHEMA[name], value)


def _near_word(entry: Mapping[str, Any], value: Any, choices: Optional[Sequence[Any]] = None) -> str:
    """The sentence that names the word of a setting of choices that ``value`` comes near: the same word in other
    capitals, or a word that differs in a few letters. Empty when no word comes near."""
    words = [c for c in (choices if choices is not None else entry.get('choices') or ()) if isinstance(c, str)]
    if not isinstance(value, str) or not words:
        return ''
    same = [word for word in words if word.lower() == value.lower()]
    close = same[0] if same else near_name(value, words)
    return f" Did you mean {close!r}?" if close else ''


def near_name(name: Any, names: Sequence[str], cutoff: float = 0.75) -> Optional[str]:
    """The one of ``names`` that a message names as "Did you mean", or None: the name most like ``name``, when the share
    of the letters that they have in common (``difflib``) is at least ``cutoff``. A value that is no word has none."""
    close = difflib.get_close_matches(name, names, n=1, cutoff=cutoff) if isinstance(name, str) else []
    return close[0] if close else None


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
        form = f"as in {takers[0]}(..., {name}=...)"
        if not [f for f in others if f not in takers]:
            parts.append(f"It is an argument of {'every other function' if function else 'every function'}, {form}.")
        elif len(takers) > len(others) / 2:
            parts.append(f"It is an argument of every function but {listed_as(without)}, {form}.")
        else:
            parts.append(f"It is an argument of {listed_as([f'{f}()' for f in takers])}, {form}.")
    if found['classes']:
        first = found['classes'][0]
        classes = ' and of '.join(f"nmi.{cls}()" for cls in found['classes'])
        keyword = CLASSES[first][1]
        # A class of a signal takes its data first, and no keyword of a call takes the record.
        form = f"nmi.{first}(data, {name}=...)" if keyword is None else f"{keyword}=nmi.{first}({name}=...)"
        parts.append(f"It is a setting of {classes}, as in {form}.")
    if found['transforms']:
        first = found['transforms'][0]
        transforms = listed_as([f"nmi.transforms.{t}()" for t in found['transforms']])
        parts.append(f"It is an argument of {transforms}, as in preprocessing=nmi.Preprocessing("
                     f"{TRANSFORMS[first][1]}=nmi.transforms.{first}({name}=...)).")
    if found['estimators']:
        first = found['estimators'][0]
        estimators = listed_as([repr(e) for e in found['estimators']])
        parts.append(f"It is an option of the estimator {estimators}, as in "
                     f"estimator=nmi.Estimator({first!r}, {name}=...).")
    if found['augmentations']:
        those = found['augmentations']
        parts.append(f"It is a setting of the augmentation{'' if len(those) == 1 else 's'} "
                     f"{listed_as([repr(a) for a in those])}, as in training=nmi.Training(augmentation_params="
                     f"{{{those[0]!r}: {{{name!r}: ...}}}}).")
    if found['augmentation']:
        parts.append(f"It is an augmentation, as in training=nmi.Training(augmentation_params={{{name!r}: ...}}).")
    return ' '.join(parts)


@dataclass(frozen=True)
class Place:
    """A place where a call writes names. ``start`` is the first sentence of the message, with ``{name}`` for the
    name. ``has`` are the names of the place, and ``listed_by`` says where a user reads them. ``function`` is the
    function of a place that is a function. ``sets_itself`` are the keys of a grid that its function sets itself.
    ``shares_names`` says that other places outside the names of the library have a name that this one lacks, as the
    figures do, so a message does not say that no other part has it."""
    start: str
    has: Tuple[str, ...]
    listed_by: str
    function: Optional[str] = None
    sets_itself: Tuple[str, ...] = ()
    shares_names: bool = False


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
                 "reference/PARAMETERS.md lists the settings that a grid can vary.",
                 sets_itself=SETS_ITSELF.get(function, ()))


def name_error(place: Place, name: str) -> TypeError:
    """The error for ``name`` in a place that does not have it. A name that is no string is no name of any place."""
    if not isinstance(name, str):
        return TypeError(f"{place.start.format(name=repr(name))} A name is a string. {place.listed_by}")
    start = place.start.format(name=name)
    reason = REFUSED.get(place.function or '', {}).get(name)
    if reason:
        start = f"{start[:-1]}, because {reason}."
    told = where(name, place.function)
    if place.start.startswith('sweep_grid') and name in GRID_NAMES:
        told += f" In a grid it is the key `{GRID_NAMES[name]}`."
    # A near name of the place itself comes before the other places. A name that another place has comes near only
    # when it differs in a letter or two, as `embedding_dim` from `embedding_dims`. A name that no place has comes
    # near when it differs in a few letters, or when one of its words is the name, as `x` in `x_data`. The name itself
    # is no hint. A grid refuses `pairwise` although it is an argument of the function that the grid belongs to.
    # A name that another place has is not replaced by a key that the function sets itself, as `embedding_dims` by
    # `embedding_dim` in a grid of dimensionality().
    words, others = set(name.split('_')), [own for own in place.has if own != name]
    same = near_name(name, [own for own in others if own not in place.sets_itself], 0.9) if told else (
        near_name(name, others, 0.7) or next((own for own in others if own in words), None))
    if same and not reason:
        return TypeError(f"{start} Did you mean `{same}`?" + (f" {told}" if told else ''))
    if told:
        return TypeError(f"{start} {told}")
    close = near_name(name, [own for own in all_names() if own != name])
    if close:
        elsewhere = '' if close in place.has else f" {where(close, place.function)}"
        return TypeError(f"{start} Did you mean `{close}`?{elsewhere}")
    alone = '' if place.shares_names else ' No other part of the library has it.'
    return TypeError(f"{start}{alone} {place.listed_by}")
