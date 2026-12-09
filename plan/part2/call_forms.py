"""The public calls at the end of Part 2, as signatures that Python checks.

This file is plan material. It is no part of the package and it trains nothing. It tests the form
of a call that the owner decided between 3 and 7 Dec 2026. Every quantity is a function of its own.
A signal is a plain array, or an object that contains the data with their description. `mode`,
the group `Processing` and the classes `Lag`, `Pairwise`, `Dimensionality` and `Precision` go.
Every setting has the name of `names.md`.

The file contains seven things.

1. `RECORD` is `names_readings.jsonl`, the name of every setting today and after. The classes of
   this file take their settings from it, so the file contains no second list of names.
2. `OWN` lists, for each of the fourteen public functions, the arguments that belong to that
   function alone. `CHECKS` and `SHARED` are the arguments that the functions have in common.
   `SETTINGS` lists the settings of each class that a call builds: the seven groups, the two steps
   and the three classes of a signal.
3. `unknown` writes the message for a name that a place does not have. A call writes a name in
   five kinds of place: an argument of a function, a setting of a group or of a step, a setting of
   a signal, an option of an estimator and a key of a sweep grid. One rule writes the message for
   all of them. The message says where the name belongs. When no place has the name, the message
   names the closest name of the library, or it says that no part of the library has the name.
   `test_one_rule` writes every name in every place that does not have it.
4. `check_form` tests how a group of settings or a step is written. A group is an object, as in
   `model=nmi.Model(...)`. A step that is off unless asked is `True` or an object. The owner
   agreed to this rule on 3 Dec 2026. `check_direction` tests how a function whose value depends
   on the order of its two signals receives them: by the names `source` and `target`.
5. `EXAMPLES` are full calls in the decided form, with the names after the renaming. Each one
   must fit its signature and the settings of its classes. `REFUSED` are wrong calls. Each one
   must stop with a message that shows the right call.
6. `translate_today` reads every call of `nmi.run` and of the twelve named functions in the tests,
   the tutorials and the pages, writes it in the new form, and tests that form against the
   signatures.
7. `translate_settings` reads every group object and every sweep grid of the same sources and
   counts what becomes of each setting. The rules of the two translations are the map for the
   session that rewrites the calls.

The owner decided the details of the form of a function in these answers. The fourteenth answer
(4 Dec 2026) decided `equalize_rows`, the pairs of a quantity that depends on the order of its two signals,
and the threshold of the warning about few permutations. The sixteenth answer (5 Dec 2026)
decided that the six tuning numbers of `dimensionality` are constants of its module, so the
function has eleven arguments of its own beside its window. The same answer added two settings of
a spike signal, `warn_window_start_spike_fraction_above` and `start_pad_fraction`. The owner has
not confirmed the two names, and example 10 uses them. The eighteenth and the nineteenth answer
(7 Dec 2026) decided four things: a signal carries its description, the window is an argument of
the function, plain MI is one function, and a function with a direction names its two signals.
The twentieth answer (7 Dec 2026) asked for the one rule of item 3, and the twenty-first answer
confirmed the rule. One detail of the signatures is a choice of the author that the owner has not
been asked about. It is the parameter `x` of the one recording that a function with a direction
takes with `pairwise`.

Run it from the root of the repository:

    python plan/part2/call_forms.py

Result on 7 Dec 2026, with the package and the tests of step B-25 of Part 1 (commit 1b49b14):

    the 47 example calls fit their signatures, and the 40 wrong calls stop with a message
    the one rule covers 200 names and 46 places: 14 functions, 12 classes, 6 estimators and 14
        sweep grids. A name is written in a place that does not have it in 6782 cases. In each
        case the message names every place that has the name.
    calls of nmi.run read by the parser: 463. 411 fit a signature of the new form, 6 are refused
        by one and 46 could not be written.
    calls of the named functions: 165. 159 fit, 0 are refused and 6 could not be written.
    of the 570 calls that fit, 38 ask for the correction for the finite sample and 27 for the
        permutation test.
    the calls of today write `estimator` as a string 47 times and as an object 22 times. They
        write a dict in place of a group or a step 11 times. These 58 values change their
        spelling under the rule of `check_form`.
    the sources build 747 group objects. The 619 objects of the groups that stay write 1409
        settings. 878 settings keep their name, 520 get a new name and 11 go. 33 move to another
        place, and 30 objects of today are divided between two groups (28 of `Training` and 2 of
        `Output`).
    the 128 `Processing` objects write 597 settings that the parser reads. 285 are the window or
        the step of the call and become arguments of the function. 242 name the kind of a
        signal, which the class of the signal says. 22 are time stamps and 48 are other settings
        of a signal, and both become arguments of the class.
    the sweep grids have 95 keys that the parser reads. 46 are `run_id`, which becomes
        `n_repeats`. 38 keep their name, 5 get a new name, 4 are a second name of `config.py`
        and 2 are no setting.

The six refused calls are tests that expect an error today: a missing `w_data`, a missing
`history_window`, two unknown arguments, and two requests of the permutation test with the
dimensionality analysis. The 52 calls that could not be written pass the mode as a variable (23),
keep the mode or the data in a dict or a list that the parser cannot read (24), build the config
of the mode elsewhere (4) or pass the config of another mode to test the warning (1).

Three limits apply to the calls that fit. 73 of them pass more keywords in a dict that the parser
cannot read, and the test did not see those keywords. 60 take the description of their signals
from a place that the parser cannot read, so the test did not see their window. 4 calls of a
function over time set a window of one time step, and the new form reads that step from the
signals. One `Processing` object writes two different windows for its streams. It is the test
that such a call is refused, as it is today.

`python plan/part2/call_forms.py --list` also prints each refused call with its place.
"""
import ast
import collections
import difflib
import glob
import inspect
import json
import pathlib
import re
import sys
import types

import neural_mi

# ----------------------------------------------------------------------------------------------
# 0. The names
# ----------------------------------------------------------------------------------------------

# One line for each setting: its group and its name today, its name after the renaming (`final`,
# None when the setting goes) and the place that it moves to. A new setting has no name of today.
RECORD = [json.loads(line) for line in open(pathlib.Path(__file__).parent / 'names_readings.jsonl')
          if line.strip()]


def homes(record: dict) -> tuple:
    """The places that have a setting after the renaming and the moves. A setting of a signal can
    have several, as `timestamps` belongs to `nmi.Continuous` and to `nmi.Categorical`."""
    to = record['moves_to'] or record['group']
    return tuple(to) if isinstance(to, list) else (to,)


def after(group: str) -> tuple:
    """The settings of a place after the renaming and the moves, each one once."""
    return tuple(dict.fromkeys(r['final'] for r in RECORD if r['final'] and group in homes(r)))


def renames(*groups: str) -> dict:
    """For each setting that these groups have today: the places that have it after, and its name."""
    return {r['today']: (homes(r), r['final']) for r in RECORD if r['today'] and r['group'] in groups}


# The settings of a stream of today, by its kind, and the class that describes a signal of that
# kind since 7 Dec 2026 (signals.md).
STREAMS = {kind: f"x_params of a '{kind}' stream" for kind in ('continuous', 'spike', 'categorical')}
SIGNALS = {'continuous': 'Continuous', 'spike': 'Spikes', 'categorical': 'Categorical'}

# ----------------------------------------------------------------------------------------------
# 1. The signatures
# ----------------------------------------------------------------------------------------------

# The window of a call. A call has one window and one step for all of its signals, as today
# (`one_grid`, data/handler.py). Without `window_size` the call reads the rows as they are given.
# `step_size` is a distance in the unit of the window, and `step_fraction` writes the step as a
# fraction of the window. A call sets one of the two.
WINDOW = "window_size=None, step_size=None, step_fraction=None"
# The functions that cut windows. A function over time works at one time step and takes no window.
CUT_WINDOWS = ('mi', 'conditional_mi', 'interaction_information', 'dimensionality', 'coding_precision')
# The functions whose value depends on the order of their two signals (established/named_direction.py).
# They take the two signals by the required keywords `source` and `target`. Decided on 7 Dec 2026.
DIRECTED = ('transfer_entropy', 'conditional_transfer_entropy', 'directed_information_rate',
            'cross_predictive_information')

# The arguments that belong to one function. A window, a lag and a list of pairs are written by
# name. A window or a lag may be a list, and the call then estimates every value of the list
# (step E-10: a list in an argument is a key of the grid).
# Decided on 4 Dec 2026 (fourteenth answer): for a quantity that depends on the order of its two
# signals, `pairwise=True` estimates each pair once, from the channel with the smaller index to
# the other one. `both_directions=True` adds the other half of the matrix. A list of pairs is
# estimated as it is written, from the first channel of a pair to the second.
# One recording is passed alone and by position, as `x`, when the call asks for the pairs of its
# channels. `mi(x, pairwise=True)` and `transfer_entropy(x, history_window=5, pairwise=True)` are
# the two forms of it.
OWN = {
    # the quantities
    'mi':                           f"x, y=None, *, {WINDOW}, lag=0, pairwise=False",
    'conditional_mi':               f"x, y=None, *, given, {WINDOW}, lag=0, pairwise=False",
    'interaction_information':      f"x, y, w, *, {WINDOW}",
    'transfer_entropy':             "x=None, *, source=None, target=None, history_window, "
                                    "future_window=1, both_directions=False, stride=1, lag=0, "
                                    "pairwise=False",
    'conditional_transfer_entropy': "x=None, *, source=None, target=None, given, history_window, "
                                    "future_window=1, both_directions=False, stride=1, lag=0, "
                                    "pairwise=False",
    'active_information_storage':   "x, *, history_window, future_window=1, stride=1",
    'predictive_information':       "x, *, history_window, future_window=None, stride=1",
    'cross_predictive_information': "*, source, target, history_window, future_window=None, stride=1",
    'instantaneous_exchange':       "x, y, *, history_window, stride=1",
    'directed_information_rate':    "*, source, target, history_window, stride=1",
    'mi_rate':                      "x, y, *, history_window, half_window_x, stride=1",
    'custom_quantity':              "data, spec, *, stride=1",
    # two measurements that are no MI value: a number of dimensions and a scale
    'dimensionality':               f"x, y=None, *, {WINDOW}, embedding_dims='auto', n_restarts=4, "
                                    "plateau_fraction=0.95, reference_dim='auto', "
                                    "channel_split_method='random', n_channel_splits=None, "
                                    "temporal_lag=1, first_side_channels=None, "
                                    "confirm_steps=3, warn_restart_spread_above=0.1, "
                                    "warn_reference_held_out_shortfall_above=0.1",
    'coding_precision':             f"x, y, *, {WINDOW}, corruption_levels, corrupted_signal='x', "
                                    "corruption_method='rounding', n_noise_draws=50, "
                                    "threshold_fraction=0.9",
}
# Decided on 7 Dec 2026 (eighteenth answer): plain MI is one function. `mi(x, y, window_size=1)` is
# the `instantaneous_mi` of today and `mi(x, y, window_size=10)` is the `block_mi` of today, so the
# library has fourteen public functions.
# Decided on 5 Dec 2026 (sixteenth answer): the six numbers that tune the default sizes of
# `dimensionality` are constants of the module and no arguments (step A-12). A user who wants
# another search range gives `embedding_dims` and `reference_dim`. Their default is 'auto', the
# word of the library for a value that the library chooses.

# The two checks of an estimate. Every quantity takes them. `True` asks for the defaults, and an
# object sets the details: `nmi.Rigorous(...)` or `nmi.Permutation(...)`.
# Decided on 4 Dec 2026: the permutation test runs 25 permutations by default (thirteenth
# answer) and warns below 20 (fourteenth answer).
CHECKS = "rigorous=False, permutation=False"
# The table of step E-08 refuses both checks for these two functions, so they do not list them.
WITHOUT_CHECKS = ('dimensionality', 'coding_precision')

# The groups of settings and the settings of the run. Every function takes them.
SHARED = ("preprocessing=None, model=None, training=None, evaluation=None, "
          "split=None, estimator=None, output=None, sweep_grid=None, equalize_rows=False, "
          "n_repeats=1, n_workers=1, warn_networks_above=100, seed=None, device=None, verbose=True, "
          "show_progress=True")

# How an argument is passed. Each kind of argument has one written form. The owner agreed to
# this rule on 3 Dec 2026 and to the form of a signal on 7 Dec 2026 (README, "How a setting is
# passed").
#   a signal              a plain array, or an object that contains the data with their
#                         description: nmi.Continuous(...), nmi.Spikes(...) or nmi.Categorical(...)
#   what is measured      a plain value: `given`, a window, `lag`, `pairwise`
#   how it is estimated   an object of the group, as in model=nmi.Model(...). A group that is
#                         left out has its defaults. A string or a dict is not taken in its place.
#   a step that is off    True for its defaults, or an object of the step for other settings
#   the run               a plain value
GROUPS = {'preprocessing': 'Preprocessing', 'model': 'Model', 'training': 'Training',
          'evaluation': 'Evaluation', 'split': 'Split', 'estimator': 'Estimator', 'output': 'Output'}
STEPS = {'rigorous': 'Rigorous', 'permutation': 'Permutation'}


def _signature(name: str) -> inspect.Signature:
    own = OWN[name]
    checks = '' if name in WITHOUT_CHECKS else f", {CHECKS}"
    return inspect.signature(eval(f"lambda {own}{checks}, {SHARED}: None"))


SIGNATURES = {name: _signature(name) for name in OWN}

# The record and the signatures agree on every name.
_listed = {p for sig in SIGNATURES.values() for p in sig.parameters}
_recorded = set(after('a quantity function') + after('nmi.dimensionality') + after('nmi.precision'))
assert _recorded <= _listed, f"in the record and in no signature: {sorted(_recorded - _listed)}"
assert set(after('nmi.dimensionality')) <= set(SIGNATURES['dimensionality'].parameters)
assert set(after('nmi.precision')) <= set(SIGNATURES['coding_precision'].parameters)
for _name, _sig in SIGNATURES.items():
    assert ('window_size' in _sig.parameters) == (_name in CUT_WINDOWS), _name
    assert ('source' in _sig.parameters) == (_name in DIRECTED), _name

# The options of each estimator (reference/PARAMETERS.md, `Estimator`), by their names after.
# `tuba` and `nwj` exist as bounds today and become selectable in R-03. `gaussian` is added by
# A-10. That step also names its options and adds them here.
ESTIMATOR_OPTIONS = {'infonce': (), 'smile': ('clip',),
                     'ksg': ('n_neighbors', 'gaussianize', 'exclusion_window', 'warn_tied_fraction_above'),
                     'tuba': (), 'nwj': (), 'gaussian': ('ridge_fraction', 'warn_rows_per_dimension_below')}
assert {o for options in ESTIMATOR_OPTIONS.values() for o in options} | {'name'} == set(after('nmi.Estimator'))

# The settings of each class that a call builds: the seven groups, the two steps and the three
# classes of a signal. `nmi.Estimator` takes the name of the estimator and then the options of
# that estimator, so its one setting of its own is `name`.
SETTINGS = {cls: after(f"nmi.{cls}") for cls in list(GROUPS.values()) + list(STEPS.values())
            + list(SIGNALS.values()) if cls != 'Estimator'}
SETTINGS['Estimator'] = ('name',)
# The keyword of a function that takes an object of a class. A signal has none.
KEYWORD = {cls: keyword for keyword, cls in list(GROUPS.items()) + list(STEPS.items())}
# The arguments of a function that may be a key of `sweep_grid`: a window, a step or a lag (E-10).
# Every setting of a group and of a signal may be a key too. Today a grid takes the settings of
# the schema and of the streams (`_validate_sweep`, run.py).
GRID_ARGUMENTS = ('window_size', 'step_size', 'step_fraction', 'lag', 'history_window',
                  'future_window', 'half_window_x')

# ----------------------------------------------------------------------------------------------
# 2. One rule for a name that a place does not have
# ----------------------------------------------------------------------------------------------
# A call writes a name of the library in five kinds of place: an argument of a function, a
# setting of a group or of a step, a setting of a signal, an option of an estimator and a key of
# a sweep grid. On 7 Dec 2026 (twentieth answer) the owner asked that a misplaced name is told
# where it belongs in every such place, and in no single place alone. `unknown` writes the
# message for all of them. It has three cases.
#   1. Another place of the library has the name. The message says which, with the form to write.
#   2. No place has the name, and a name of the library is close to it. The message asks whether
#      that name was meant. Python gives this answer by itself today, from version 3.13 on.
#   3. Neither. The message says that no part of the library has the name.


def belongs(name: str) -> dict:
    """Every place of the library that has `name`: the functions that take it as an argument, the
    classes that have it as a setting and the estimators that have it as an option."""
    return {'functions': tuple(f for f, sig in SIGNATURES.items() if name in sig.parameters),
            'classes': tuple(cls for cls, settings in SETTINGS.items() if name in settings),
            'estimators': tuple(e for e, options in ESTIMATOR_OPTIONS.items() if name in options)}


ALL_NAMES = tuple(dict.fromkeys(
    [p for sig in SIGNATURES.values() for p in sig.parameters]
    + [s for settings in SETTINGS.values() for s in settings]
    + [o for options in ESTIMATOR_OPTIONS.values() for o in options]))


def _listed_as(items: list) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def where(name: str, function: str = None) -> str:
    """The sentences that say where `name` belongs. `function` is the function of the call that
    wrote the name in a wrong place, when that place is a function or its sweep grid."""
    found, parts = belongs(name), []
    takers = [f for f in found['functions'] if f != function]
    if function and f"conditional_{function}" in takers:
        parts.append(f"nmi.conditional_{function}() is the same quantity with `{name}`.")
    elif takers:
        others = [f for f in SIGNATURES if f != function]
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
        form = (f"{KEYWORD[first]}=nmi.{first}({name}=...)" if first in KEYWORD
                else f"nmi.{first}(data, {name}=...)")
        classes = ' and of '.join(f"nmi.{cls}()" for cls in found['classes'])
        parts.append(f"It is a setting of {classes}, as in {form}.")
    if found['estimators']:
        first = found['estimators'][0]
        estimators = _listed_as([repr(e) for e in found['estimators']])
        parts.append(f"It is an option of the estimator {estimators}, as in "
                     f"estimator=nmi.Estimator({first!r}, {name}=...).")
    return ' '.join(parts)


def unknown(start: str, has: tuple, name: str, listed_by: str, function: str = None) -> TypeError:
    """The error for a name that a place does not have. `start` is the sentence that names the
    place and the name, `has` are the names of the place, and `listed_by` says where a user reads
    them."""
    told = where(name, function)
    if told:
        return TypeError(f"{start} {told}")
    close = (difflib.get_close_matches(name, has, n=1, cutoff=0.75)
             or difflib.get_close_matches(name, ALL_NAMES, n=1, cutoff=0.75))
    if close:
        elsewhere = '' if close[0] in has else f" {where(close[0], function)}"
        return TypeError(f"{start} Did you mean `{close[0]}`?{elsewhere}")
    return TypeError(f"{start} No other part of the library has it. {listed_by}")


def grid_keys(function: str) -> tuple:
    """The names that a sweep grid of `function` takes as a key."""
    own = tuple(p for p in SIGNATURES[function].parameters if p in GRID_ARGUMENTS)
    settings = tuple(s for cls, names in SETTINGS.items() if cls not in STEPS.values() for s in names)
    options = tuple(o for names in ESTIMATOR_OPTIONS.values() for o in names)
    return tuple(dict.fromkeys(own + settings + options))


# Each place as the rule sees it: the sentence that starts the message, the names that the place
# has, where a user reads those names, and the function of the call when the place is a function.
# The message names the other functions that take the name.
def place_of_function(function: str) -> tuple:
    return (f"{function}() takes no `{{name}}`.", tuple(SIGNATURES[function].parameters),
            f"help(nmi.{function}) lists the arguments of {function}().", function)


def place_of_class(cls: str) -> tuple:
    return (f"nmi.{cls}() has no setting `{{name}}`.", SETTINGS[cls],
            f"help(nmi.{cls}) lists the settings of nmi.{cls}().", None)


def place_of_estimator(estimator: str) -> tuple:
    return (f"The estimator {estimator!r} has no option `{{name}}`.", ESTIMATOR_OPTIONS[estimator],
            "help(nmi.Estimator) lists the options of each estimator.", None)


def place_of_grid(function: str) -> tuple:
    # A key that is an argument of the function itself is told so, hence no function is left out.
    return (f"sweep_grid of {function}() takes no key `{{name}}`.", grid_keys(function),
            "reference/PARAMETERS.md lists the settings that a grid can vary.", None)


def refuse(place: tuple, name: str) -> TypeError:
    """The error for `name` in a place that does not have it."""
    start, has, listed_by, function = place
    return unknown(start.format(name=name), has, name, listed_by, function)


class _Unread:
    """The value of an argument of a call of today, which the parser reads but does not evaluate."""


UNREAD = _Unread()


def check_form(function: str, name: str, value) -> None:
    """Refuse a group or a step that is not written in its one form, and show that form."""
    if isinstance(value, _Unread):
        return
    kind = type(value).__name__
    if name in GROUPS:
        group = GROUPS[name]
        if value is None or kind == group:
            return
        message = f"{function}() takes `{name}` as nmi.{group}(...)."
        if isinstance(value, str):
            message += f" Write {name}=nmi.{group}({value!r})."
        elif isinstance(value, dict):
            inside = ', '.join(f"{key}={item!r}" for key, item in value.items())
            message += f" Write {name}=nmi.{group}({inside})."
        elif isinstance(value, bool):
            message += " Leave it out for the defaults."
        raise TypeError(message)
    if name in STEPS:
        step = STEPS[name]
        if value is True or value is False or kind == step:
            return
        message = f"{function}() takes `{name}` as True, for the defaults, or as nmi.{step}(...)."
        if isinstance(value, dict):
            inside = ', '.join(f"{key}={item!r}" for key, item in value.items())
            message += f" Write {name}=nmi.{step}({inside})."
        raise TypeError(message)


def check_direction(function: str, args: tuple, kwargs: dict) -> None:
    """Refuse a call of a function with a direction that does not name its two signals. The four
    functions take `source` and `target` by name. Two of them also take one recording alone, by
    position, with `pairwise` (established/named_direction.py)."""
    signature = SIGNATURES[function]
    required = [p.name for p in signature.parameters.values()
                if p.kind is p.KEYWORD_ONLY and p.default is p.empty and p.name not in ('source', 'target')]
    written = (f"Write {function}(source=..., target=..., "
               f"{', '.join(f'{name}=...' for name in required)}).")
    named = [role for role in ('source', 'target') if kwargs.get(role) is not None]
    args = args or ((kwargs['x'],) if kwargs.get('x') is not None else ())
    if len(args) >= 2:
        raise TypeError(f"{function}() takes its two signals by name, because its value depends on "
                        f"their order. {written}")
    if args and named:
        raise TypeError(f"{function}() takes two signals as `source` and `target`, or one recording "
                        f"alone with pairwise. It got both forms.")
    if args and 'pairwise' not in signature.parameters:
        raise TypeError(f"{function}() takes its two signals by name. {written}")
    if args and kwargs.get('pairwise', False) is False:
        raise TypeError(f"{function}() needs `source` and `target`. With one recording, pairwise=True "
                        f"estimates every pair of its channels.")
    if not args and len(named) < 2:
        got = f"`{named[0]}` alone" if named else 'neither'
        raise TypeError(f"{function}() needs `source` and `target`. It got {got}.")


CALLS_TESTED = [0]


def call(function: str, *args, **kwargs) -> inspect.BoundArguments:
    """Test a call against the signature of `function`, as the package would at the end."""
    signature = SIGNATURES[function]
    CALLS_TESTED[0] += 1
    for keyword in kwargs:
        if keyword not in signature.parameters:
            raise refuse(place_of_function(function), keyword)
    if function in DIRECTED:
        check_direction(function, args, kwargs)
    bound = signature.bind(*args, **kwargs)        # Python refuses a missing argument by itself
    bound.apply_defaults()
    for keyword, value in kwargs.items():
        check_form(function, keyword, value)
    values = bound.arguments
    # Two rules between two arguments. The second signal may be left out only when the call asks
    # for every pair of channels of the first. A call writes its step in one of two ways.
    if 'y' in values and 'pairwise' in values and values['y'] is None and values['pairwise'] is False:
        raise TypeError(f"{function}() needs a second signal `y`. With one signal, pairwise=True "
                        f"estimates every pair of its channels.")
    if values.get('step_size') is not None and values.get('step_fraction') is not None:
        raise TypeError(f"{function}() got `step_size` and `step_fraction`. Both write the step "
                        f"between two windows. Pass one of them.")
    grid = values.get('sweep_grid')
    for key in grid if isinstance(grid, dict) else ():
        if key not in grid_keys(function):
            raise refuse(place_of_grid(function), key)
    return bound


def _settings_class(cls: str, takes_data: bool = False) -> type:
    """Stands for a group, a step or the description of a signal at the end. It takes the settings
    of the record, by their names after. A signal takes its data first, as in
    nmi.Spikes(spike_times, bin_size=0.01). It is a record: it computes nothing when it is built."""
    fields = SETTINGS[cls]

    def __init__(self, *data, **settings):
        if len(data) != (1 if takes_data else 0):
            raise TypeError(f"nmi.{cls}() takes the data of the signal first and every setting by name."
                            if takes_data else f"nmi.{cls}() takes every setting by name.")
        for name in settings:
            if name not in fields:
                raise refuse(place_of_class(cls), name)

    return type(cls, (), {'__init__': __init__, 'fields': fields})


class Estimator:
    """Stands for the group at the end: the name first, then the options of that estimator as
    keywords. Today the options are a dict, `Estimator(name='ksg', params={'k': 4})`."""

    def __init__(self, name='infonce', **options):
        if name not in ESTIMATOR_OPTIONS:
            raise TypeError(f"There is no estimator {name!r}. The estimators: "
                            f"{', '.join(ESTIMATOR_OPTIONS)}.")
        for option in options:
            if option not in ESTIMATOR_OPTIONS[name]:
                raise refuse(place_of_estimator(name), option)


CLASSES = {cls: _settings_class(cls, takes_data=cls in SIGNALS.values()) for cls in SETTINGS
           if cls != 'Estimator'}
CLASSES['Estimator'] = Estimator


def _namespace() -> types.SimpleNamespace:
    """`nmi` as the examples see it: the functions, the groups and the signals at the end."""
    space = types.SimpleNamespace(**CLASSES)
    for name in OWN:
        setattr(space, name, (lambda name: lambda *a, **k: call(name, *a, **k))(name))
    return space


def test_one_rule() -> None:
    """Write every name of the library in every place that does not have it, and check that the
    message names each place that has it."""
    places = ([place_of_function(f) for f in SIGNATURES] + [place_of_class(cls) for cls in SETTINGS]
              + [place_of_estimator(e) for e in ESTIMATOR_OPTIONS] + [place_of_grid(f) for f in SIGNATURES])
    pairs = 0
    for place in places:
        _, has, _, function = place
        for name in ALL_NAMES:
            if name in has:
                continue
            pairs += 1
            message = str(refuse(place, name))
            found = belongs(name)
            takers = [f for f in found['functions'] if f != function]
            if function and f"conditional_{function}" in takers:
                assert f"nmi.conditional_{function}() is the same quantity" in message, message
            elif 'every' in message:
                named = set(re.findall(r"(\w+)\(\)", message.split('every')[1].split('.')[0]))
                assert named == {f for f in SIGNATURES if f != function and f not in takers}, message
            else:
                assert all(f"{f}()" in message for f in takers), message
            assert all(f"nmi.{cls}()" in message for cls in found['classes']), message
            assert all(repr(e) in message for e in found['estimators']), message
            assert takers or found['classes'] or found['estimators'], (place[0], name)
    several = sum(sum(bool(v) for v in belongs(name).values()) > 1 for name in ALL_NAMES)
    print(f"the one rule for a name that a place does not have: {len(ALL_NAMES)} names and "
          f"{len(places)} places ({len(SIGNATURES)} functions, {len(SETTINGS)} classes, "
          f"{len(ESTIMATOR_OPTIONS)} estimators and {len(SIGNATURES)} sweep grids). In each of the "
          f"{pairs} cases of a name in a place that does not have it, the message names every "
          f"place that has the name. {several} names belong to places of two kinds.")


# ----------------------------------------------------------------------------------------------
# 3. The calls shown to the owner
# ----------------------------------------------------------------------------------------------

EXAMPLES = '''
# The signals of a call (signals.md). A signal is a plain array, or an object that contains the
# data with their description. The window is an argument of the function.
spikes = nmi.Spikes(spike_times, bin_size=0.01)
position = nmi.Continuous(pos, timestamps=pos_t)
result = nmi.mi(spikes, position, window_size=0.1)
result = nmi.conditional_mi(spikes, position, given=nmi.Categorical(direction, timestamps=pos_t),
                            window_size=0.1)

# 1. One number, with everything that a careful analysis sets.
result = nmi.mi(
    nmi.Spikes(spikes_ca1), nmi.Spikes(spikes_ca3),
    window_size=0.5,
    model=nmi.Model(embedding_dim=16, hidden_dim=128),
    training=nmi.Training(max_epochs=200, batch_size=256, patience=20),
    evaluation=nmi.Evaluation(test_eval_rows=2000),
    split=nmi.Split(split_method='blocked'),
    estimator=nmi.Estimator('smile', clip=5.0),
    rigorous=True,
    permutation=True,
    n_repeats=5, n_workers=4, seed=0,
)

# 2. The same quantity at 21 lags. A list in an argument is a sweep.
curve = nmi.mi(
    nmi.Continuous(lfp, sample_rate=1000.0), nmi.Continuous(running_speed, sample_rate=1000.0),
    window_size=0.2,
    lag=range(-10, 11),
    permutation=nmi.Permutation(n_permutations=200),
    seed=0,
)

# 3. The same quantity between every pair of channels of one recording.
matrix = nmi.mi(
    nmi.Spikes(spike_times),
    window_size=0.5,
    pairwise=True,
    n_workers=8, seed=0,
)

# 4. Transfer entropy given a third signal, in both directions, for four history lengths,
#    each one corrected for the finite sample. The two signals are named by their roles.
te = nmi.conditional_transfer_entropy(
    source=ca3, target=ca1, given=entorhinal,
    history_window=[1, 2, 5, 10],
    both_directions=True,
    rigorous=nmi.Rigorous(n_chunks=range(1, 7)),
    model=nmi.Model(embedding_dim=16, hidden_dim=128),
    n_workers=4, seed=0,
)

# 5. A quantity of one recording, with a sweep of a setting of the network.
storage = nmi.active_information_storage(
    lfp,
    history_window=[1, 2, 5, 10],
    sweep_grid={'embedding_dim': [4, 8, 16]},
    seed=0,
)

# 6. Transfer entropy between every pair of neurons, at three delays. One recording is passed
#    alone. A function over time takes no window. Its time step is the bin of the spikes.
network = nmi.transfer_entropy(
    nmi.Spikes(spike_times, bin_size=0.01),
    history_window=5,
    pairwise=True,
    lag=[0, 1, 2],
    n_workers=8, seed=0,
)

# 7. The two measurements that are no MI value.
dims = nmi.dimensionality(population_a, population_b, n_restarts=4, plateau_fraction=0.95, seed=0)
dims = nmi.dimensionality(population, channel_split_method='random', n_channel_splits=5, seed=0)
dims = nmi.dimensionality(population, channel_split_method='lagged', temporal_lag=5, seed=0)
#    The function chooses the sizes unless the call gives them (the sixteenth answer, 5 Dec 2026).
dims = nmi.dimensionality(population, embedding_dims=range(1, 31), seed=0)
dims = nmi.dimensionality(population, embedding_dims=[1, 2, 4, 8, 16, 32], reference_dim=128, seed=0)
scale = nmi.coding_precision(
    nmi.Spikes(spikes_a), nmi.Spikes(spikes_b),
    window_size=0.5,
    corruption_levels=[0.001, 0.002, 0.005, 0.01, 0.02],
    seed=0,
)

# 8. Images on one side and spikes on the other, as rows that were built before the call. The
#    network of the X side comes from torchvision with its pretrained weights and stays frozen.
#    The MLP of the Y side is trained.
result = nmi.mi(
    images, spike_counts,
    model=nmi.Model(encoder='resnet18', use_pretrained_weights=True, freeze_encoder=True,
                    encoder_y='mlp'),
    preprocessing=nmi.Preprocessing(channel_transform='std'),
    seed=0,
)

# 9. Two continuous signals on two clocks. A window contains recorded samples only. The speed asks
#    for a line across a single missing frame (README, "A window contains recorded samples only").
result = nmi.mi(
    nmi.Continuous(lfp, timestamps=t_lfp),
    nmi.Continuous(running_speed, timestamps=t_speed, interpolation_method='linear', gap_factor=2.5),
    window_size=0.5,
    seed=0,
)

# 10. Spike times with many spikes exactly at the start of a window (the sixteenth answer,
#     5 Dec 2026). The default call stores such a spike as 0.0 and warns. The pad stores every
#     spike 5% of a window later. -1 in the empty slots is the other option.
result = nmi.mi(
    nmi.Spikes(spikes_a, start_pad_fraction=0.05), nmi.Spikes(spikes_b, start_pad_fraction=0.05),
    window_size=0.01,
    seed=0,
)
result = nmi.mi(
    nmi.Spikes(spikes_a, padding_value=-1.0), nmi.Spikes(spikes_b, padding_value=-1.0),
    window_size=0.01,
    seed=0,
)

# The short calls.
nmi.mi(x, y)
nmi.mi(x, y, window_size=10)
nmi.mi(x, y, window_size=10, step_fraction=0.5)
nmi.conditional_mi(x, y, given=w)
nmi.interaction_information(x, y, w)
nmi.transfer_entropy(source=x, target=y, history_window=5)
nmi.transfer_entropy(source=x, target=y, history_window=5, both_directions=True)
nmi.directed_information_rate(source=x, target=y, history_window=5)
nmi.cross_predictive_information(source=x, target=y, history_window=5)
nmi.predictive_information(x, history_window=5)
nmi.mi_rate(x, y, history_window=5, half_window_x=2)
nmi.mi(x, y, lag=3)
nmi.mi(x, y, pairwise=[(0, 1), (2, 5)])
nmi.transfer_entropy(x, history_window=5, pairwise=[(3, 0)])
nmi.mi(x, y, sweep_grid={'lag': range(-10, 11)})
nmi.mi(x, y, sweep_grid={'window_size': [10, 50]})
nmi.mi(spikes, position, window_size=0.1, sweep_grid={'bin_size': [0.005, 0.01]})
nmi.mi(x, y, n_repeats=5)
nmi.custom_quantity({'x': x, 'y': y}, spec)

# A step is switched on with True, or written as an object when a setting differs from its default.
nmi.mi(x, y, rigorous=True)
nmi.mi(x, y, rigorous=nmi.Rigorous(confidence_level=0.95))
nmi.mi(x, y, permutation=True)
nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=200))
# A group is always an object. A group that is left out has its defaults.
nmi.mi(x, y, estimator=nmi.Estimator('ksg', n_neighbors=4))
# The estimator that trains nothing gives the cheap linear answer on the same rows (A-10).
nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))
nmi.mi(x, y, lag=range(-3, 4), estimator=nmi.Estimator('gaussian'))
nmi.mi(x, y, model=nmi.Model(embedding_dim=16))
nmi.mi(x, y, evaluation=nmi.Evaluation(warn_ceiling_fraction_above=0.9))
nmi.mi(x, y, output=nmi.Output(embedding_whitening_method='none', save_best_model_path='best.pt'))
'''

REFUSED = [
    # a name in a place that does not have it: one rule writes every one of these messages
    "nmi.mi(x, y, given=w)",
    "nmi.transfer_entropy(source=x, target=y, history_window=5, given=w)",
    "nmi.active_information_storage(x, history_window=5, lag=3)",
    "nmi.dimensionality(x, y, rigorous=True)",
    "nmi.coding_precision(x, y, corruption_levels=[0.01], permutation=True)",
    "nmi.transfer_entropy(source=x, target=y, history_window=5, window_size=10)",
    "nmi.mi(x, y, embedding_dim=16)",
    "nmi.mi(x, y, bin_size=0.01)",
    "nmi.mi(x, y, n_neighbors=4)",
    "nmi.mi(x, y, training=nmi.Training(warn_ceiling_fraction_above=0.9))",
    "nmi.mi(x, y, training=nmi.Training(save_best_model_path='best.pt'))",
    "nmi.mi(x, y, model=nmi.Model(lag=3))",
    "nmi.mi(x, y, model=nmi.Model(seed=0))",
    "nmi.mi(x, y, rigorous=nmi.Rigorous(n_permutations=200))",
    "nmi.mi(nmi.Spikes(spike_times, window_size=0.1), y)",
    "nmi.mi(nmi.Continuous(lfp, bin_size=0.01), y, window_size=0.5)",
    "nmi.mi(nmi.Spikes(spike_times, timestamps=t), y, window_size=0.5)",
    "nmi.mi(x, y, estimator=nmi.Estimator('smile', n_neighbors=4))",
    "nmi.active_information_storage(x, history_window=5, sweep_grid={'lag': [1, 2]})",
    "nmi.mi(x, y, sweep_grid={'n_permutations': [25, 100]})",
    # a name that no place of the library has
    "nmi.mi(x, y, model=nmi.Model(embeding_dim=16))",
    "nmi.mi(x, y, embeding_dim=16)",
    "nmi.mi(x, y, model=nmi.Model(backbone='resnet18'))",
    "nmi.mi(x, y, mode='lag')",
    "nmi.dimensionality(x, grid_reach_factor=3.0)",
    "nmi.mi(x, y, estimator=nmi.Estimator('ksg', k=4))",
    "nmi.mi(x, y, sweep_grid={'nonsense': [1, 2]})",
    # the two signals of a function with a direction
    "nmi.transfer_entropy(x, y, history_window=5)",
    "nmi.transfer_entropy(x, history_window=5)",
    "nmi.transfer_entropy(source=x, history_window=5)",
    "nmi.conditional_transfer_entropy(x, y, w, history_window=5)",
    "nmi.directed_information_rate(x, y, history_window=5)",
    "nmi.cross_predictive_information(x, history_window=5)",
    # an argument that is missing, and two arguments that do not go together
    "nmi.mi(x)",
    "nmi.transfer_entropy(source=x, target=y)",
    "nmi.mi(x, y, window_size=10, step_size=5, step_fraction=0.5)",
    # a group or a step that is not written in its one form
    "nmi.mi(x, y, estimator='smile')",
    "nmi.mi(x, y, model={'embedding_dim': 16})",
    "nmi.mi(x, y, training=True)",
    "nmi.mi(x, y, rigorous={'confidence_level': 0.95})",
]


class _Names(dict):
    """Every name of data in an example stands for an array."""

    def __missing__(self, key):
        return f"<{key}>"


def test_examples() -> None:
    space = _Names(nmi=_namespace(), range=range)
    before = CALLS_TESTED[0]
    exec(EXAMPLES, {'__builtins__': {}}, space)
    print(f"the {CALLS_TESTED[0] - before} example calls fit their signatures")
    print("the wrong calls and their messages:")
    for text in REFUSED:
        try:
            eval(text, {'__builtins__': {}}, _Names(nmi=_namespace()))
        except TypeError as error:
            print(f"    {text}\n        TypeError: {error}")
        else:
            raise AssertionError(f"{text} was accepted")


# ----------------------------------------------------------------------------------------------
# 4. Every call of today, written in the new form
# ----------------------------------------------------------------------------------------------

NAMED_TODAY = ['active_information_storage', 'predictive_information', 'instantaneous_mi',
               'cross_predictive_information', 'block_mi', 'transfer_entropy',
               'conditional_transfer_entropy', 'interaction_information', 'mi_rate',
               'instantaneous_exchange', 'directed_information_rate', 'offset_quantity']

# The function that replaces each mode of `run`.
FUNCTION_OF_MODE = {
    'estimate': 'mi', 'sweep': 'mi', 'rigorous': 'mi', 'lag': 'mi', 'pairwise': 'mi',
    'conditional': 'conditional_mi', 'interaction': 'interaction_information',
    'transfer': 'transfer_entropy',            # conditional_transfer_entropy with a `w_data`
    'dimensionality': 'dimensionality', 'precision': 'coding_precision',
}
# Plain MI is one function since 7 Dec 2026, so two functions of today become `mi` with a window.
FUNCTION_AFTER = {'offset_quantity': 'custom_quantity', 'instantaneous_mi': 'mi', 'block_mi': 'mi'}
MODE_CONFIGS = ('rigorous', 'precision', 'lag', 'transfer', 'dimensionality', 'conditional',
                'interaction', 'pairwise')
FIT_FIELDS = ('gamma_range', 'curvature_t_threshold', 'min_gamma_points', 'confidence_level',
              'residual_threshold', 'leverage_threshold', 'left_out_share', 'temporal_chunking')
PERMUTATION_TODAY = ('permutation_test', 'n_permutations', 'permutation_shuffle',
                     'permutation_min_shift', 'min_permutations')
# An argument of today and its name at the end.
RENAMED = {'x_data': 'x', 'y_data': 'y', 'k': 'history_window', 'h': 'history_window',
           'future_k': 'future_window', 'prediction_horizon': 'future_window',
           'lag_range': 'lag', 'pairs': 'pairwise',
           **{today: final for today, (_, final) in renames('a quantity function').items()}}
# The fields of the two configs that become the arguments of a function. A field that goes is None.
FIELDS_OF_MODE = {'dimensionality': {t: f for t, (_, f) in renames('nmi.dimensionality').items()},
                  'precision': {t: f for t, (_, f) in renames('nmi.precision').items()}}
# The one field of `Dimensionality` that goes because another group has the same threshold.
CEILING_THRESHOLD = 'ceiling_mi_fraction'
# The other fields of `Dimensionality` that go are the six tuning numbers. They are constants of
# the module at the end (sixteenth answer, 5 Dec 2026), so a call that sets one has no new form.
CONSTANTS_AT_THE_END = tuple(t for t, f in FIELDS_OF_MODE['dimensionality'].items()
                             if f is None and t != CEILING_THRESHOLD)
assert len(CONSTANTS_AT_THE_END) == 6


ROOT = pathlib.Path(__file__).resolve().parents[2]     # the root of the repository


def _sources():
    """The code of the tests, the tutorials and the pages. The paths start at the root of the
    repository, so the script gives the same output from every working directory."""
    def found(pattern):
        return sorted(glob.glob(pattern, root_dir=ROOT, recursive=True))

    for path in found('tests/**/*.py'):
        yield path, (ROOT / path).read_text()
    for notebook in found('tutorials/*.ipynb'):
        for i, cell in enumerate(json.loads((ROOT / notebook).read_text())['cells']):
            if cell['cell_type'] == 'code':
                lines = ''.join(cell['source']).splitlines(True)
                yield f"{notebook} cell {i}", ''.join(
                    line for line in lines if not line.lstrip().startswith(('%', '!')))
    pages = found('reference/*.md') + found('docs/**/*.md') + ['README.md']
    for page in sorted(pages):
        blocks = re.findall(r"```python\n(.*?)```", (ROOT / page).read_text(), flags=re.S)
        for i, block in enumerate(blocks):
            yield f"{page} block {i}", block


CONFIG_CLASSES = ('Rigorous', 'Precision', 'Lag', 'Transfer', 'Dimensionality', 'Conditional',
                  'Interaction', 'Pairwise')


def _called(value):
    """The name of the function that a call node calls."""
    target = value.func
    return target.attr if isinstance(target, ast.Attribute) else getattr(target, 'id', None)


def _assigned_once(tree) -> dict:
    """Each name that a source assigns exactly once, with the assigned value. A name that is also
    a parameter of a function of the source is left out, because a call may mean the parameter."""
    values = collections.defaultdict(list)
    parameters = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            values[node.targets[0].id].append(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = node.args
            parameters.update(p.arg for p in a.posonlyargs + a.args + a.kwonlyargs)
            parameters.update(p.arg for p in (a.vararg, a.kwarg) if p is not None)
    return {name: found[0] for name, found in values.items()
            if len(found) == 1 and name not in parameters}


def _mapping(value, names):
    """The keywords of a dict written as `dict(...)`, as `{...}` or as a name assigned once.
    None when the parser cannot read it."""
    if isinstance(value, ast.Name):
        value = names.get(value.id)
    if isinstance(value, ast.Call) and _called(value) == 'dict' and not value.args:
        if any(k.arg is None for k in value.keywords):
            return None
        return {k.arg: k.value for k in value.keywords}
    if isinstance(value, ast.Dict) and all(isinstance(k, ast.Constant) for k in value.keys):
        return {k.value: v for k, v in zip(value.keys, value.values)}
    return None


def _fields(value, names):
    """The fields of a config written in the call or assigned once, or None for any other value."""
    if isinstance(value, ast.Name):
        value = names.get(value.id)
    if isinstance(value, ast.Call) and _called(value) in CONFIG_CLASSES:
        if any(k.arg is None for k in value.keywords):
            return None
        return [k.arg for k in value.keywords]
    if isinstance(value, ast.Dict) and all(isinstance(k, ast.Constant) for k in value.keys):
        return [k.value for k in value.keys]
    return None


def _keywords(node: ast.Call, names):
    """The keywords of a call with every readable **dict merged in, and the count of unread ones."""
    keywords, unread = {}, 0
    for k in node.keywords:
        if k.arg is not None:
            keywords[k.arg] = k.value
            continue
        inner = _mapping(k.value, names)
        if inner is None:
            unread += 1
        else:
            keywords.update(inner)
    return keywords, unread


# The keyword of today for each group and each step, and the class that an object of it has.
WRITTEN_TODAY = {**{name: (name, group) for name, group in GROUPS.items()},
                 'rigorous': ('rigorous', 'Rigorous'), 'permutation_test': ('permutation', None)}

# How a call of today describes its signals: one `Processing` with the kind, the settings and the
# clock of each stream. The window and the step are keys of the settings of each stream.
STREAM_PARAMS_TODAY = ('x_params', 'y_params', 'w_params')
WINDOW_TODAY = ('window_size', 'step_size')


def _processing_fields(value, names):
    """The fields of a `Processing` of today, written as an object or as a dict in the call or
    assigned once. None when the parser cannot read it."""
    if isinstance(value, ast.Name):
        value = names.get(value.id)
    if isinstance(value, ast.Call) and _called(value) == 'Processing' and not value.args:
        if any(k.arg is None for k in value.keywords):
            return None
        return {k.arg: k.value for k in value.keywords}
    return _mapping(value, names) if value is not None else None


def _add_window(function: str, processing, names, new: set, notes: list) -> None:
    """Write the window that the streams of a call of today set as arguments of the function.
    The other settings of a stream go to the class of its signal (`translate_settings`)."""
    if processing is None:
        return
    fields = _processing_fields(processing, names)
    window, readable = set(), fields is not None
    for key in STREAM_PARAMS_TODAY if readable else ():
        if key in fields:
            inner = _mapping(fields[key], names)
            if inner is None:
                readable = False
            else:
                window |= set(inner) & set(WINDOW_TODAY)
    if not readable:
        notes.append('the description of its signals is built where the parser cannot read it')
    elif function in CUT_WINDOWS:
        new |= window
    elif window:
        notes.append('it sets a window of one time step, which a function over time reads from its signals')


def _name_direction(function: str, positional: int, new: set) -> int:
    """Write the two signals of a function with a direction by their roles. Every call of today
    passes X first and Y second, and X is the source (`te_spec`, analysis/transfer.py)."""
    if function not in DIRECTED:
        return positional
    signals = positional + ('x' in new) + ('y' in new)
    new -= {'x', 'y'}
    if signals == 2:
        new |= {'source', 'target'}
        return 0
    return signals


def _spelling(value, group, names) -> str:
    """How a call of today writes the value of a group or of a step."""
    if isinstance(value, ast.Name):
        value = names.get(value.id, value)
    if isinstance(value, ast.Constant):
        if value.value is None:
            return 'None'
        if isinstance(value.value, bool):
            return 'True or False'
        if isinstance(value.value, str):
            return 'a string'
    if isinstance(value, ast.Dict) or (isinstance(value, ast.Call) and _called(value) == 'dict'):
        return 'a dict'
    if isinstance(value, ast.Call) and _called(value) == group:
        return 'an object'
    return 'a value that the parser cannot read'


DETAILS_TODAY = {'rigorous': FIT_FIELDS,
                 'permutation': ('n_permutations', 'permutation_shuffle', 'permutation_min_shift',
                                 'min_permutations')}


def _sets_detail(node: ast.Call, names, step: str) -> bool:
    """Whether a call of today writes a setting of a step, in the call itself or in a dict or a
    config that the call names and that the source assigns once."""
    seen = [node] + [names[n.id] for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in names]
    for part in seen:
        for inner in ast.walk(part):
            if isinstance(inner, ast.keyword) and inner.arg in DETAILS_TODAY[step]:
                return True
            if isinstance(inner, ast.Constant) and inner.value in DETAILS_TODAY[step]:
                return True
    return False


def _translate_run(node: ast.Call, names):
    """One call of `nmi.run` in the new form: the function, its arguments and what stayed open."""
    if any(isinstance(a, ast.Starred) for a in node.args):
        return None, None, None, ['the data are a *list']
    keywords, unread = _keywords(node, names)
    notes = []
    processing = keywords.pop('processing', None)
    mode = keywords.pop('mode', None)
    if mode is None and unread:
        return None, None, None, ['a **dict that the parser cannot read may contain the mode']
    if unread:
        notes.append('part of the call is a **dict that the parser cannot read')
    if mode is None:
        mode = 'estimate'
    elif isinstance(mode, ast.Constant):
        mode = mode.value
    else:
        return None, None, None, ['the mode is a variable']
    if mode not in FUNCTION_OF_MODE:
        return None, None, None, [f"the test passes the unknown mode {mode!r}"]
    function = FUNCTION_OF_MODE[mode]
    positional = len(node.args)
    new = set()
    if mode == 'lag' and 'lag' not in keywords:
        notes.append("mode='lag' without its config is an error today, and the new form has no such call")
    for name in list(keywords):
        if name == 'rigorous':
            # A step of every function since A-01: rigorous=True or rigorous=Rigorous(...), whatever the mode.
            keywords.pop(name)
            new.add('rigorous')
            continue
        if name in MODE_CONFIGS:
            fields = _fields(keywords.pop(name), names)
            if name != mode:
                return None, None, None, ["it passes the config of another mode, which the new "
                                          "form cannot write"]
            if fields is None:
                return None, None, None, ['the config of the mode is built elsewhere']
            if name == 'rigorous':
                new.add('rigorous')
                continue
            for field in fields:
                if field == 'w_data':
                    if mode == 'interaction':
                        positional += 1
                    else:
                        new.add('given')
                        if mode == 'transfer':
                            function = 'conditional_transfer_entropy'
                elif field == 'rigorous' or field in FIT_FIELDS:
                    new.add('rigorous')
                elif field == 'equalize_n':            # an argument of every function since 4 Dec 2026
                    new.add('equalize_rows')
                elif field in CONSTANTS_AT_THE_END and mode == 'dimensionality':
                    return None, None, None, [f"it sets `{field}`, which is a constant of the module "
                                              f"in the new form"]
                elif field in FIELDS_OF_MODE.get(mode, {}):
                    if FIELDS_OF_MODE[mode][field] is None:    # the ceiling threshold of dimensionality
                        new.add('evaluation')
                    else:
                        new.add(FIELDS_OF_MODE[mode][field])
                else:
                    new.add(RENAMED.get(field, field))
        elif name in PERMUTATION_TODAY:
            keywords.pop(name)
            new.add('permutation')
        else:
            new.add(RENAMED.get(name, name))
    if mode == 'rigorous':
        new.add('rigorous')
    if mode == 'pairwise':
        new.add('pairwise')
    _add_window(function, processing, names, new, notes)
    positional = _name_direction(function, positional, new)
    return function, positional, new, notes


def _translate_named(name: str, node: ast.Call, names):
    """One call of a named function of today in the new form."""
    if any(isinstance(a, ast.Starred) for a in node.args):
        return None, None, None, ['the data are a *list']
    keywords, unread = _keywords(node, names)
    notes = ['part of the call is a **dict that the parser cannot read'] if unread else []
    processing = keywords.pop('processing', None)
    today = inspect.signature(getattr(neural_mi, name))
    order = [p for p in today.parameters if today.parameters[p].kind.name == 'POSITIONAL_OR_KEYWORD']
    given = order[:len(node.args)] + list(keywords)
    function, positional, new = FUNCTION_AFTER.get(name, name), 0, set()
    data_names = {'x_data', 'y_data', 'data', 'spec'}
    for argument in given:
        if argument in data_names or (argument == 'w_data' and name == 'interaction_information'):
            positional += 1
        elif argument == 'w_data':
            new.add('given')
        elif argument in PERMUTATION_TODAY:
            new.add('permutation')
        elif argument == 'stride' and name == 'instantaneous_mi':
            new.add('step_size')                 # every `stride`-th row is a step of that many samples
        else:
            new.add(RENAMED.get(argument, argument))
    if name == 'instantaneous_mi':
        new.add('window_size')                   # a row of one sample is a window of one sample
    _add_window(function, processing, names, new, notes)
    positional = _name_direction(function, positional, new)
    return function, positional, new, notes


def translate_today() -> None:
    counts = collections.Counter()
    open_notes = collections.Counter()
    unwritten = collections.Counter()
    failures = []
    by_function = collections.Counter()
    spellings = collections.defaultdict(collections.Counter)
    for where, source in _sources():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        names = _assigned_once(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            owner = target.value.id if (isinstance(target, ast.Attribute)
                                        and isinstance(target.value, ast.Name)) else None
            name = target.attr if isinstance(target, ast.Attribute) else (
                target.id if isinstance(target, ast.Name) else None)
            if name == 'run' and owner in ('nmi', 'neural_mi'):
                kind = 'run'
                function, positional, new, notes = _translate_run(node, names)
            elif name in NAMED_TODAY and owner in ('nmi', 'neural_mi', None):
                kind = 'named'
                function, positional, new, notes = _translate_named(name, node, names)
            else:
                continue
            counts[kind] += 1
            for keyword, value in _keywords(node, names)[0].items():
                if keyword in WRITTEN_TODAY:
                    argument, group = WRITTEN_TODAY[keyword]
                    spellings[argument][_spelling(value, group, names)] += 1
            line = f"{where}:{getattr(node, 'lineno', '?')}"
            if function is None:
                counts[f"{kind} not written"] += 1
                unwritten[notes[0]] += 1
                continue
            for note in notes:
                open_notes[note] += 1
            try:
                call(function, *(['<data>'] * positional), **{k: UNREAD for k in new})
            except TypeError as error:
                failures.append((line, function, str(error)))
                counts[f"{kind} refused"] += 1
            else:
                counts[f"{kind} fits"] += 1
                by_function[function] += 1
                for step in STEPS:
                    counts[f"asks for {step}"] += step in new
                    counts[f"sets a detail of {step}"] += step in new and _sets_detail(node, names, step)
    print(f"calls of nmi.run read by the parser: {counts['run']}. "
          f"{counts['run fits']} fit a signature of the new form, "
          f"{counts['run refused']} are refused by one and "
          f"{counts['run not written']} could not be written.")
    print(f"calls of the named functions: {counts['named']}. "
          f"{counts['named fits']} fit, {counts['named refused']} are refused and "
          f"{counts['named not written']} could not be written.")
    print("the functions that the calls of today become:")
    for function, n in by_function.most_common():
        print(f"    {function:30s} {n}")
    print("why a call could not be written:")
    for note, n in unwritten.most_common():
        print(f"    {n:4d}  {note}")
    print("notes on a call that was written:")
    for note, n in open_notes.most_common():
        print(f"    {n:4d}  {note}")
    reasons = collections.Counter(re.sub(r"^\w+\(\) ", '', message) for _, _, message in failures)
    print("why a signature refused a call of today:")
    for reason, n in reasons.most_common():
        print(f"    {n:4d}  {reason}")
    if '--list' in sys.argv:
        for line, function, message in failures:
            print(f"    {line}  {message}")
    fits = counts['run fits'] + counts['named fits']
    print(f"of the {fits} calls that fit, {counts['asks for rigorous']} ask for the correction for the "
          f"finite sample and {counts['asks for permutation']} for the permutation test. "
          f"{counts['sets a detail of rigorous']} of the first and "
          f"{counts['sets a detail of permutation']} of the second also write a setting of the step.")
    print("how the calls of today write a group or a step:")
    other_form = 0
    for argument in list(GROUPS) + list(STEPS):
        found = spellings[argument]
        if not found:
            continue
        print(f"    {argument:14s} " + ', '.join(f"{form} {n}" for form, n in found.most_common()))
        if argument in GROUPS:
            other_form += found['a string'] + found['a dict'] + found['True or False']
        else:
            other_form += found['a string'] + found['a dict']
    print(f"    {other_form} of these values are written in a form that the rule above no longer takes.")


# ----------------------------------------------------------------------------------------------
# 5. Every setting that a call of today writes, by its name after
# ----------------------------------------------------------------------------------------------

GROUP_TODAY = {group: f"nmi.{group}" for group in ('Model', 'Training', 'Split', 'Output',
                                                   'Preprocessing', 'Rigorous', 'Estimator')}
# A key of a sweep grid today is the name of a field, or the second name that a `to_base_params`
# of `neural_mi/config.py` gives to the field (config.py:204-205, 215-216, 239-240 and 271-275).
# The eleven second names go, so each one is listed here with its field.
SECOND_NAMES = {'split_mode': ('nmi.Split', 'mode'), 'split_gap_fraction': ('nmi.Split', 'gap_fraction'),
                'estimator_name': ('nmi.Estimator', 'name'), 'estimator_params': ('nmi.Estimator', 'params'),
                'output_units': ('nmi.Output', 'units'),
                'processor_type_x': ('nmi.Processing', 'x'), 'processor_params_x': ('nmi.Processing', 'x_params'),
                'processor_type_y': ('nmi.Processing', 'y'), 'processor_params_y': ('nmi.Processing', 'y_params'),
                'w_processor_type': ('nmi.Processing', 'w'), 'w_processor_params': ('nmi.Processing', 'w_params')}
for _second, (_group, _field) in SECOND_NAMES.items():
    assert _field in renames(_group), (_second, _group, _field)


def _count_setting(table: dict, group: str, name: str, counts, moved, unknown, label: str,
                   can_move: bool = True) -> bool:
    """Count one setting of today under what becomes of it. True when it leaves its group."""
    if name not in table:
        unknown[label if '{' in label else f"{label}({name}=...)"] += 1
        return False
    homes_after, final = table[name]
    if final is None:
        counts['go'] += 1
        return False
    counts['get a new name' if final != name else 'keep their name'] += 1
    if can_move and group not in homes_after:
        counts['move'] += 1
        signal = all(home[4:] in SIGNALS.values() for home in homes_after)
        moved[f"{group} to {'the class of a signal' if signal else ' or '.join(homes_after)}"] += 1
        return True
    return False


def _count_processing(node: ast.Call, names, signals, unknown, stream_table: dict) -> bool:
    """Count what becomes of each setting that one `Processing` of today writes. True when its
    streams write two different values for the window or for the step."""
    values = collections.defaultdict(set)
    for k in node.keywords:
        if k.arg is None:
            signals['unread'] += 1
        elif k.arg in ('x', 'y', 'w'):
            signals['name the kind of a signal, which the class of the signal says'] += 1
        elif k.arg in ('x_time', 'y_time', 'w_time'):
            signals['are the time stamps of a signal, the setting `timestamps` of its class'] += 1
        elif k.arg in STREAM_PARAMS_TODAY:
            inner = _mapping(k.value, names)
            if inner is None:
                signals['unread'] += 1
                continue
            for key, value in inner.items():
                if key in WINDOW_TODAY:
                    signals['are the window or the step of the call, an argument of the function'] += 1
                    values[key].add(ast.unparse(value))
                elif key not in stream_table:
                    unknown[f"Processing({k.arg}={{{key!r}: ...}})"] += 1
                elif stream_table[key][1] is None:
                    signals['go'] += 1
                else:
                    signals['are another setting of a signal, an argument of its class'] += 1
                    signals['renamed'] += stream_table[key][1] != key
        else:
            unknown[f"Processing({k.arg}=...)"] += 1
    return any(len(found) > 1 for found in values.values())


def translate_settings() -> None:
    counts, moved, unknown = collections.Counter(), collections.Counter(), collections.Counter()
    objects, divided = collections.Counter(), collections.Counter()
    signals, two_windows = collections.Counter(), 0
    grid, grid_unknown = collections.Counter(), collections.Counter()
    stream_table = renames(*STREAMS.values())
    by_name = collections.defaultdict(set)
    for r in RECORD:
        if r['today']:
            by_name[r['today']].add(r['final'])
    for where, source in _sources():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        names = _assigned_once(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            called = _called(node)
            if called == 'Processing':
                objects[called] += 1
                two_windows += _count_processing(node, names, signals, unknown, stream_table)
            if called in GROUP_TODAY:
                group, table = GROUP_TODAY[called], renames(GROUP_TODAY[called])
                objects[called] += 1
                leaves = False
                for k in node.keywords:
                    if k.arg is None:
                        counts['unread'] += 1
                        continue
                    leaves |= _count_setting(table, group, k.arg, counts, moved, unknown, called)
                    inner = _mapping(k.value, names) if (
                        k.arg in STREAM_PARAMS_TODAY or (called == 'Estimator' and k.arg == 'params')) else None
                    for key in inner or {}:
                        inner_table = table if called == 'Estimator' else stream_table
                        _count_setting(inner_table, group, key, counts, moved, unknown,
                                       f"{called}({k.arg}={{{key!r}: ...}})", can_move=False)
                divided[called] += leaves
            for k in node.keywords:
                if k.arg != 'sweep_grid':
                    continue
                for key in _mapping(k.value, names) or {}:
                    if key == 'run_id':
                        grid['are `run_id`, which becomes n_repeats'] += 1
                    elif key in SECOND_NAMES:
                        grid['are a second name of config.py, which goes'] += 1
                    elif len(by_name.get(key, ())) == 1:
                        final = next(iter(by_name[key]))
                        grid['get a new name' if final != key else 'keep their name'] += 1
                    elif key in by_name:
                        grid['are a name that two groups use for two settings'] += 1
                    else:
                        grid_unknown[key] += 1
    total = sum(objects.values())
    written = counts['keep their name'] + counts['get a new name'] + counts['go']
    print(f"group objects that the tests, the tutorials and the pages build: {total} "
          f"({', '.join(f'{name} {n}' for name, n in objects.most_common())}).")
    print(f"the {total - objects['Processing']} objects of the groups that stay write {written} settings "
          f"that the record lists: {counts['keep their name']} keep their "
          f"name, {counts['get a new name']} get a new name and {counts['go']} go. "
          f"{counts['move']} of them move to another place:")
    for path, n in moved.most_common():
        print(f"    {n:4d}  {path}")
    print(f"    an object of today is divided between two groups {sum(divided.values())} times "
          f"({', '.join(f'{name} {n}' for name, n in divided.most_common() if n)}).")
    print(f"    {counts['unread']} objects pass a **dict that the parser cannot read.")
    unread_signals = signals.pop('unread', 0)
    renamed = signals.pop('renamed', 0)
    print(f"the {objects['Processing']} `Processing` objects describe the signals of a call. The group goes, "
          f"and the {sum(signals.values())} settings that the parser reads in them are written in three places:")
    for text, n in signals.most_common():
        print(f"    {n:4d}  {text}")
    print(f"    {renamed} of the settings of a signal get a new name. {unread_signals} values are a dict or a "
          f"**dict that the parser cannot read. {two_windows} object writes two different windows for its "
          f"streams.")
    print(f"settings that the record does not list: {sum(unknown.values())}")
    for text, n in unknown.most_common(12):
        print(f"    {n:4d}  {text}")
    print(f"keys of a sweep_grid that the parser reads: {sum(grid.values()) + sum(grid_unknown.values())}")
    for text, n in grid.most_common():
        print(f"    {n:4d}  {text}")
    print(f"    {sum(grid_unknown.values()):4d}  are no setting of the record: "
          f"{', '.join(f'{key} {n}' for key, n in grid_unknown.most_common(14))}")


if __name__ == '__main__':
    test_examples()
    print()
    test_one_rule()
    print()
    translate_today()
    print()
    translate_settings()
