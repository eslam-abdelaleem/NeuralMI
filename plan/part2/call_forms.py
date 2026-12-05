"""The public calls at the end of Part 2, as signatures that Python checks.

This file is plan material. It is no part of the package and it trains nothing. It tests the form
of a call that the owner decided on 3 and 4 Dec 2026. Every quantity is a function of its own.
`mode` and the classes `Lag`, `Pairwise`, `Dimensionality` and `Precision` go. Every setting has
the name of `names.md`.

The file contains six things.

1. `RECORD` is `names_readings.jsonl`, the name of every setting today and after. The groups of
   this file take their settings from it, so the file contains no second list of names.
2. `OWN` lists, for each public function, the arguments that belong to that function alone.
   `CHECKS` and `SHARED` are the arguments that the functions have in common.
3. `refuse` writes the message for an argument that a function does not list. The message names
   the functions that take the argument. One rule writes every such message. A group refuses a
   setting that it does not have in the same way, and names the group that has it.
4. `check_form` tests how a group of settings or a step is written. A group is an object, as in
   `model=nmi.Model(...)`. A step that is off unless asked is `True` or an object. The owner
   agreed to this rule on 3 Dec 2026.
5. `EXAMPLES` are the full calls shown to the owner, with the names after the renaming. Each one
   must fit its signature and the settings of its groups. `REFUSED` are wrong calls. Each one
   must stop with a message that shows the right call.
6. `translate_today` reads every call of `nmi.run` and of the twelve named functions in the tests,
   the tutorials and the pages, writes it in the new form, and tests that form against the
   signatures. `translate_settings` reads every group object and every sweep grid of the same
   sources and counts what becomes of each setting. The rules of the two translations are the
   map for the session that rewrites the calls.

No detail of the form of a function is open. The fourteenth answer of the owner (4 Dec 2026)
decided `equalize_rows`, the pairs of a quantity that depends on the order of its two signals,
and the threshold of the warning about few permutations. The sixteenth answer (5 Dec 2026)
decided that the six tuning numbers of `dimensionality` are constants of its module, so the
function has eleven arguments of its own. The same answer added two settings of a spike stream,
`warn_window_start_spike_fraction_above` and `start_pad_fraction`. The owner has not confirmed
the two names, and example 10 uses them.
The settings of a stream are a dict as today, because the shape of `Processing` belongs to
point 2 of the README.

Run it from the root of the repository:

    python plan/part2/call_forms.py

Result on 5 Dec 2026, with the tests of step B-24 of Part 1 (commit 03bcacd):

    the 37 example calls fit their signatures, and the 18 wrong calls stop with a message
    calls of nmi.run read by the parser: 462. 411 fit a signature of the new form, 6 are refused
        by one and 45 could not be written.
    calls of the named functions: 165. 159 fit, 0 are refused and 6 could not be written.
    of the 570 calls that fit, 38 ask for the correction for the finite sample and 27 for the
        permutation test.
    the calls of today write `estimator` as a string 47 times and as an object 22 times. They
        write a dict in place of a group or a step 11 times. These 58 values change their
        spelling under the rule of `check_form`.
    the sources build 745 group objects with 2236 settings. 1206 settings keep their name, 1019
        get a new name and 11 go. 33 move to another group, and 30 objects of today are divided
        between two groups (28 of `Training` and 2 of `Output`).
    the sweep grids have 95 keys that the parser reads. 46 are `run_id`, which becomes
        `n_repeats`. 38 keep their name, 5 get a new name, 4 are a second name of `config.py`
        and 2 are no setting.

The six refused calls are tests that expect an error today: a missing `w_data`, a missing
`history_window`, two unknown arguments, and two requests of the permutation test with the
dimensionality analysis. The 51 calls that could not be written pass the mode as a variable (23),
keep the mode or the data in a dict or a list that the parser cannot read (23), build the config
of the mode elsewhere (4) or pass the config of another mode to test the warning (1). One limit
applies. Of the calls that fit, 73 pass more keywords in a dict that the parser cannot read, and
the test did not see those keywords.

`python plan/part2/call_forms.py --list` also prints each refused call with its place.
"""
import ast
import collections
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
# None when the setting goes) and the group that it moves to. A new setting has no name of today.
RECORD = [json.loads(line) for line in open(pathlib.Path(__file__).parent / 'names_readings.jsonl')
          if line.strip()]


def after(group: str) -> tuple:
    """The settings of a group after the renaming and the moves."""
    return tuple(r['final'] for r in RECORD if r['final'] and (r['moves_to'] or r['group']) == group)


def renames(*groups: str) -> dict:
    """For each setting that these groups have today: the group and the name after."""
    return {r['today']: (r['moves_to'] or r['group'], r['final'])
            for r in RECORD if r['today'] and r['group'] in groups}


STREAMS = {kind: f"x_params of a '{kind}' stream" for kind in ('continuous', 'spike', 'categorical')}

# ----------------------------------------------------------------------------------------------
# 1. The signatures
# ----------------------------------------------------------------------------------------------

# The arguments that belong to one function. A window, a lag and a list of pairs are written by
# name. A window or a lag may be a list, and the call then estimates every value of the list
# (step E-10: a list in an argument is a key of the grid).
# Decided on 4 Dec 2026 (fourteenth answer): for a quantity that depends on the order of its two
# signals, `pairwise=True` estimates each pair once, from the channel with the smaller index to
# the other one. `both_directions=True` adds the other half of the matrix. A list of pairs is
# estimated as it is written.
OWN = {
    # the quantities
    'mi':                           "x, y=None, *, lag=0, pairwise=False",
    'conditional_mi':               "x, y=None, *, given, lag=0, pairwise=False",
    'interaction_information':      "x, y, w, *",
    'transfer_entropy':             "x, y=None, *, history_window, future_window=1, "
                                    "both_directions=False, stride=1, lag=0, pairwise=False",
    'conditional_transfer_entropy': "x, y=None, *, given, history_window, future_window=1, "
                                    "both_directions=False, stride=1, lag=0, pairwise=False",
    'active_information_storage':   "x, *, history_window, future_window=1, stride=1",
    'predictive_information':       "x, *, history_window, future_window=None, stride=1",
    'cross_predictive_information': "x, y, *, history_window, future_window=None, stride=1",
    'instantaneous_exchange':       "x, y, *, history_window, stride=1",
    'directed_information_rate':    "x, y, *, history_window, stride=1",
    'mi_rate':                      "x, y, *, history_window, half_window_x, stride=1",
    'instantaneous_mi':             "x, y, *, stride=1",
    'block_mi':                     "x, y, *, window_size",
    'custom_quantity':              "data, spec, *, stride=1",
    # two measurements that are no MI value: a number of dimensions and a scale
    'dimensionality':               "x, y=None, *, embedding_dims='auto', n_restarts=4, "
                                    "plateau_fraction=0.95, reference_dim='auto', "
                                    "channel_split_method='random', n_channel_splits=None, "
                                    "temporal_lag=1, first_side_channels=None, "
                                    "confirm_steps=3, warn_restart_spread_above=0.1, "
                                    "warn_reference_held_out_shortfall_above=0.1",
    'coding_precision':             "x, y, *, corruption_levels, corrupted_signal='x', "
                                    "corruption_method='rounding', n_noise_draws=50, "
                                    "threshold_fraction=0.9",
}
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
SHARED = ("processing=None, preprocessing=None, model=None, training=None, evaluation=None, "
          "split=None, estimator=None, output=None, sweep_grid=None, equalize_rows=False, "
          "n_repeats=1, n_workers=1, warn_networks_above=100, seed=None, device=None, verbose=True, "
          "show_progress=True")

# How an argument is passed. Each kind of argument has one written form. The owner agreed to
# this rule on 3 Dec 2026 (README, "How a setting is passed").
#   what is measured      a plain value: the signals, `given`, a window, `lag`, `pairwise`
#   how it is estimated   an object of the group, as in model=nmi.Model(...). A group that is
#                         left out has its defaults. A string or a dict is not taken in its place.
#   a step that is off    True for its defaults, or an object of the step for other settings
#   the run               a plain value
GROUPS = {'processing': 'Processing', 'preprocessing': 'Preprocessing', 'model': 'Model',
          'training': 'Training', 'evaluation': 'Evaluation', 'split': 'Split',
          'estimator': 'Estimator', 'output': 'Output'}
STEPS = {'rigorous': 'Rigorous', 'permutation': 'Permutation'}


def _signature(name: str) -> inspect.Signature:
    own = OWN[name]
    star = '' if '*' in own else ', *'
    checks = '' if name in WITHOUT_CHECKS else f", {CHECKS}"
    return inspect.signature(eval(f"lambda {own}{star}{checks}, {SHARED}: None"))


SIGNATURES = {name: _signature(name) for name in OWN}

# The record and the signatures agree on every name.
_listed = {p for sig in SIGNATURES.values() for p in sig.parameters}
_recorded = set(after('a quantity function') + after('nmi.dimensionality') + after('nmi.precision'))
assert _recorded <= _listed, f"in the record and in no signature: {sorted(_recorded - _listed)}"
assert set(after('nmi.dimensionality')) <= set(SIGNATURES['dimensionality'].parameters)
assert set(after('nmi.precision')) <= set(SIGNATURES['coding_precision'].parameters)

# ----------------------------------------------------------------------------------------------
# 2. One rule for an argument that a function does not list
# ----------------------------------------------------------------------------------------------


def refuse(function: str, keyword: str) -> TypeError:
    """The error for `keyword` in a call of `function`. It names the functions that take it."""
    takers = [name for name, sig in SIGNATURES.items()
              if name != function and keyword in sig.parameters]
    others = [name for name in SIGNATURES if name != function]
    message = f"{function}() takes no `{keyword}`."
    sibling = f"conditional_{function}"
    if sibling in takers:
        message += f" nmi.{sibling}() is the same quantity with `{keyword}`."
    elif len(takers) > len(others) / 2:
        without = [name for name in others if name not in takers]
        message += " Every other function takes it" + (f" but {', '.join(without)}." if without else ".")
    elif takers:
        message += f" These functions take it: {', '.join(takers)}."
    else:
        message += " No function of the library takes it."
    return TypeError(message)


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


CALLS_TESTED = [0]


def call(function: str, *args, **kwargs) -> inspect.BoundArguments:
    """Test a call against the signature of `function`, as the package would at the end."""
    signature = SIGNATURES[function]
    CALLS_TESTED[0] += 1
    for keyword in kwargs:
        if keyword not in signature.parameters:
            raise refuse(function, keyword)
    bound = signature.bind(*args, **kwargs)        # Python refuses a missing argument by itself
    bound.apply_defaults()
    for keyword, value in kwargs.items():
        check_form(function, keyword, value)
    # The one rule between two arguments that the new form needs: the second signal may be left
    # out only when the call asks for every pair of channels of the first.
    values = bound.arguments
    if 'pairwise' in values and values['y'] is None and values['pairwise'] is False:
        raise TypeError(f"{function}() needs a second signal `y`. With one signal, pairwise=True "
                        f"estimates every pair of its channels.")
    return bound


def _elsewhere(setting: str, group: str) -> str:
    """Where a setting is, for the message about a setting that a group does not have."""
    homes = sorted({r['moves_to'] or r['group'] for r in RECORD if r['final'] == setting} - {group})
    homes = [h + '()' if h.startswith('nmi.') and h[4].isupper() else h for h in homes]
    return f" It is a setting of {' and of '.join(homes)}." if homes else ''


def _check_stream(group: str, name: str, params) -> None:
    """The keys of the settings of one stream, whatever its kind. The settings of a stream are a
    dict as today. The shape of `Processing` is a matter of point 2."""
    if not isinstance(params, dict):
        return
    allowed = sum((after(g) for g in STREAMS.values()), ())
    for key in params:
        if key not in allowed:
            raise TypeError(f"nmi.{group}({name}=...) has no setting `{key}`.")


def _group_class(group: str) -> type:
    """Stands for a group at the end: it takes the settings of the record, by their names after."""
    fields = after(f"nmi.{group}")

    def __init__(self, **settings):
        for name in settings:
            if name not in fields:
                raise TypeError(f"nmi.{group}() has no setting `{name}`." + _elsewhere(name, f"nmi.{group}"))
        for side in 'xyw':
            _check_stream(group, f"processor_params_{side}", settings.get(f"processor_params_{side}"))

    return type(group, (), {'__init__': __init__, 'fields': fields})


# The options of each estimator (reference/PARAMETERS.md, `Estimator`), by their names after.
# `tuba` and `nwj` exist as bounds today and become selectable in R-03. `gaussian` is added by
# A-10. That step also names its options and adds them here.
ESTIMATOR_OPTIONS = {'infonce': (), 'smile': ('clip',),
                     'ksg': ('n_neighbors', 'gaussianize', 'exclusion_window', 'warn_tied_fraction_above'),
                     'tuba': (), 'nwj': (), 'gaussian': ()}
assert {o for options in ESTIMATOR_OPTIONS.values() for o in options} | {'name'} == set(after('nmi.Estimator'))


class Estimator:
    """Stands for the group at the end: the name first, then the options of that estimator as
    keywords. Today the options are a dict, `Estimator(name='ksg', params={'k': 4})`."""

    def __init__(self, name='infonce', **options):
        if name not in ESTIMATOR_OPTIONS:
            raise TypeError(f"There is no estimator {name!r}. The estimators: "
                            f"{', '.join(ESTIMATOR_OPTIONS)}.")
        allowed = ESTIMATOR_OPTIONS[name]
        for option in options:
            if option not in allowed:
                has = f"Its options: {', '.join(allowed)}." if allowed else "It has no options."
                raise TypeError(f"The estimator {name!r} has no option `{option}`. {has}")


CLASSES = {group: _group_class(group) for group in list(GROUPS.values()) + list(STEPS.values())
           if group != 'Estimator'}
CLASSES['Estimator'] = Estimator


def _namespace() -> types.SimpleNamespace:
    """`nmi` as the examples see it: the functions and the groups at the end."""
    space = types.SimpleNamespace(**CLASSES)
    for name in OWN:
        setattr(space, name, (lambda name: lambda *a, **k: call(name, *a, **k))(name))
    return space


# ----------------------------------------------------------------------------------------------
# 3. The calls shown to the owner
# ----------------------------------------------------------------------------------------------

EXAMPLES = '''
# 1. One number, with everything that a careful analysis sets.
result = nmi.mi(
    spikes_ca1, spikes_ca3,
    processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.5}),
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
    lfp, running_speed,
    lag=range(-10, 11),
    processing=nmi.Processing(processor_x='continuous', processor_params_x={'window_size': 0.2}),
    permutation=nmi.Permutation(n_permutations=200),
    seed=0,
)

# 3. The same quantity between every pair of channels of one recording.
matrix = nmi.mi(
    spikes,
    pairwise=True,
    processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.5}),
    n_workers=8, seed=0,
)

# 4. Transfer entropy given a third signal, in both directions, for four history lengths,
#    each one corrected for the finite sample.
te = nmi.conditional_transfer_entropy(
    ca3, ca1, given=entorhinal,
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

# 6. Transfer entropy between every pair of neurons, at three delays.
network = nmi.transfer_entropy(
    spikes,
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
    spikes_a, spikes_b,
    corruption_levels=[0.001, 0.002, 0.005, 0.01, 0.02],
    processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.5}),
    seed=0,
)

# 8. Images on one side and spikes on the other. The network of the X side comes from torchvision
#    with its pretrained weights and stays frozen. The MLP of the Y side is trained.
result = nmi.mi(
    images, spikes,
    model=nmi.Model(encoder='resnet18', use_pretrained_weights=True, freeze_encoder=True,
                    encoder_y='mlp'),
    preprocessing=nmi.Preprocessing(channel_transform='std'),
    seed=0,
)

# 9. Two continuous streams on two clocks. A window contains recorded samples only. The speed asks
#    for a line across a single missing frame (point 2 of README.md, the tenth answer).
result = nmi.mi(
    lfp, running_speed,
    processing=nmi.Processing(
        processor_x='continuous', timestamps_x=t_lfp, processor_params_x={'window_size': 0.5},
        processor_y='continuous', timestamps_y=t_speed,
        processor_params_y={'window_size': 0.5, 'interpolation_method': 'linear', 'gap_factor': 2.5}),
    seed=0,
)

# 10. Spike times with many spikes exactly at the start of a window (the sixteenth answer,
#     5 Dec 2026). The default call stores such a spike as 0.0 and warns. The pad stores every
#     spike 5% of a window later. -1 in the empty slots is the other option.
result = nmi.mi(
    spikes_a, spikes_b,
    processing=nmi.Processing(processor_x='spike',
                              processor_params_x={'window_size': 0.01, 'start_pad_fraction': 0.05}),
    seed=0,
)
result = nmi.mi(
    spikes_a, spikes_b,
    processing=nmi.Processing(processor_x='spike',
                              processor_params_x={'window_size': 0.01, 'padding_value': -1.0}),
    seed=0,
)

# The short calls.
nmi.mi(x, y)
nmi.conditional_mi(x, y, given=w)
nmi.interaction_information(x, y, w)
nmi.transfer_entropy(x, y, history_window=5)
nmi.predictive_information(x, history_window=5)
nmi.mi_rate(x, y, history_window=5, half_window_x=2)
nmi.mi(x, y, lag=3)
nmi.mi(x, y, pairwise=[(0, 1), (2, 5)])
nmi.mi(x, y, sweep_grid={'lag': range(-10, 11)})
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
    # an argument that the function does not take
    "nmi.mi(x, y, given=w)",
    "nmi.transfer_entropy(x, y, history_window=5, given=w)",
    "nmi.active_information_storage(x, history_window=5, lag=3)",
    "nmi.dimensionality(x, y, rigorous=True)",
    "nmi.dimensionality(x, grid_reach_factor=3.0)",
    "nmi.coding_precision(x, y, corruption_levels=[0.01], permutation=True)",
    "nmi.mi(x, y, mode='lag')",
    "nmi.mi(x)",
    "nmi.transfer_entropy(x, y)",
    # a group or a step that is not written in its one form
    "nmi.mi(x, y, estimator='smile')",
    "nmi.mi(x, y, model={'embedding_dim': 16})",
    "nmi.mi(x, y, training=True)",
    "nmi.mi(x, y, rigorous={'confidence_level': 0.95})",
    # a setting that the group does not have
    "nmi.mi(x, y, estimator=nmi.Estimator('smile', n_neighbors=4))",
    "nmi.mi(x, y, training=nmi.Training(warn_ceiling_fraction_above=0.9))",
    "nmi.mi(x, y, training=nmi.Training(save_best_model_path='best.pt'))",
    "nmi.mi(x, y, model=nmi.Model(backbone='resnet18'))",
    "nmi.mi(x, y, processing=nmi.Processing(processor_x='spike', processor_params_x={'bin_width': 0.01}))",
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
FUNCTION_AFTER = {'offset_quantity': 'custom_quantity'}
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


def _sources():
    for path in sorted(glob.glob('tests/**/*.py', recursive=True)):
        yield path, open(path).read()
    for notebook in sorted(glob.glob('tutorials/*.ipynb')):
        for i, cell in enumerate(json.load(open(notebook))['cells']):
            if cell['cell_type'] == 'code':
                lines = ''.join(cell['source']).splitlines(True)
                yield f"{notebook} cell {i}", ''.join(
                    line for line in lines if not line.lstrip().startswith(('%', '!')))
    pages = glob.glob('reference/*.md') + glob.glob('docs/**/*.md', recursive=True) + ['README.md']
    for page in sorted(pages):
        blocks = re.findall(r"```python\n(.*?)```", open(page).read(), flags=re.S)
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
    return function, positional, new, notes


def _translate_named(name: str, node: ast.Call, names):
    """One call of a named function of today in the new form."""
    if any(isinstance(a, ast.Starred) for a in node.args):
        return None, None, None, ['the data are a *list']
    keywords, unread = _keywords(node, names)
    notes = ['part of the call is a **dict that the parser cannot read'] if unread else []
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
        else:
            new.add(RENAMED.get(argument, argument))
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
    print("what stayed open in a call that was written:")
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

GROUP_TODAY = {group: f"nmi.{group}" for group in ('Model', 'Training', 'Split', 'Output', 'Processing',
                                                   'Preprocessing', 'Rigorous', 'Estimator')}
STREAM_PARAMS_TODAY = ('x_params', 'y_params', 'w_params')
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
    group_after, final = table[name]
    if final is None:
        counts['go'] += 1
        return False
    counts['get a new name' if final != name else 'keep their name'] += 1
    if can_move and group_after != group:
        counts['move'] += 1
        moved[f"{group} to {group_after}"] += 1
        return True
    return False


def translate_settings() -> None:
    counts, moved, unknown = collections.Counter(), collections.Counter(), collections.Counter()
    objects, divided = collections.Counter(), collections.Counter()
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
    print(f"they write {written} settings that the record lists: {counts['keep their name']} keep their "
          f"name, {counts['get a new name']} get a new name and {counts['go']} go. "
          f"{counts['move']} of them move to another group:")
    for path, n in moved.most_common():
        print(f"    {n:4d}  {path}")
    print(f"    an object of today is divided between two groups {sum(divided.values())} times "
          f"({', '.join(f'{name} {n}' for name, n in divided.most_common() if n)}).")
    print(f"    {counts['unread']} objects pass a **dict that the parser cannot read.")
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
    translate_today()
    print()
    translate_settings()
