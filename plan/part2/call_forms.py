"""The public calls at the end of Part 2, as signatures that Python checks.

This file is plan material. It is no part of the package and it trains nothing. It tests one
answer to a question of 3 Dec 2026. The question is whether the library can drop `mode` and the
classes `Lag`, `Pairwise`, `Dimensionality` and `Precision`, once every quantity is a function of
its own.

The file contains five things.

1. `OWN` lists, for each public function, the arguments that belong to that function alone.
   `CHECKS` and `SHARED` are the arguments that the functions have in common.
2. `refuse` writes the message for an argument that a function does not list. The message names
   the functions that take the argument. One rule writes every such message.
3. `check_form` tests how a group of settings or a step is written. A group is an object, as in
   `model=nmi.Model(...)`. A step that is off unless asked is `True` or an object. The owner
   agreed to this rule on 3 Dec 2026.
4. `EXAMPLES` are the full calls shown to the owner. Each one must fit its signature.
   `REFUSED` are wrong calls. Each one must stop with a message that shows the right call.
5. `translate_today` reads every call of `nmi.run` and of the twelve named functions in the tests,
   the tutorials and the pages, writes it in the new form, and tests that form against the
   signatures. The rules of the translation are the map for the session that rewrites the calls.
   It also counts how each call of today writes a group or a step.

The arguments have the names of today, with one exception. `bidirectional` of transfer entropy
is `both_directions`, by the owner's answer of 3 Dec 2026. `names.md` lists the other new names.
They enter this file once the general rules of the names are settled.

Run it from the root of the repository:

    python plan/part2/call_forms.py

Result on 3 Dec 2026 (commit bcdb1c8):

    the 24 example calls fit their signatures, and the 13 wrong calls stop with a message
    calls of nmi.run read by the parser: 457. 406 fit a signature of the new form, 6 are refused
        by one and 45 could not be written.
    calls of the named functions: 165. 159 fit, 0 are refused and 6 could not be written.
    of the 565 calls that fit, 38 ask for the correction for the finite sample and 27 for the
        permutation test.
    the calls of today write `estimator` as a string 47 times and as an object 22 times. They
        write a dict in place of a group or a step 11 times. These 58 values change their
        spelling under the rule of `check_form`.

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
import re
import sys
import types

import neural_mi

# ----------------------------------------------------------------------------------------------
# 1. The signatures
# ----------------------------------------------------------------------------------------------

# The arguments that belong to one function. A window, a lag and a list of pairs are written by
# name. A window or a lag may be a list, and the call then estimates every value of the list
# (step E-10: a list in an argument is a key of the grid).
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
    'mi_rate':                      "x, y, *, history_window, half_width, stride=1",
    'instantaneous_mi':             "x, y, *, stride=1",
    'block_mi':                     "x, y, *, window_size",
    'offset_quantity':              "data, spec, *, stride=1",
    # two measurements that are no MI value: a number of dimensions and a scale
    'dimensionality':               "x, y=None, *, embedding_dims=None, n_restarts=4, "
                                    "saturation_ratio=0.95, reference_dim=None, "
                                    "split_method='random', n_splits=None, lag=1, "
                                    "channel_indices_x=None, ceiling_mi_fraction=0.85, "
                                    "grid_reach=2.0, grid_small=10, grid_medium=20, grid_points=10, "
                                    "reference_fill=0.75, refit_reach=4.0, confirm_steps=3, "
                                    "restart_spread=0.1, held_out_gap=0.1",
    'precision':                    "x, y, *, tau_grid, corrupt_target='x', "
                                    "corruption_method='rounding', n_noise_samples=50, "
                                    "threshold_ratio=0.9",
}

# The two checks of an estimate. Every quantity takes them. `True` asks for the defaults, and an
# object sets the details: `nmi.Rigorous(...)` or `nmi.Permutation(...)`.
CHECKS = "rigorous=False, permutation=False"
# The table of step E-08 refuses both checks for these two functions, so they do not list them.
WITHOUT_CHECKS = ('dimensionality', 'precision')

# The groups of settings and the settings of the run. Every function takes them.
SHARED = ("processing=None, preprocessing=None, model=None, training=None, split=None, "
          "estimator=None, output=None, sweep_grid=None, "
          "n_workers=1, seed=None, device=None, verbose=True, show_progress=True")

# How an argument is passed. Each kind of argument has one written form. The owner agreed to
# this rule on 3 Dec 2026 (README, "How a setting is passed").
#   what is measured      a plain value: the signals, `given`, a window, `lag`, `pairwise`
#   how it is estimated   an object of the group, as in model=nmi.Model(...). A group that is
#                         left out has its defaults. A string or a dict is not taken in its place.
#   a step that is off    True for its defaults, or an object of the step for other settings
#   the run               a plain value
GROUPS = {'processing': 'Processing', 'preprocessing': 'Preprocessing', 'model': 'Model',
          'training': 'Training', 'split': 'Split', 'estimator': 'Estimator', 'output': 'Output'}
STEPS = {'rigorous': 'Rigorous', 'permutation': 'Permutation'}


def _signature(name: str) -> inspect.Signature:
    own = OWN[name]
    star = '' if '*' in own else ', *'
    checks = '' if name in WITHOUT_CHECKS else f", {CHECKS}"
    return inspect.signature(eval(f"lambda {own}{star}{checks}, {SHARED}: None"))


SIGNATURES = {name: _signature(name) for name in OWN}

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


class Permutation:
    """Stands for the config of step A-04."""

    def __init__(self, n_permutations=None, shuffle=None, min_shift=None, min_permutations=None):
        pass


# The options of each estimator today (reference/PARAMETERS.md, `Estimator`).
ESTIMATOR_OPTIONS = {'infonce': (), 'smile': ('clip',),
                     'ksg': ('k', 'gaussianize', 'exclude', 'max_tied_share')}


class Estimator:
    """Stands for the group at the end: the name first, then the options of that estimator as
    keywords. Today the options are a dict, `Estimator(name='smile', params={'clip': 5.0})`."""

    def __init__(self, name='infonce', **options):
        if name not in ESTIMATOR_OPTIONS:
            raise TypeError(f"There is no estimator {name!r}. The estimators: "
                            f"{', '.join(ESTIMATOR_OPTIONS)}.")
        allowed = ESTIMATOR_OPTIONS[name]
        for option in options:
            if option not in allowed:
                has = f"Its options: {', '.join(allowed)}." if allowed else "It has no options."
                raise TypeError(f"The estimator {name!r} has no option `{option}`. {has}")


def _namespace() -> types.SimpleNamespace:
    """`nmi` as the examples see it: the new functions, and the groups of settings of today."""
    space = types.SimpleNamespace(Permutation=Permutation, Estimator=Estimator)
    for group in ('Model', 'Training', 'Split', 'Output', 'Processing', 'Preprocessing', 'Rigorous'):
        setattr(space, group, getattr(neural_mi, group))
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
    processing=nmi.Processing(x='spike', x_params={'window_size': 0.5}),
    model=nmi.Model(embedding_dim=16, hidden_dim=128),
    training=nmi.Training(n_epochs=200, batch_size=256, patience=20),
    split=nmi.Split(mode='blocked'),
    estimator=nmi.Estimator('smile', clip=5.0),
    rigorous=True,
    permutation=True,
    n_workers=4, seed=0,
)

# 2. The same quantity at 21 lags. A list in an argument is a sweep.
curve = nmi.mi(
    lfp, running_speed,
    lag=range(-10, 11),
    processing=nmi.Processing(x='continuous', x_params={'window_size': 0.2}),
    permutation=nmi.Permutation(n_permutations=200),
    seed=0,
)

# 3. The same quantity between every pair of channels of one recording.
matrix = nmi.mi(
    spikes,
    pairwise=True,
    processing=nmi.Processing(x='spike', x_params={'window_size': 0.5}),
    n_workers=8, seed=0,
)

# 4. Transfer entropy given a third signal, in both directions, for four history lengths,
#    each one corrected for the finite sample.
te = nmi.conditional_transfer_entropy(
    ca3, ca1, given=entorhinal,
    history_window=[1, 2, 5, 10],
    both_directions=True,
    rigorous=nmi.Rigorous(gamma_range=range(1, 7)),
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
dims = nmi.dimensionality(population_a, population_b, n_restarts=4, saturation_ratio=0.95, seed=0)
dims = nmi.dimensionality(population, split_method='random', n_splits=5, seed=0)
scale = nmi.precision(
    spikes_a, spikes_b,
    tau_grid=[0.001, 0.002, 0.005, 0.01, 0.02],
    processing=nmi.Processing(x='spike', x_params={'window_size': 0.5}),
    seed=0,
)

# The short calls.
nmi.mi(x, y)
nmi.conditional_mi(x, y, given=w)
nmi.interaction_information(x, y, w)
nmi.transfer_entropy(x, y, history_window=5)
nmi.predictive_information(x, history_window=5)
nmi.mi_rate(x, y, history_window=5, half_width=2)
nmi.mi(x, y, lag=3)
nmi.mi(x, y, pairwise=[(0, 1), (2, 5)])
nmi.mi(x, y, sweep_grid={'lag': range(-10, 11)})

# A step is switched on with True, or written as an object when a setting differs from its default.
nmi.mi(x, y, rigorous=True)
nmi.mi(x, y, rigorous=nmi.Rigorous(confidence_level=0.95))
nmi.mi(x, y, permutation=True)
nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=200))
# A group is always an object. A group that is left out has its defaults.
nmi.mi(x, y, estimator=nmi.Estimator('ksg', k=4))
nmi.mi(x, y, model=nmi.Model(embedding_dim=16))
'''

REFUSED = [
    # an argument that the function does not take
    "nmi.mi(x, y, given=w)",
    "nmi.transfer_entropy(x, y, history_window=5, given=w)",
    "nmi.active_information_storage(x, history_window=5, lag=3)",
    "nmi.dimensionality(x, y, rigorous=True)",
    "nmi.precision(x, y, tau_grid=[0.01], permutation=True)",
    "nmi.mi(x, y, mode='lag')",
    "nmi.mi(x)",
    "nmi.transfer_entropy(x, y)",
    # a group or a step that is not written in its one form
    "nmi.mi(x, y, estimator='smile')",
    "nmi.mi(x, y, model={'embedding_dim': 16})",
    "nmi.mi(x, y, training=True)",
    "nmi.mi(x, y, rigorous={'confidence_level': 0.95})",
    "nmi.mi(x, y, estimator=nmi.Estimator('smile', k=4))",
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
    'dimensionality': 'dimensionality', 'precision': 'precision',
}
MODE_CONFIGS = ('rigorous', 'precision', 'lag', 'transfer', 'dimensionality', 'conditional',
                'interaction', 'pairwise')
FIT_FIELDS = ('gamma_range', 'curvature_t_threshold', 'min_gamma_points', 'confidence_level',
              'residual_threshold', 'leverage_threshold', 'left_out_share', 'temporal_chunking')
PERMUTATION_TODAY = ('permutation_test', 'n_permutations', 'permutation_shuffle',
                     'permutation_min_shift', 'min_permutations')
# An argument of today and its name at the end.
RENAMED = {'x_data': 'x', 'y_data': 'y', 'k': 'history_window', 'h': 'history_window',
           'future_k': 'future_window', 'prediction_horizon': 'future_window',
           'lag_range': 'lag', 'pairs': 'pairwise', 'bidirectional': 'both_directions'}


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
                elif field == 'equalize_n':
                    notes.append('equalize_n has no place yet')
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
    function, positional, new = name, 0, set()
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


if __name__ == '__main__':
    test_examples()
    print()
    translate_today()
