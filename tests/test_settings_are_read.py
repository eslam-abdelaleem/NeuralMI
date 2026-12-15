"""Every declared setting is read by the engine.

A setting is read when the engine looks it up by name (a subscript load,
``.get``, ``.pop``, ``.setdefault``, an ``in`` test or the schema's accessors
``setting`` and ``default_of``), takes it as a named
parameter of one of its functions, or uses it inside ``engine.run`` or
``resolve_call()`` for anything other than copying it into the settings. The modules that only declare
or validate settings do not count. A setting that is accepted and then ignored
fails, whether it is declared in ``defaults.py`` or only in a config class.
"""
import ast
import dataclasses
import inspect
import pathlib

import pytest

import neural_mi
from neural_mi import config
from neural_mi.analysis.analyses import ANALYSES
from neural_mi.defaults import BASE_PARAMS_SCHEMA, PROCESSOR_PARAMS_SCHEMA

DECLARED = {'defaults.py', 'config.py', 'validation.py'}
ROUTING = {'run', 'resolve_call'}


def _copies_a_setting(node):
    """``settings['k'] = k``."""
    return (isinstance(node, ast.Assign) and all(isinstance(t, ast.Subscript) for t in node.targets)
            and isinstance(node.value, ast.Name))


def _uses_in(function):
    """The names ``function`` loads outside the lines that only copy settings."""
    used = set()

    def visit(node):
        if _copies_a_setting(node):
            return
        if (isinstance(node, ast.If) and not node.orelse
                and all(_copies_a_setting(s) for s in node.body)):
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            used.add(node.id)
        for child in ast.iter_child_nodes(node):
            visit(child)

    for statement in function.body:
        visit(statement)
    return used


def _engine_reads():
    read = set()
    root = pathlib.Path(neural_mi.__file__).parent
    for path in root.rglob('*.py'):
        if path.name in DECLARED:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
                    and isinstance(node.slice, ast.Constant)):
                read.add(node.slice.value)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr in ('get', 'pop', 'setdefault') and node.args
                  and isinstance(node.args[0], ast.Constant)):
                read.add(node.args[0].value)
            elif (isinstance(node, ast.Compare) and isinstance(node.left, ast.Constant)
                  and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops)):
                read.add(node.left.value)
            elif (isinstance(node, ast.Call) and getattr(node.func, 'id', None) in ('setting', 'default_of')
                  and node.args and isinstance(node.args[-1], ast.Constant)):
                # The schema's accessors (defaults.setting and defaults.default_of).
                read.add(node.args[-1].value)
            elif isinstance(node, ast.FunctionDef):
                params = {a.arg for a in node.args.args + node.args.kwonlyargs}
                if path.name == 'engine.py' and node.name in ROUTING:
                    read |= params & _uses_in(node)
                else:
                    read |= params
    return read


READ = _engine_reads()


class _Marker:
    def __repr__(self):
        return 'MARKER'


def _config_settings():
    """(class, field, key) for every key under which the settings() of a config class give a field."""
    out = []
    for name, cls in inspect.getmembers(config, inspect.isclass):
        if not dataclasses.is_dataclass(cls) or cls.__module__ != config.__name__:
            continue
        marks = {f.name: _Marker() for f in dataclasses.fields(cls)}
        obj = cls(**marks)
        # A record of a signal gives its data, its clock and its channel names to the engine directly
        # (engine._described_signals, test_a_record_gives_its_data_its_clock_and_its_names_to_the_engine).
        if hasattr(cls, 'kind'):
            marks = {field: mark for field, mark in marks.items()
                     if field not in ('data', 'timestamps', 'channel_names')}
        lowered = {}
        for key, value in obj.settings().items():
            for field, mark in marks.items():
                if value is mark:
                    lowered.setdefault(field, set()).add(key)
        for field in marks:
            for key in sorted(lowered.get(field, {None})):
                out.append((name, field, key))
    return out


SETTINGS = ([('base', k) for k in BASE_PARAMS_SCHEMA]
            + [(f'analysis {name}', k) for name, spec in ANALYSES.items() for k in spec.settings]
            + [(f'processor {p}', k) for p, schema in PROCESSOR_PARAMS_SCHEMA.items()
               for k in schema])
CONFIG_SETTINGS = _config_settings()


def test_a_record_gives_its_data_its_clock_and_its_names_to_the_engine():
    import neural_mi.data.plan as plan
    import neural_mi.engine as engine
    read = inspect.getsource(plan.signal_entry)
    assert 'signal.data' in read and "'timestamps'" in read
    assert '.channel_names' in inspect.getsource(engine._described_signals)


@pytest.mark.parametrize('where, key', SETTINGS, ids=[f'{w}:{k}' for w, k in SETTINGS])
def test_every_declared_setting_is_read(where, key):
    assert key in READ, (
        f"The {where} setting '{key}' is declared but nothing in the engine reads it. "
        f"Wire it up or remove it from defaults.py, its config class and PARAMETERS.md."
    )


@pytest.mark.parametrize('cls, field, key', CONFIG_SETTINGS,
                         ids=[f'{c}.{f}' for c, f, _ in CONFIG_SETTINGS])
def test_every_config_field_reaches_the_engine(cls, field, key):
    assert key is not None, f"{cls}.{field} is dropped by {cls}.settings()."
    assert key in READ, (
        f"{cls}.{field} becomes '{key}', and nothing in the engine reads it. Wire it up "
        f"or remove the field and its row in PARAMETERS.md."
    )


# ---------------------------------------------------------------------------
# Settings that a review found accepted but not honoured
# ---------------------------------------------------------------------------

def _pair(n=300, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2)).astype(np.float32)
    return x, (x + rng.standard_normal((n, 2))).astype(np.float32)


def test_a_setting_of_an_analysis_below_its_minimum_is_refused():
    x, y = _pair()
    with pytest.raises(ValueError, match=r"dimensionality\(confirm_steps=...\) must be a whole number of at least 1. It "
                                         r"is 0."):
        neural_mi.dimensionality(x, y, confirm_steps=0, show_progress=False)


def test_a_grid_over_a_data_check_setting_is_refused():
    x, y = _pair()
    for key in ('warn_scale_factor_above', 'warn_rows_below'):
        with pytest.raises(ValueError, match=f"'{key}' sets the data check"):
            neural_mi.mi(x, y, sweep_grid={key: [5, 50]}, show_progress=False)


def test_a_data_check_setting_is_validated_where_it_is_first_read():
    x, y = _pair()
    with pytest.raises(ValueError, match=r"nmi.Preprocessing\(warn_scale_factor_above=...\) must be a number of at least "
                                         r"1.0. It is 0.5."):
        neural_mi.mi(x, y, window_size=1, preprocessing=neural_mi.Preprocessing(warn_scale_factor_above=0.5), show_progress=False)
    with pytest.raises(TypeError, match=r"nmi.Preprocessing\(check_rows_at_once=...\) must be a whole number of at least 1. "
                                        r"It is 2.5."):
        neural_mi.mi(x, y, preprocessing=neural_mi.Preprocessing(check_rows_at_once=2.5), show_progress=False)


def test_ksg_keeps_the_data_check_settings():
    """With estimator='ksg' nothing is trained, yet the data check still reads warn_rows_below."""
    import warnings
    x, y = _pair()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        neural_mi.mi(x, y, estimator=neural_mi.Estimator('ksg'), show_progress=False,
                     evaluation=neural_mi.Evaluation(warn_rows_below=10 ** 6))
    messages = [str(w.message) for w in caught]
    assert any('fewer than Evaluation(warn_rows_below=1000000)' in m for m in messages)
    assert not any("warn_rows_below (estimator='ksg'" in m for m in messages)
