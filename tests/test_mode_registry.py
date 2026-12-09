# tests/test_mode_registry.py
"""Each mode is declared once, in analysis/modes.py (MODES), and everything else agrees with it.

USING.md's table of what each analysis accepts is checked against ANALYSES,
run() takes one config per mode that has one, and the engine tests what a mode can
do by asking its declaration, not by listing modes by name.
The contract test (tests/test_contract.py) checks each producer against the
axis its mode declares.
"""
import ast
import dataclasses
import inspect
import pathlib
import re

import pytest

import neural_mi as nmi
from neural_mi.analysis.modes import ANALYSES, MODES, Mode, refusal

ROOT = pathlib.Path(__file__).resolve().parents[1]


_COLUMNS = ('several_terms', 'grid', 'repeats', 'rigorous', 'permutation', 'embeddings', 'without_y', 'custom_split')


def _table():
    """USING.md's rows of what each analysis accepts: {analysis: [modes, cells...]}."""
    text = (ROOT / 'reference' / 'USING.md').read_text()
    lines = text[text.index('### What each analysis accepts'):].splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('| analysis'))
    rows = {}
    for line in lines[start + 2:]:
        if not line.startswith('|'):
            break
        cells = [c.strip() for c in line.strip('|').split('|')]
        rows[cells[0]] = cells[1:]
    return rows


def _cell(value):
    return 'yes' if value is True else f'refused: {value}'


def _asked_by(name, mode):
    """How a call asks for the procedure of a mode: its function, its argument or the mode."""
    if mode.function is not None:
        return f'the function `{mode.function}()`'
    if mode.argument is not None:
        return f'the argument `{mode.argument}`'
    return f'`{name}`'


def test_usings_table_of_what_each_analysis_accepts_is_the_table():
    assert _table() == {
        name: [', '.join(_asked_by(m, mode) for m, mode in MODES.items() if mode.analysis == name)]
        + [_cell(getattr(accepts, column)) for column in _COLUMNS]
        for name, accepts in ANALYSES.items()}


@pytest.mark.parametrize('mode, request_, reason', [
    ('dimensionality', 'several_terms', 'it reads the embeddings of one critic'),
    ('precision', 'several_terms', 'it evaluates one frozen critic'),
    ('dimensionality', 'rigorous', 'no ladder is defined for its curve'),
    ('precision', 'rigorous', 'no ladder is defined for its curve'),
    ('dimensionality', 'permutation', 'its curve has no null distribution'),
    ('precision', 'permutation', 'its curve has no null distribution'),
    ('precision', 'embeddings', 'it trains one baseline network and reports how its MI degrades'),
    ('precision', 'repeats', 'it trains one baseline network for each configuration'),
    ('dimensionality', 'repeats', 'its restarts are its repeats'),
    ('estimate', 'without_y', 'it estimates the dependence between X and Y'),
])
def test_every_refused_cell_gives_its_reason(mode, request_, reason):
    assert refusal(mode, request_).startswith(reason)


@pytest.mark.parametrize('context, request_, reason', [
    ({'several_terms': True}, 'embeddings', 'every repeat trains one network per term of the quantity'),
    ({'rigorous': True}, 'embeddings', 'every repeat trains a network on each chunk of the gamma ladder'),
    ({'rigorous': True}, 'custom_split', 'it trains on chunks of the data with the rigorous correction'),
])
def test_a_quantity_of_several_terms_and_the_correction_refuse_in_every_analysis(context, request_, reason):
    """In every analysis that accepts the request itself."""
    for mode in ('estimate', 'pairwise'):
        if refusal(mode, request_) is None:
            assert refusal(mode, request_, **context).startswith(reason), mode


@pytest.mark.parametrize('name', [name for name, mode in MODES.items() if mode.function is not None])
def test_the_function_of_a_procedure_takes_its_settings_with_their_defaults(name):
    """The arguments of dimensionality() and coding_precision() are the settings of their procedure, declared in
    MODES, with the defaults of the declaration. A required setting is a required argument."""
    mode = MODES[name]
    parameters = inspect.signature(getattr(nmi, mode.function)).parameters
    declared = {key: entry for key, entry in mode.settings.items() if key != 'n_workers'}
    assert set(declared) <= set(parameters), name
    for key, entry in declared.items():
        expected = inspect.Parameter.empty if entry.get('required') else entry.get('default')
        assert parameters[key].default == expected, (name, key)


def test_run_takes_no_mode_that_an_argument_or_a_function_asks_for():
    for name, mode in MODES.items():
        if mode.argument is not None or mode.function is not None:
            with pytest.raises(ValueError, match=f"Unknown mode: '{name}'"):
                nmi.run([[1.0]], [[1.0]], mode=name)


@pytest.mark.parametrize('name', list(MODES))
def test_every_declaration_is_complete(name):
    mode = MODES[name]
    assert isinstance(mode, Mode) and callable(mode.produce)
    if mode.reads_embeddings:
        assert mode.critic is not None, name


def _names_a_mode(node) -> bool:
    """A literal mode name, or a literal list of them."""
    if isinstance(node, ast.Constant):
        return node.value in MODES
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_names_a_mode(e) for e in node.elts)
    return False


def test_no_module_branches_on_a_modes_name():
    """Nothing in the package compares a mode with a mode's name, and no module keeps a table keyed by
    mode names outside the registry: each such fact is a field of the mode's declaration."""
    found = []
    for path in sorted((ROOT / 'neural_mi').rglob('*.py')):
        tree = ast.parse(path.read_text())
        where = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                sides = [node.left, *node.comparators]
                named = [s for s in sides if isinstance(s, (ast.Name, ast.Attribute))
                         and (s.id if isinstance(s, ast.Name) else s.attr) == 'mode']
                if named and any(_names_a_mode(s) for s in sides):
                    found.append(f"{where}:{node.lineno}")
        if where == 'neural_mi/analysis/modes.py':
            continue
        for node in tree.body:
            keys = [k for k in node.value.keys if k is not None] if (
                isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)) else []
            if len(keys) > 1 and all(_names_a_mode(k) for k in keys):
                found.append(f"{where}:{node.lineno} (a table keyed by mode names)")
    assert not found, f"branches on a mode's name: {found}"


def test_every_field_is_read_somewhere():
    """A declared fact that nothing reads would be a second, idle copy of the truth."""
    source = '\n'.join(path.read_text() for path in (ROOT / 'neural_mi').rglob('*.py'))
    for field in dataclasses.fields(Mode):
        if field.name == 'produce':
            continue
        assert re.search(rf'\.{field.name}\b', source), field.name


def test_every_name_of_a_figure_a_summary_and_an_overlay_has_its_function():
    """A mode names its figure, its summary and its overlay. The tables of the figures and of the summaries hold
    a function under each name. The view that a result of the mode carries gives the same names. With the
    rigorous correction a single estimate draws its ladder. A mode with an axis keeps its figure."""
    from neural_mi.analysis.modes import view_of
    from neural_mi.results import SUMMARIES
    from neural_mi.visualize.figures import FIGURES, OVERLAYS
    for name, mode in MODES.items():
        assert mode.figure in FIGURES, name
        assert mode.summary is None or mode.summary in SUMMARIES, name
        assert mode.overlay is None or mode.overlay in OVERLAYS, name
        view = view_of(name)
        assert (view['figure'], view['summary'], view['overlay']) == (mode.figure, mode.summary, mode.overlay)
        assert view['axis'] == list(mode.axis), name
    assert view_of('estimate', rigorous=True)['figure'] == 'extrapolation'
    assert view_of('pairwise', rigorous=True)['figure'] == 'matrix'


def test_the_registry_imports_neither_the_results_nor_the_figures():
    """modes.py names the figures and the summaries, so the analysis package imports nothing that draws or
    prints a result."""
    tree = ast.parse((ROOT / 'neural_mi' / 'analysis' / 'modes.py').read_text())
    imported = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert not [m for m in imported if m and (m == 'neural_mi.results' or m.startswith('neural_mi.visualize'))]
