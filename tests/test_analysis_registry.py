# tests/test_analysis_registry.py
"""Each analysis is declared once, in analysis/analyses.py (ANALYSES), and everything else agrees with it.

USING.md's table of what each analysis accepts is checked against ANALYSES, and the engine tests what an analysis
can do by asking its declaration, not by listing the analyses by name. The contract test (tests/test_contract.py)
checks each producer against the axis that its analysis declares.
"""
import ast
import dataclasses
import inspect
import pathlib
import re

import pytest

import neural_mi as nmi
from neural_mi.analysis.analyses import ANALYSES, Analysis, refusal
from neural_mi.analysis.pairwise import pair_keys
from neural_mi.analysis.quantity import QUANTITIES

ROOT = pathlib.Path(__file__).resolve().parents[1]


_COLUMNS = ('several_terms', 'repeats', 'rigorous', 'permutation', 'embeddings')


def _table():
    """USING.md's rows of what each analysis accepts: {analysis: [what asks for it, cells...]}."""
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


def _asked_by(spec):
    """How a call asks for an analysis: its function, its argument, or every function of a quantity."""
    if spec.function is not None:
        return f'the function `{spec.function}()`'
    if spec.argument is not None:
        return f'the argument `{spec.argument}`'
    return 'every function of a quantity'


def test_usings_table_of_what_each_analysis_accepts_is_the_table():
    assert _table() == {name: [_asked_by(spec)] + [_cell(getattr(spec, column)) for column in _COLUMNS]
                        for name, spec in ANALYSES.items()}


@pytest.mark.parametrize('analysis, request_, reason', [
    ('dimensionality', 'several_terms', 'it reads the embeddings of one critic'),
    ('coding_precision', 'several_terms', 'it evaluates one frozen critic'),
    ('dimensionality', 'rigorous', 'no ladder is defined for its curve'),
    ('coding_precision', 'rigorous', 'no ladder is defined for its curve'),
    ('dimensionality', 'permutation', 'its curve has no null distribution'),
    ('coding_precision', 'permutation', 'its curve has no null distribution'),
    ('coding_precision', 'embeddings', 'it trains one baseline network and reports how its MI degrades'),
    ('coding_precision', 'repeats', 'it trains one baseline network for each configuration'),
    ('dimensionality', 'repeats', 'its restarts are its repeats'),
])
def test_every_refused_cell_gives_its_reason(analysis, request_, reason):
    assert refusal(analysis, request_).startswith(reason)


@pytest.mark.parametrize('context, request_, reason', [
    ({'several_terms': True}, 'embeddings', 'every repeat trains one network per term of the quantity'),
    ({'rigorous': True}, 'embeddings', 'every repeat trains a network on each chunk of the gamma ladder'),
    ({'rigorous': True}, 'custom_split', 'it trains on chunks of the data with the rigorous correction'),
])
def test_a_quantity_of_several_terms_and_the_correction_refuse_in_every_analysis(context, request_, reason):
    """In every analysis that accepts the request itself."""
    for analysis in ('estimate', 'pairwise'):
        if refusal(analysis, request_) is None:
            assert refusal(analysis, request_, **context).startswith(reason), analysis


@pytest.mark.parametrize('name', [name for name, spec in ANALYSES.items() if spec.function is not None])
def test_the_function_of_an_analysis_takes_its_settings_with_their_defaults(name):
    """The arguments of dimensionality() and coding_precision() are the settings of their analysis, declared in
    ANALYSES, with the defaults of the declaration. A required setting is a required argument."""
    spec = ANALYSES[name]
    parameters = inspect.signature(getattr(nmi, spec.function)).parameters
    declared = dict(spec.settings)
    assert set(declared) <= set(parameters), name
    for key, entry in declared.items():
        expected = inspect.Parameter.empty if entry.get('required') else entry.get('default')
        assert parameters[key].default == expected, (name, key)


@pytest.mark.parametrize('name', list(ANALYSES))
def test_every_declaration_is_complete(name):
    spec = ANALYSES[name]
    assert isinstance(spec, Analysis) and callable(spec.produce)
    if spec.reads_embeddings:
        assert spec.critic is not None, name


def _names_an_analysis(node) -> bool:
    """A literal name of an analysis, or a literal list of them."""
    if isinstance(node, ast.Constant):
        return node.value in ANALYSES
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_names_an_analysis(e) for e in node.elts)
    return False


def test_no_module_branches_on_the_name_of_an_analysis():
    """Nothing in the package compares an analysis with the name of an analysis, and no module keeps a table keyed
    by the names of the analyses outside the registry: each such fact is a field of the declaration."""
    found = []
    for path in sorted((ROOT / 'neural_mi').rglob('*.py')):
        tree = ast.parse(path.read_text())
        where = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                sides = [node.left, *node.comparators]
                named = [s for s in sides if isinstance(s, (ast.Name, ast.Attribute))
                         and (s.id if isinstance(s, ast.Name) else s.attr) == 'analysis']
                if named and any(_names_an_analysis(s) for s in sides):
                    found.append(f"{where}:{node.lineno}")
        if where == 'neural_mi/analysis/analyses.py':
            continue
        for node in tree.body:
            keys = [k for k in node.value.keys if k is not None] if (
                isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)) else []
            if len(keys) > 1 and all(_names_an_analysis(k) for k in keys):
                found.append(f"{where}:{node.lineno} (a table keyed by the names of the analyses)")
    assert not found, f"branches on the name of an analysis: {found}"


def test_every_field_is_read_somewhere():
    """A declared fact that nothing reads would be a second, idle copy of the truth. A request of a call
    (``_COLUMNS``) is read by its name, as in ``refuse(analysis, 'rigorous', ...)`` (analyses.refusal)."""
    source = '\n'.join(path.read_text() for path in (ROOT / 'neural_mi').rglob('*.py'))
    for field in dataclasses.fields(Analysis):
        if field.name == 'produce':
            continue
        by_name = field.name in _COLUMNS and re.search(rf"refuse\(\w+, '{field.name}'", source)
        assert by_name or re.search(rf'\.{field.name}\b', source), field.name


def test_every_field_tells_the_analyses_apart():
    """A field with one value in every analysis is no fact of an analysis. The search above finds its copy into the
    view of a result, so only this test sees that nothing needs it."""
    for field in dataclasses.fields(Analysis):
        values = {repr(getattr(spec, field.name)) for spec in ANALYSES.values()}
        assert len(values) > 1, f"the field {field.name} has the value {values.pop()} in every analysis"


def test_every_name_of_a_figure_a_summary_and_an_overlay_has_its_function():
    """An analysis names its figure, its summary and its overlay. The tables of the figures and of the summaries
    hold a function under each name. The view that a result of the analysis carries gives the same names. With the
    rigorous correction a single estimate draws its ladder. An analysis with an axis keeps its figure."""
    from neural_mi.analysis.analyses import view_of
    from neural_mi.results import SUMMARIES
    from neural_mi.visualize.figures import FIGURES, OVERLAYS
    for name, spec in ANALYSES.items():
        assert spec.figure in FIGURES, name
        assert spec.summary is None or spec.summary in SUMMARIES, name
        assert spec.overlay is None or spec.overlay in OVERLAYS, name
        view = view_of(name)
        assert (view['figure'], view['summary'], view['overlay']) == (spec.figure, spec.summary, spec.overlay)
        expected = pair_keys(QUANTITIES['mi']) if spec.pairs_of_channels else spec.axis
        assert view['axis'] == list(expected), name
    assert view_of('estimate', rigorous=True)['figure'] == 'extrapolation'
    assert view_of('pairwise', rigorous=True)['figure'] == 'matrix'


def test_the_registry_imports_neither_the_results_nor_the_figures():
    """analyses.py names the figures and the summaries, so the analysis package imports nothing that draws or
    prints a result."""
    tree = ast.parse((ROOT / 'neural_mi' / 'analysis' / 'analyses.py').read_text())
    imported = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert not [m for m in imported if m and (m == 'neural_mi.results' or m.startswith('neural_mi.visualize'))]
