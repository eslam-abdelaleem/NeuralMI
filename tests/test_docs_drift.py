# tests/test_docs_drift.py
"""The reference pages describe the code.

``reference/PARAMETERS.md`` lists every setting with its default. ``reference/MESSAGES.md`` lists every warning under
the text that it prints. ``reference/USING.md`` has a table of the functions. A renamed setting, a changed default or a
new message fails here until the page follows. ``python -m tests.test_docs_drift`` writes the table of the functions.
"""
import ast
import builtins
import dataclasses
import inspect
import pathlib
import re

import pytest

import neural_mi as nmi
from neural_mi import config, places
from neural_mi.analysis.analyses import ANALYSES
from neural_mi.defaults import BASE_PARAMS_SCHEMA, PROCESSOR_DEFAULTS
from neural_mi.quantities import SHARED, SIGNAL_ARGUMENTS

ROOT = pathlib.Path(__file__).resolve().parents[1]
REFERENCE, PACKAGE = ROOT / 'reference', ROOT / 'neural_mi'
UNSTATED = object()
GROUPS = [config.Model, config.Training, config.Evaluation, config.Split, config.Estimator, config.Output,
          config.Preprocessing, config.Rigorous, config.Permutation, *config.SIGNALS.values()]


# --- PARAMETERS.md ---

def tables_of_the_settings():
    """``{section: {name: cell of the default}}``. A section is the name in the heading above a table."""
    tables, section = {}, None
    for line in (REFERENCE / 'PARAMETERS.md').read_text().split('\n'):
        heading = re.match(r'^#{2,3} `([A-Za-z_]+)(?:\(\))?`', line)
        if heading:
            section = heading.group(1)
        elif line.startswith('| `') and section:
            cells = [cell.strip() for cell in line.strip('|').split('|')]
            for name in re.findall(r'`(\w+)`', cells[0]):
                assert name not in tables.setdefault(section, {}), f'{section}.{name} is listed twice'
                tables[section][name] = cells[1]
    return tables


TABLES = tables_of_the_settings()


def stated(cell):
    """The default that a cell states, or UNSTATED for a cell in words."""
    literal = re.fullmatch(r'`(.+)`', cell)
    try:
        return eval(literal.group(1), {'__builtins__': {}}, {'range': range}) if literal else UNSTATED
    except Exception:
        return UNSTATED


@pytest.mark.parametrize('group', GROUPS, ids=lambda g: g.__name__)
def test_every_setting_of_a_group_is_listed_with_its_default(group):
    if group is config.Estimator:
        fields = {'name', *(option for options in places.ESTIMATOR_OPTIONS.values() for option in options)}
    else:
        fields = {f.name for f in dataclasses.fields(group)}
    assert set(TABLES[group.__name__]) == fields
    for name, cell in TABLES[group.__name__].items():
        if group in config.SIGNALS.values():
            default = PROCESSOR_DEFAULTS[group.kind].get(name, UNSTATED)
        else:
            default = BASE_PARAMS_SCHEMA.get('estimator' if name == 'name' else name, {}).get('default', UNSTATED)
        assert UNSTATED in (stated(cell), default) or stated(cell) == default, name


@pytest.mark.parametrize('name', ['mi', *(a.function for a in ANALYSES.values() if a.function)])
def test_every_argument_of_a_function_is_listed_with_its_default(name):
    """The table of ``mi()`` lists the arguments that the functions share. The two measurements have a table each."""
    parameters = inspect.signature(getattr(nmi, name)).parameters
    elsewhere = {'x', 'y', 'preprocessing', 'model', 'training', 'evaluation', 'split', 'estimator', 'output'}
    if name != 'mi':
        elsewhere |= set(TABLES['mi']) | {p.name for p in SHARED}
    assert set(TABLES[name]) == set(parameters) - elsewhere
    for argument, cell in TABLES[name].items():
        assert stated(cell) in (UNSTATED, parameters[argument].default), argument


# --- MESSAGES.md ---

HOLE = '\x00'                                       # a value inside a message


def text_of(node, names):
    """The text of a message in the source, with HOLE for each value. None when the source does not show it."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return re.sub(r'%[-+ #0-9.]*[sdrfgxe]', HOLE, node.value)
    if isinstance(node, ast.JoinedStr):
        return ''.join(part.value if isinstance(part, ast.Constant) else HOLE for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = text_of(node.left, names), text_of(node.right, names)
        return None if left is right is None else (left or HOLE) + (right or HOLE)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return text_of(node.left, names)
    return names.get(node.id) if isinstance(node, ast.Name) else None


def messages_of_the_package():
    """``{place: (is a warning, text)}`` for each warning and each line of the log. A call that passes on a message
    of another process has the variable of a loop as its text, so it is left out."""
    found = {}
    for path in PACKAGE.rglob('*.py'):
        for scope in ast.walk(ast.parse(path.read_text())):
            if not isinstance(scope, (ast.Module, ast.FunctionDef)):
                continue
            names, nodes = {}, list(ast.walk(scope))
            for node in nodes:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    text, name = text_of(node.value, names), node.targets[0].id
                    if text is not None:
                        names[name] = HOLE if name in names else text
            passed_on = {n.id for loop in nodes if isinstance(loop, ast.For) for n in ast.walk(loop.target)
                         if isinstance(n, ast.Name)}
            for node in nodes:
                if not (isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)):
                    continue
                call = node.func.value.id.lstrip('_'), node.func.attr
                warning = call in (('warnings', 'warn'), ('warnings', 'warn_explicit'))
                if (warning or call in (('logger', 'info'), ('logger', 'error'))) and not (
                        isinstance(node.args[0], ast.Name) and node.args[0].id in passed_on):
                    found[f'{path.name}:{node.lineno}'] = warning, text_of(node.args[0], names)
    return found


MESSAGES = messages_of_the_package()
WARNS_IN_THE_LOG = [path.name for path in PACKAGE.rglob('*.py') if re.search(r'\blogger\.warning\(', path.read_text())]
ENTRY = re.compile(r'\*\*``(.+?)``\*\*|\*\*`([^`]+?)`\*\*')
ENTRIES = [a or b for a, b in ENTRY.findall((REFERENCE / 'MESSAGES.md').read_text())]


def describes(entry, message):
    """Whether the parts of an entry around its ``...`` appear in the message in their order."""
    parts = [re.escape(part) for part in ' '.join(entry.split()).split('...')]
    return re.search('.*?'.join(parts), ' '.join(message.split()), re.S) is not None


def test_every_warning_has_an_entry():
    missing = {place: (text or 'unreadable').replace(HOLE, '...')[:100] for place, (warning, text) in MESSAGES.items()
               if warning and not (text and any(describes(entry, text) for entry in ENTRIES))}
    assert not missing


def test_the_log_has_no_warning():
    """A message that needs the attention of the user is a warning of Python, which a filter can act on."""
    assert not WARNS_IN_THE_LOG


def test_every_entry_has_a_message():
    assert not [entry for entry in ENTRIES if not any(text and describes(entry, text) for _, text in MESSAGES.values())]


# --- INTERNALS.md ---

def layers_of_the_page():
    """``{module: number of its layer}`` from the table of INTERNALS.md. A folder stands for all of its modules."""
    layers = {}
    for number, cell in re.findall(r'^\| (\d) [^|]*\| (.+) \|$', (REFERENCE / 'INTERNALS.md').read_text(), re.M):
        folder = re.match(r'`(\w+)/`: ', cell)
        for name in re.findall(r'`([\w/.]+)`', cell[folder.end():] if folder else cell):
            name = name.removeprefix('neural_mi/').removesuffix('.py').rstrip('/')
            layers[f'{folder[1]}/{name}' if folder else name] = int(number)
    return layers


def test_every_import_goes_to_the_same_layer_or_a_lower_one():
    layers = layers_of_the_page()

    def layer(module):
        while module and module not in layers:
            module = module.rpartition('/')[0]
        return layers.get(module)
    wrong = []
    for path in PACKAGE.rglob('*.py'):
        name = str(path.relative_to(PACKAGE).with_suffix(''))
        if name.endswith('/__init__'):
            continue                                # the names that a folder shows
        assert layer(name) is not None, f'{name} has no layer in INTERNALS.md'
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('neural_mi'):
                base = '/'.join(node.module.split('.')[1:])
                for alias in node.names:
                    inner = f'{base}/{alias.name}'.lstrip('/')
                    target = inner if (PACKAGE / f'{inner}.py').exists() or (PACKAGE / inner).is_dir() else base
                    if target and layer(target) is not None and layer(target) > layer(name):
                        wrong.append(f'{name}:{node.lineno} imports {target}')
                if node not in tree.body:
                    wrong.append(f'{name}:{node.lineno} imports {node.module} inside a function')
    assert not wrong


# --- The other pages ---

TABLE_START, TABLE_END = '<!-- functions-table-start -->', '<!-- functions-table-end -->'


def table_of_the_functions():
    """The signals and the own arguments of each public function."""
    rows, shared = ['| function | signals | its own arguments |', '|---|---|---|'], {p.name for p in SHARED}
    for name in places.FUNCTIONS:
        parameters = inspect.signature(getattr(nmi, name)).parameters
        signals = ', '.join(f'`{p}`' for p in parameters if p in SIGNAL_ARGUMENTS)
        own = ', '.join(f'`{p}`' for p in parameters if p not in SIGNAL_ARGUMENTS and p not in shared)
        rows.append(f"| `{name}` | {signals} | {own or 'none'} |")
    return '\n'.join(rows)


def test_the_table_of_the_functions_follows_their_signatures():
    table = (REFERENCE / 'USING.md').read_text().split(TABLE_START)[1].split(TABLE_END)[0].strip()
    assert table == table_of_the_functions(), 'Write the table again: python -m tests.test_docs_drift'


def test_the_table_of_what_each_analysis_accepts():
    def asked_by(analysis):
        if analysis.function:
            return f'the function `{analysis.function}()`'
        return f'the argument `{analysis.argument}`' if analysis.argument else 'every function of a quantity'
    expected = {name: [asked_by(analysis), *('yes' if value is True else f'refused: {value}' for value in (
        analysis.several_terms, analysis.repeats, analysis.rigorous, analysis.permutation, analysis.embeddings))]
        for name, analysis in ANALYSES.items()}
    table = (REFERENCE / 'USING.md').read_text().split('### What each analysis accepts')[1].split('\n#')[0]
    rows = [[cell.strip() for cell in line.strip('|').split('|')] for line in table.split('\n') if line.startswith('|')]
    assert {name: cells for name, *cells in rows[2:]} == expected


def names_of_the_package():
    """Every name that the package defines, and every text in it."""
    names = {path.stem for path in PACKAGE.rglob('*')}
    for path in PACKAGE.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, (ast.Name, ast.arg, ast.Attribute)):
                names.add(getattr(node, 'id', getattr(node, 'arg', getattr(node, 'attr', None))))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names.add(node.value)
    return names


def test_a_name_of_the_code_on_a_page_exists():
    """A private name and a path into the package, such as `data.plan.RowPlan`, name something that is there. A name
    of a file names a file of the repository. A name with three dots stands for several names."""
    names = names_of_the_package()
    modules = {path.stem for path in PACKAGE.rglob('*') if path.is_dir() or path.suffix == '.py'} | {'nmi', 'neural_mi'}
    folders = (ROOT / 'neural_mi', ROOT / 'tests', ROOT / 'docs', ROOT / 'tutorials')
    files = {path.name for folder in folders for path in folder.rglob('*.py')}
    stale = set()
    for page in REFERENCE.glob('*.md'):
        for name in re.findall(r'`([A-Za-z_][\w.]*)(?:\(\))?`', page.read_text()):
            first, last = name.split('.')[0], name.split('.')[-1]
            if '...' in name:
                continue
            if name.endswith('.py'):
                missing = name not in files
            else:
                missing = (last.startswith('_') or ('.' in name and first in modules)) and last not in names
            if missing:
                stale.add(f'{page.name}: {name}')
    assert not stale


def test_a_cross_reference_of_a_docstring_names_something_that_exists():
    """A docstring points to another part of the library as in :func:`neural_mi.engine.run`."""
    role = re.compile(r':(?:func|class|meth|mod|data|attr|exc):`(?:[^`<]*<)?~?([\w.]+)')
    names = names_of_the_package() | set(dir(builtins))
    stale = {f'{path.name}: {target}' for path in PACKAGE.rglob('*.py') for target in role.findall(path.read_text())
             if target.split('.')[-1] not in names}
    assert not stale


def test_the_page_on_the_tests_lists_every_file():
    listed = set(re.findall(r'`(test_\w+\.py)`', (REFERENCE / 'TESTING.md').read_text()))
    assert listed == {path.name for path in (ROOT / 'tests').glob('test_*.py')}


def test_the_reference_of_the_api_lists_every_public_name():
    page = (ROOT / 'docs' / 'source' / 'api_reference.rst').read_text()
    assert set(re.findall(r'^\.\. auto\w+:: neural_mi\.(\w+)\s*$', page, re.M)) == set(nmi.__all__)


def test_the_citation_has_the_version_of_the_package():
    assert re.search(r'^version: *"?([^"\s]+)"?\s*$', (ROOT / 'CITATION.cff').read_text(), re.M)[1] == nmi.__version__


if __name__ == '__main__':
    page = REFERENCE / 'USING.md'
    before, rest = page.read_text().split(TABLE_START)
    page.write_text(f'{before}{TABLE_START}\n{table_of_the_functions()}\n{TABLE_END}{rest.split(TABLE_END)[1]}')
