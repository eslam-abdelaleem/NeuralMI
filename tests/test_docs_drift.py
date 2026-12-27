# tests/test_docs_drift.py
"""The reference documents describe the code as it is.

reference/PARAMETERS.md lists every setting with its default, and
reference/MESSAGES.md is keyed by the text the library prints. Both are checked
against the code here, so a renamed field, a changed default or a reworded
message fails the suite until the document follows.
"""
import ast
import dataclasses
import inspect
import pathlib
import re
import subprocess

import pytest

import neural_mi as nmi
from neural_mi import config as cfg, places
from neural_mi.analysis.analyses import ANALYSES
from neural_mi.defaults import BASE_PARAMS_SCHEMA, PROCESSOR_PARAMS_SCHEMA

REFERENCE = pathlib.Path(__file__).resolve().parents[1] / 'reference'
_MISSING = object()


# ---------------------------------------------------------------------------
# PARAMETERS.md
# ---------------------------------------------------------------------------

def _parameter_tables():
    """``{section: {name: default_cell}}`` for every table in PARAMETERS.md.

    A section is the backticked name of the nearest heading above a table.
    """
    tables, section = {}, None
    for line in (REFERENCE / 'PARAMETERS.md').read_text().split('\n'):
        heading = re.match(r'^#{2,3} `([A-Za-z_]+)(?:\(\))?`', line)
        if heading:
            section = heading.group(1)
        elif line.startswith('| `') and section is not None:
            cells = [c.strip() for c in line.strip('|').split('|')]
            for name in re.findall(r'`(\w+)`', cells[0]):
                assert name not in tables.setdefault(section, {}), (section, name)
                tables[section][name] = cells[1]
    return tables


def _literal(cell):
    """The default a cell states, or _MISSING when it names no literal value."""
    m = re.fullmatch(r'`(.+)`', cell)
    if not m:
        return _MISSING
    try:
        return eval(m.group(1), {'__builtins__': {}}, {'range': range})
    except Exception:
        return _MISSING


TABLES = _parameter_tables()
CONFIGS = [cfg.Model, cfg.Training, cfg.Evaluation, cfg.Split, cfg.Estimator, cfg.Output, cfg.Preprocessing,
           cfg.Rigorous,
           cfg.Permutation, *cfg.SIGNALS.values()]
# Config fields stored under another name in the parameter schema.
SCHEMA_NAME = {'Estimator': {'name': 'estimator'}}
# The functions of the two measurements, whose own arguments PARAMETERS.md documents in a table of each.
MEASUREMENTS = [getattr(nmi, analysis.function) for analysis in ANALYSES.values() if analysis.function is not None]


def _settings(cls):
    """The settings of a class: the fields of a dataclass, and the name and the options of every estimator for
    `Estimator`."""
    if cls is cfg.Estimator:
        return {'name'} | {option for options in places.ESTIMATOR_OPTIONS.values() for option in options}
    return {f.name for f in dataclasses.fields(cls)}


@pytest.mark.parametrize('cls', CONFIGS, ids=lambda c: c.__name__)
def test_every_config_field_is_documented_once(cls):
    fields = _settings(cls)
    documented = set(TABLES.get(cls.__name__, {}))
    assert documented == fields, (
        f"PARAMETERS.md `{cls.__name__}`: missing {sorted(fields - documented)}, "
        f"not a field {sorted(documented - fields)}")


@pytest.mark.parametrize('cls', CONFIGS, ids=lambda c: c.__name__)
def test_every_documented_default_matches_the_code(cls):
    """A setting of a group or a step has its default in the schema of the base settings, and a setting of a
    record of a signal in the defaults of its kind (defaults.PROCESSOR_DEFAULTS)."""
    from neural_mi.defaults import PROCESSOR_DEFAULTS
    rename = SCHEMA_NAME.get(cls.__name__, {})
    for name, cell in TABLES[cls.__name__].items():
        stated = _literal(cell)
        if stated is _MISSING:
            continue
        if cls in cfg.SIGNALS.values():
            actual = PROCESSOR_DEFAULTS[cls.kind].get(name, _MISSING)
        else:
            actual = BASE_PARAMS_SCHEMA.get(rename.get(name, name), {}).get('default', _MISSING)
        if actual is _MISSING:
            continue
        assert stated == actual, f"`{cls.__name__}.{name}`: documented {stated!r}, code {actual!r}"


def test_the_arguments_of_mi_are_documented():
    """The table of mi() holds every argument of mi() but its two signals and the groups of settings."""
    params = inspect.signature(nmi.mi).parameters
    config_args = {'preprocessing', 'model', 'training', 'evaluation', 'split', 'estimator', 'output'}
    run_args = {n for n, p in params.items() if p.kind is not p.VAR_KEYWORD} - config_args - {'x', 'y'}
    assert set(TABLES['mi']) == run_args
    for name, cell in TABLES['mi'].items():
        stated = _literal(cell)
        if stated is not _MISSING:
            assert stated == params[name].default, name


@pytest.mark.parametrize('function', MEASUREMENTS, ids=lambda f: f.__name__)
def test_every_argument_of_a_measurement_is_documented_with_its_default(function):
    """PARAMETERS.md documents the own arguments of dimensionality() and coding_precision(), each once, with the
    default of the signature. The signals and the shared arguments are documented once for every function."""
    from neural_mi.quantities import SHARED
    parameters = inspect.signature(function).parameters
    # The window of a call is documented once, in the table of mi().
    own = {name: p for name, p in parameters.items()
           if name not in {s.name for s in SHARED} | {'x', 'y'} | set(TABLES['mi'])}
    documented = TABLES.get(function.__name__, {})
    assert set(documented) == set(own), function.__name__
    for name, cell in documented.items():
        stated = _literal(cell)
        if stated is not _MISSING:
            assert stated == own[name].default, (function.__name__, name)


@pytest.mark.parametrize('cls', list(cfg.SIGNALS.values()), ids=lambda c: c.__name__)
def test_a_record_has_every_setting_of_its_kind(cls):
    """The settings of a record are the settings of its kind (defaults.PROCESSOR_PARAMS_SCHEMA) but the window of
    the call, with the data, the clock and the channel names."""
    settings = {f.name for f in dataclasses.fields(cls)} - {'data', 'timestamps', 'channel_names'}
    assert settings == set(PROCESSOR_PARAMS_SCHEMA[cls.kind]) - {'window_size', 'step_size', 'step_fraction'}


# ---------------------------------------------------------------------------
# MESSAGES.md
# ---------------------------------------------------------------------------

PACKAGE = pathlib.Path(nmi.__file__).resolve().parent
HOLE = '\x00'


def _text(node, env):
    """The literal text of a message argument, with HOLE for every value."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return re.sub(r'%[-+ #0-9.]*[sdrfgxe]', HOLE, node.value)
    if isinstance(node, ast.JoinedStr):
        return ''.join(v.value if isinstance(v, ast.Constant) else HOLE for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text(node.left, env), _text(node.right, env)
        if left is None and right is None:
            return None
        return (HOLE if left is None else left) + (HOLE if right is None else right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return _text(node.left, env)
    if isinstance(node, ast.Name):
        return env.get(node.id)
    return None


def _is_warning_call(func):
    """'warning' for warnings.warn or warn_explicit, 'other' for an info or error log line, None otherwise."""
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        if func.attr in ('warn', 'warn_explicit') and func.value.id in ('warnings', '_warnings'):
            return 'warning'
        if func.value.id in ('logger', '_logger') and func.attr in ('info', 'error'):
            return 'other'
    return None


def _emitted_messages():
    """``[(level, 'file:line', text)]`` for every message the package emits.

    Read from the source: every ``warnings.warn``, ``warnings.warn_explicit`` and
    info or error ``logger`` call, with the literal parts of its message kept and
    each formatted value replaced by a placeholder. A call whose message is a loop
    variable relays messages captured elsewhere, such as a worker's, and composes
    none, so it is left out.
    """
    found = {}
    for path in sorted(PACKAGE.rglob('*.py')):
        tree = ast.parse(path.read_text())
        for scope in ast.walk(tree):
            if not isinstance(scope, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            assigns = [n for n in ast.walk(scope) if isinstance(n, ast.Assign)
                       and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)]
            env = {}
            for n in assigns:
                text = _text(n.value, env)
                if text is not None:
                    env[n.targets[0].id] = HOLE if n.targets[0].id in env else text
            relayed = {n.id for loop in ast.walk(scope) if isinstance(loop, ast.For)
                       for n in ast.walk(loop.target) if isinstance(n, ast.Name)}
            for node in ast.walk(scope):
                if not isinstance(node, ast.Call) or not node.args:
                    continue
                level = _is_warning_call(node.func)
                if level is None or (isinstance(node.args[0], ast.Name) and node.args[0].id in relayed):
                    continue
                where = f"{path.relative_to(PACKAGE.parent)}:{node.lineno}"
                found[where] = (level, where, _text(node.args[0], env))
    return list(found.values())


def _documented_keys():
    doc = (REFERENCE / 'MESSAGES.md').read_text()
    return [a or b for a, b in re.findall(r'\*\*``(.+?)``\*\*|\*\*`([^`]+?)`\*\*', doc)]


def _key_matches(key, message):
    """A key's parts between its ``...`` placeholders appear in order in the message."""
    parts = [re.escape(part) for part in re.sub(r'\s+', ' ', key).split('...')]
    return re.search('.*?'.join(parts), re.sub(r'\s+', ' ', message), re.S) is not None


MESSAGES = _emitted_messages()
KEYS = _documented_keys()


def test_no_message_is_logged_as_a_warning():
    """A message that needs the user's attention is a warnings.warn with a category, which filters
    and tests can act on. Logging carries only what the library did (MESSAGES.md, the opening)."""
    logged = [f"{path.relative_to(PACKAGE.parent)}:{node.lineno}"
              for path in sorted(PACKAGE.rglob('*.py')) for node in ast.walk(ast.parse(path.read_text()))
              if isinstance(node, ast.Attribute) and node.attr == 'warning'
              and isinstance(node.value, ast.Name) and node.value.id in ('logger', '_logger')]
    assert not logged, f"logger.warning used at {logged}; raise a warning or log at the info level"


def test_every_message_argument_is_readable():
    unreadable = [where for _, where, text in MESSAGES if text is None]
    assert not unreadable, f"messages whose text could not be read from the source: {unreadable}"


@pytest.mark.parametrize('key', KEYS)
def test_every_documented_message_is_emitted(key):
    assert any(_key_matches(key, text) for _, _, text in MESSAGES if text), (
        f"MESSAGES.md documents `{key}`, and no message in neural_mi/ contains it")


def test_every_warning_is_documented():
    missing = [f"{where}: {text.replace(HOLE, '...')[:100]}"
               for level, where, text in MESSAGES
               if level == 'warning' and text and not any(_key_matches(k, text) for k in KEYS)]
    assert not missing, "warnings without an entry in MESSAGES.md:\n" + "\n".join(missing)


# ---------------------------------------------------------------------------
# Names and files the reference pages give
# ---------------------------------------------------------------------------

ROOT = REFERENCE.parent
PACKAGE_DIR = ROOT / 'neural_mi'
# Named in INTERNALS.md as what the library does not call.
_NAMED_AS_UNUSED = {'logger.warning'}


def _package_names():
    """Every name the package defines or assigns, every argument and every string it holds."""
    names = {p.stem for p in PACKAGE_DIR.rglob('*.py')} | {p.name for p in PACKAGE_DIR.rglob('*') if p.is_dir()}
    for path in PACKAGE_DIR.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                names.add(node.attr)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names.add(node.value)
    return names


def test_every_code_name_the_reference_pages_give_exists():
    """A private name, or a dotted path into the package, in backticks on a reference page names something
    that the package still has. A file name names a file that the repository still has. A page that names a
    removed table or function fails here."""
    names = _package_names()
    # The files of the repository, as git tracks them. A file of the environment, such as one in `.venv/`, is no
    # file of the repository.
    files = {pathlib.PurePosixPath(name).name for name in _tracked_files() if name.endswith('.py')}
    modules = ({p.stem for p in PACKAGE_DIR.rglob('*.py')} | {p.name for p in PACKAGE_DIR.rglob('*') if p.is_dir()}
               | {'nmi', 'neural_mi'})
    stale = []
    for page in sorted(REFERENCE.glob('*.md')):
        for ref in re.findall(r'`([A-Za-z_][\w.]*)(?:\(\))?`', page.read_text()):
            if ref in _NAMED_AS_UNUSED:
                continue
            if ref.endswith('.py'):
                if ref.split('/')[-1] not in files:
                    stale.append(f"{page.name}: {ref}")
                continue
            parts = ref.split('.')
            private = parts[-1].startswith('_') and not parts[-1].startswith('__')
            dotted = len(parts) > 1 and parts[0] in modules
            if (private or dotted) and parts[-1] not in names:
                stale.append(f"{page.name}: {ref}")
    assert not stale, f"names the package no longer has: {sorted(set(stale))}"


def test_the_example_of_the_oracle_runs_as_the_page_writes_it():
    """The example of `LatentGaussian` in USING.md runs as the page writes it."""
    blocks = re.findall(r"```python\n(.*?)```", (REFERENCE / 'USING.md').read_text(), flags=re.S)
    example = next(block for block in blocks if 'LatentGaussian.shared(' in block)
    exec(compile(example, 'USING.md', 'exec'), {})


def test_the_api_reference_lists_every_public_name():
    """docs/source/api_reference.rst documents every name of neural_mi.__all__ by a directive of its own, and no
    other name of the top level of the package."""
    page = (REFERENCE.parent / 'docs' / 'source' / 'api_reference.rst').read_text()
    listed = set(re.findall(r'^\.\. auto(?:class|function|module|data):: neural_mi\.(\w+)\s*$', page, re.M))
    assert listed == set(nmi.__all__), (sorted(set(nmi.__all__) - listed), sorted(listed - set(nmi.__all__)))


def test_the_citation_gives_the_version_of_the_package():
    """The version is written once, as neural_mi.__version__, and pyproject.toml reads it from there. CITATION.cff
    gives it again, because GitHub reads the file on its own."""
    cited = re.search(r'^version: *"?([^"\s]+)"?\s*$', (ROOT / 'CITATION.cff').read_text(), re.M)
    assert cited and cited.group(1) == nmi.__version__, (cited and cited.group(1), nmi.__version__)


def test_testing_md_lists_every_test_file():
    listed = set(re.findall(r'`(test_\w+\.py)`', (REFERENCE / 'TESTING.md').read_text()))
    present = {p.name for p in (ROOT / 'tests').glob('test_*.py')}
    assert present - listed == set(), f"test files TESTING.md does not list: {sorted(present - listed)}"
    assert listed - present == set(), f"TESTING.md lists test files that do not exist: {sorted(listed - present)}"


# ---------------------------------------------------------------------------
# The table of what each function accepts (reference/USING.md, "What each function accepts")
# ---------------------------------------------------------------------------

TABLE_START, TABLE_END = '<!-- functions-table-start -->', '<!-- functions-table-end -->'


def functions_table() -> str:
    """The table of the signals and of the own arguments of each public function, built from the signatures. The
    shared arguments of every function (quantities.SHARED) are listed once beside the table, so the table leaves
    them out."""
    from neural_mi.quantities import SHARED, SIGNAL_ARGUMENTS
    shared = {p.name for p in SHARED}
    rows = ['| function | signals | its own arguments |', '|---|---|---|']
    for name in places.FUNCTIONS:
        parameters = inspect.signature(getattr(nmi, name)).parameters
        signals = [p for p in parameters if p in SIGNAL_ARGUMENTS]
        own = [p for p in parameters if p not in SIGNAL_ARGUMENTS and p not in shared]
        rows.append(f"| `{name}` | {', '.join(f'`{s}`' for s in signals)} | "
                    f"{', '.join(f'`{o}`' for o in own) or 'none'} |")
    return '\n'.join(rows)


def test_the_table_of_the_functions_is_built_from_their_signatures():
    """USING.md lists what each function accepts in a table that `functions_table` builds from the signatures, so
    the table cannot drift from the code. `python -m tests.test_docs_drift` writes it again."""
    text = (REFERENCE / 'USING.md').read_text()
    assert text.count(TABLE_START) == 1 and text.count(TABLE_END) == 1
    table = text.split(TABLE_START)[1].split(TABLE_END)[0].strip()
    assert table == functions_table(), "the table differs from the signatures. Write it again: python -m tests.test_docs_drift"


# ---------------------------------------------------------------------------
# The files that a user receives
# ---------------------------------------------------------------------------

# The folder of the notes of the development, and the files that stay on the development branch with it. The
# changelog reaches a user without its development record.
_NOTES_FOLDER = re.compile(r'pla[n]/')
_STAYS_ON_THE_DEVELOPMENT_BRANCH = re.compile(_NOTES_FOLDER.pattern + r'|IDEAS\.md$|CLAUDE\.md$|paper\.md$|paper\.bib$')
_DEVELOPMENT_RECORD = '\n# Development record'
# The words that point into the notes: a step (a capital letter and two digits), the folder of the notes, the file of
# the rules or of the ideas, a review of a phase and a choice made during the development. Each pattern is written so
# that it does not find itself in this file, as `pla[n]/` does.
_DEVELOPMENT_WORDS = (r'\b[SXLREWTANPBCVFG]-[0-9]{2}\b|pla[n]/|of the pla[n],|step of the pla[n]|[Tt]he owner'
                      r'|CLAUDE\.md|IDEAS\.md|the review of phas[e]|Part [12]\b|\bphas[e] [A-Z]\b'
                      r'|\bphases [A-Z](?:, [A-Z])*,? (?:and|or) [A-Z]\b')
# The probes of the third pass of the audit have names of one plain word. A stored output of a tutorial may name such
# a file of its own, so the names of that folder are left out.
_PROBES = re.compile(_NOTES_FOLDER.pattern + r'part2/established/probes_10dec/')
# The lines that name the notes because they leave them out of an archive or of a copy of the files of a user.
_NAMED_ON_PURPOSE = {'.github/workflows/tests.yml': ('left_out = (', 'git rm ', 'rm -rf '),
                     'MANIFEST.in': ('exclude ',)}


def _tracked_files():
    """The files that git tracks in the repository. A tree that is no checkout of git skips the test."""
    try:
        listed = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("The test reads the tracked files from git. This tree is no checkout of git.")
    return [name for name in listed.stdout.split('\0') if name]


def _named_on_purpose(name, line):
    return line.strip().startswith(_NAMED_ON_PURPOSE.get(name, ()))


def test_no_file_that_a_user_receives_names_the_notes_of_the_development():
    """A user receives every tracked file except the notes of the development branch, and the changelog without
    its development record. These files name no step, no file of the notes, no review of a phase and no choice
    made during the development, because a user cannot open what such a name points to. The names of the files of
    the notes are read from their folder, so a file added there is checked as well. A name that a file outside the
    folder has too, such as README.md, is left out."""
    tracked = _tracked_files()
    in_notes = {pathlib.PurePosixPath(name).name for name in tracked
                if _NOTES_FOLDER.match(name) and not _PROBES.match(name)}
    elsewhere = {pathlib.PurePosixPath(name).name for name in tracked if not _NOTES_FOLDER.match(name)}
    only_in_notes = sorted(in_notes - elsewhere)
    words = _DEVELOPMENT_WORDS
    if only_in_notes:
        words += r'|(?<![\w.])(?:' + '|'.join(map(re.escape, only_in_notes)) + r')\b'
    pattern = re.compile(words)
    found = []
    for name in tracked:
        if _STAYS_ON_THE_DEVELOPMENT_BRANCH.match(name):
            continue
        try:
            text = (ROOT / name).read_text(encoding='utf-8')
        except (FileNotFoundError, UnicodeDecodeError):
            continue                                # removed from this tree, or an image or an archive of data
        if name == 'CHANGELOG.md':
            text = text.split(_DEVELOPMENT_RECORD)[0]
        found += [f"{name}:{number}: {line.strip()[:120]}" for number, line in enumerate(text.splitlines(), 1)
                  if pattern.search(line) and not _named_on_purpose(name, line)]
    assert not found, "files that a user receives name the notes of the development:\n" + "\n".join(found)


if __name__ == '__main__':
    path = REFERENCE / 'USING.md'
    text = path.read_text()
    head, rest = text.split(TABLE_START)
    path.write_text(head + TABLE_START + '\n' + functions_table() + '\n' + TABLE_END + rest.split(TABLE_END)[1])
    print(f"wrote the table of the functions into {path}")
