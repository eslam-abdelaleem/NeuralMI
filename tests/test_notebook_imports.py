# tests/test_notebook_imports.py
"""Every import of every code cell of the notebooks resolves, without running a cell.

The tutorials and the figure notebook import names of the library. A name that the library no longer has would
stop a cell only when the cell runs, and a cell can stand in a branch that a stored run skipped. The test reads
the code cells, leaves out the lines of the magics of IPython, and imports each module that a cell imports. A name
taken from a module must be an attribute or a submodule of it. A module next to a notebook, as the helper of the
figure notebook, is read from its file. A package that this environment does not have is left out, because the
notebooks name the extras that install it.
"""
import ast
import importlib
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / 'tutorials').glob('*.ipynb')) + sorted((ROOT / 'docs').rglob('*.ipynb'))


def _code(cell):
    lines = ''.join(cell['source']).split('\n')
    return '\n'.join(line for line in lines if not line.lstrip().startswith(('%', '!')))


def _imports(path):
    """(cell, line, module, names) for every import of the code cells of the notebook ``path``."""
    found = []
    for number, cell in enumerate(json.loads(path.read_text())['cells']):
        if cell['cell_type'] != 'code':
            continue
        for node in ast.walk(ast.parse(_code(cell))):
            if isinstance(node, ast.Import):
                found += [(number, node.lineno, alias.name, ()) for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                found.append((number, node.lineno, node.module, tuple(alias.name for alias in node.names)))
    return found


def _module(name, folder):
    """The module ``name``, imported or read from a file next to the notebook, or None for a package that this
    environment does not have."""
    top = name.split('.')[0]
    local = folder / f'{top}.py'
    if importlib.util.find_spec(top) is None:
        if not local.exists():
            return None
        spec = importlib.util.spec_from_file_location(top, local)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(name)


@pytest.mark.parametrize('path', NOTEBOOKS, ids=[path.name for path in NOTEBOOKS])
def test_every_import_of_a_notebook_resolves(path):
    unresolved = []
    for cell, line, name, names in _imports(path):
        try:
            module = _module(name, path.parent)
        except ImportError as error:
            unresolved.append(f"cell {cell}, line {line}: import {name} ({error})")
            continue
        if module is None:
            continue
        for item in names:
            if item != '*' and not hasattr(module, item) and importlib.util.find_spec(f'{name}.{item}') is None:
                unresolved.append(f"cell {cell}, line {line}: from {name} import {item}")
    assert not unresolved, f"imports of {path.name} that name nothing:\n" + "\n".join(unresolved)
