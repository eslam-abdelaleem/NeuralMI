# tests/test_package.py
"""The package as a user gets it: its public names, their descriptions, the archive of a release and the notebooks."""
import ast
import importlib
import importlib.util
import inspect
import json
import os
import pathlib
import re
import shutil
import tarfile

import pytest
from setuptools import build_meta

import neural_mi as nmi

ROOT = pathlib.Path(__file__).resolve().parents[1]
FUNCTIONS = [name for name in nmi.__all__ if inspect.isfunction(getattr(nmi, name))]
NOTEBOOKS = sorted((ROOT / 'tutorials').glob('*.ipynb')) + sorted((ROOT / 'docs').rglob('*.ipynb'))


def test_the_functions_of_the_package():
    """The functions that estimate, and four helpers. A new public function belongs in this list."""
    assert set(FUNCTIONS) == {
        'mi', 'conditional_mi', 'active_information_storage', 'predictive_information', 'cross_predictive_information',
        'transfer_entropy', 'conditional_transfer_entropy', 'interaction_information', 'mi_rate',
        'instantaneous_exchange', 'directed_information_rate', 'custom_quantity', 'dimensionality', 'coding_precision',
        'extract_embeddings', 'grouped_warnings', 'set_verbosity'}


@pytest.mark.parametrize('name', FUNCTIONS)
def test_every_function_describes_each_of_its_arguments(name):
    text = inspect.getdoc(getattr(nmi, name))
    missing = [argument for argument in inspect.signature(getattr(nmi, name)).parameters
               if not re.search(rf'\b{argument}\b', text)]
    assert not missing


def test_the_archive_of_a_release_has_the_package_and_no_tests(tmp_path):
    for name in ('pyproject.toml', 'MANIFEST.in', 'README.md', 'LICENSE', 'CHANGELOG.md', 'CITATION.cff'):
        shutil.copy(ROOT / name, tmp_path / name)
    for folder in ('neural_mi', 'tests'):
        shutil.copytree(ROOT / folder, tmp_path / folder, ignore=shutil.ignore_patterns('__pycache__'))
    here = os.getcwd()
    os.chdir(tmp_path)
    try:
        archive = build_meta.build_sdist(str(tmp_path / 'dist'))
    finally:
        os.chdir(here)
    with tarfile.open(tmp_path / 'dist' / archive) as built:
        names = built.getnames()
    assert any(name.endswith('/neural_mi/__init__.py') for name in names) and not [n for n in names if '/tests/' in n]


def imports_of(path):
    """``(module, names)`` for each import in the code cells of a notebook."""
    for cell in json.loads(path.read_text())['cells']:
        if cell['cell_type'] == 'code':
            lines = [line for line in ''.join(cell['source']).split('\n') if not line.lstrip().startswith(('%', '!'))]
            for node in ast.walk(ast.parse('\n'.join(lines))):
                if isinstance(node, ast.Import):
                    yield from ((alias.name, ()) for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    yield node.module, [alias.name for alias in node.names]


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: p.name)
def test_every_name_that_a_notebook_imports_from_the_package_exists(path):
    for module, names in imports_of(path):
        if module.split('.')[0] == 'neural_mi':
            found = importlib.import_module(module)
            assert not [name for name in names if not hasattr(found, name)
                        and importlib.util.find_spec(f'{module}.{name}') is None]
