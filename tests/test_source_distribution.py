# tests/test_source_distribution.py
"""The source distribution holds the package and leaves out the files of the development.

The tool that builds the archive adds the files ``tests/test*.py`` by itself, and two tests read ``reference/``,
which the archive does not hold. ``MANIFEST.in`` therefore prunes ``tests/``, and the tests run from the
repository. The test builds the archive from a copy of the files that the build reads.
"""
import os
import pathlib
import shutil
import tarfile

from setuptools import build_meta

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_the_source_distribution_leaves_out_the_tests(tmp_path):
    for name in ('pyproject.toml', 'MANIFEST.in', 'README.md', 'LICENSE', 'CHANGELOG.md', 'CITATION.cff'):
        shutil.copy(ROOT / name, tmp_path / name)
    skip = shutil.ignore_patterns('__pycache__', '*.pyc')
    shutil.copytree(ROOT / 'neural_mi', tmp_path / 'neural_mi', ignore=skip)
    shutil.copytree(ROOT / 'tests', tmp_path / 'tests', ignore=skip)
    here = os.getcwd()
    os.chdir(tmp_path)
    try:
        archive = build_meta.build_sdist(str(tmp_path / 'dist'))
    finally:
        os.chdir(here)
    with tarfile.open(tmp_path / 'dist' / archive) as built:
        names = built.getnames()
    assert any(name.endswith('/neural_mi/__init__.py') for name in names)
    assert not [name for name in names if '/tests/' in name]
