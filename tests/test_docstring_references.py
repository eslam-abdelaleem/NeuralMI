# tests/test_docstring_references.py
"""Every cross-reference of a docstring of the package names something that exists.

A docstring points to another part of the library with a role of Sphinx, as in :func:`neural_mi.engine.run` or
:meth:`_compute_embeddings_chunked`. The test reads every docstring of every module, class and function of the
package. It resolves each target in the module of the docstring, in the classes of that module, under `neural_mi`
and as an absolute name, as Sphinx does. A target that resolves nowhere is a reference to something that is gone.
"""
import ast
import builtins
import importlib
import pathlib
import re

import neural_mi

PACKAGE = pathlib.Path(neural_mi.__file__).resolve().parent
# A role and its target. A target may follow a text of its own, as in :func:`the run <neural_mi.engine.run>`.
ROLE = re.compile(r':(?:func|class|meth|mod|data|attr|exc|obj):`(?:[^`<]*<)?~?\.?([A-Za-z_][\w.]*?)(?:\(\))?>?`')


def _attribute(value, names):
    for name in names:
        if not hasattr(value, name):
            return False
        value = getattr(value, name)
    return True


def _absolute(target):
    """Whether ``target`` names a module or an attribute of a module that can be imported."""
    parts = target.split('.')
    for end in range(len(parts), 0, -1):
        try:
            module = importlib.import_module('.'.join(parts[:end]))
        except ImportError:
            continue
        return _attribute(module, parts[end:])
    return False


def _resolves(target, module):
    parts = target.split('.')
    if _attribute(module, parts) or hasattr(builtins, target):
        return True
    classes = [value for value in vars(module).values() if isinstance(value, type)]
    if any(_attribute(cls, parts) for cls in classes):
        return True
    return _absolute(f'neural_mi.{target}') or _absolute(target)


def _docstrings(tree):
    nodes = [tree] + [node for node in ast.walk(tree)
                      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    for node in nodes:
        text = ast.get_docstring(node, clean=False)
        if text:
            yield getattr(node, 'lineno', 1), text


def test_every_reference_of_a_docstring_resolves():
    unresolved = []
    for path in sorted(PACKAGE.rglob('*.py')):
        parts = path.relative_to(PACKAGE.parent).with_suffix('').parts
        name = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
        module = importlib.import_module(name)
        for line, text in _docstrings(ast.parse(path.read_text())):
            unresolved += [f"{path.relative_to(PACKAGE.parent).as_posix()}:{line}: {target}"
                           for target in ROLE.findall(text) if not _resolves(target, module)]
    assert not unresolved, "references of docstrings that name nothing:\n" + "\n".join(unresolved)
