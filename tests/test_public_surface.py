"""The public surface of the package is the one recorded in `tests/public_surface.txt`.

The surface is what a user of `neural_mi` can name: the names in `neural_mi.__all__`, the parameters of each
public function with their defaults, the fields of each public dataclass with their defaults, and the parameters of
a class of settings that is no dataclass (`Estimator`). The test builds
this text from the package and compares it with the file. A change of the surface that is meant writes the file
again, so that the diff of the file shows the change:

    python -m tests.test_public_surface
"""
import dataclasses
import difflib
import inspect
import types
from pathlib import Path

import neural_mi
from neural_mi import places

SURFACE = Path(__file__).with_name('public_surface.txt')
WRITE = 'python -m tests.test_public_surface'

HEADER = f"""\
# The public surface of neural_mi, one parameter or field per line. tests/test_public_surface.py builds this
# text from the package and compares it with this file. Write the file again with
# `{WRITE}`.
"""


def _kind(value):
    if isinstance(value, types.ModuleType):
        return 'module'
    if dataclasses.is_dataclass(value):
        return 'dataclass'
    if inspect.isclass(value):
        return 'class'
    if callable(value):
        return 'function'
    return type(value).__name__


def _parameters(function):
    """The parameters of a function without their annotations, with `*` and `/` where Python writes them."""
    parameters = list(inspect.signature(function).parameters.values())
    lines, keywords_only = [], False
    for i, parameter in enumerate(parameters):
        if parameter.kind is parameter.KEYWORD_ONLY and not keywords_only:
            lines.append('*')
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.KEYWORD_ONLY):
            keywords_only = True
        lines.append(str(parameter.replace(annotation=parameter.empty)))
        if parameter.kind is parameter.POSITIONAL_ONLY and (
                i + 1 == len(parameters) or parameters[i + 1].kind is not parameter.POSITIONAL_ONLY):
            lines.append('/')
    return lines


def _fields(cls):
    """The fields of a dataclass with their defaults."""
    lines = []
    for field in dataclasses.fields(cls):
        if field.default is not dataclasses.MISSING:
            lines.append(f'{field.name}={field.default!r}')
        elif field.default_factory is not dataclasses.MISSING:
            lines.append(f'{field.name}={field.default_factory.__name__}()')
        else:
            lines.append(field.name)
    return lines


def surface_text():
    """The public surface of the package as the text of `tests/public_surface.txt`."""
    names = sorted(neural_mi.__all__)
    values = {name: getattr(neural_mi, name) for name in names}
    lines = [HEADER, 'names']
    lines += [f'  {name} ({_kind(values[name])})' for name in names]
    lines.append('\nfunctions')
    for name in names:
        if _kind(values[name]) == 'function':
            lines.append(f'  {name}(')
            lines += [f'    {line}' for line in _parameters(values[name])]
            lines.append('  )')
    lines.append('\ndataclasses')
    for name in names:
        if _kind(values[name]) == 'dataclass':
            lines.append(f'  {name}')
            lines += [f'    {line}' for line in _fields(values[name])]
    lines.append('\nclasses of settings that are no dataclass')
    for name in names:
        if name in places.CLASSES and _kind(values[name]) == 'class':
            lines.append(f'  {name}(')
            lines += [f'    {line}' for line in _parameters(values[name])]
            lines.append('  )')
    return '\n'.join(lines) + '\n'


def test_the_public_surface_is_the_recorded_one():
    recorded = SURFACE.read_text() if SURFACE.exists() else ''
    current = surface_text()
    diff = list(difflib.unified_diff(recorded.splitlines(), current.splitlines(), 'tests/public_surface.txt',
                                     'the package', lineterm='', n=1))
    assert not diff, (f"the public surface of the package differs from tests/public_surface.txt. If the change is "
                      f"meant, write the file again with `{WRITE}`.\n" + '\n'.join(diff[:80]))


def test_the_package_exports_the_fourteen_functions_and_no_run():
    """Each quantity and each measurement is a function of its own (A-13). The engine that they call is no part of
    the surface."""
    from neural_mi.places import FUNCTIONS
    assert len(FUNCTIONS) == 14 and all(name in neural_mi.__all__ for name in FUNCTIONS)
    assert 'run' not in neural_mi.__all__ and not hasattr(neural_mi, 'run')


if __name__ == '__main__':
    SURFACE.write_text(surface_text())
    print(f'written to {SURFACE}')
