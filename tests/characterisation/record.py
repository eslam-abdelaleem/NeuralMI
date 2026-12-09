"""Record the characterisation snapshot, or check that the cases repeat their numbers.

    python -m tests.characterisation.record            # write snapshot.json
    python -m tests.characterisation.record --twice    # run every case twice and list the cases that differ

The snapshot stores, for each case of `cases.py`, the mode of the result, the sorted column names of
`dataframe` and of `runs`, every column of both tables whose values are numbers or text, the entries of
`details`, and the shape and the sums of every returned embedding. The entries of `details` include the
table of every network of a rigorous ladder. The snapshot also stores a fingerprint of the machine: the
platform and the versions of Python, torch and numpy. Training amplifies the rounding differences between
machines, so `tests/test_characterisation.py` compares numbers only on a machine with the same fingerprint.

Every case runs with one thread in torch, and a pool of workers gives each worker one thread. The number of
threads can change the order of a sum, so the test runs every case in the same way.

Write the snapshot again only in a step that changes a number on purpose, a step with a field **Numbers**
in the plan. That step lists the cases whose numbers changed in its commit message.
"""
import contextlib
import json
import math
import os
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tests.characterisation.cases import CASES

SNAPSHOT = Path(__file__).with_name('snapshot.json')

# A value is equal to the snapshot when it lies within this relative tolerance (step S-02 of the plan). The
# absolute tolerance lets a value of zero match a value that differs from zero by rounding only.
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-12

# An array with more values than this is stored as its shape and its sums.
LARGEST_STORED_ARRAY = 400


def fingerprint():
    """The platform and the versions that the numbers of a snapshot depend on."""
    return {'platform': f'{platform.system()} {platform.machine()}', 'python': platform.python_version(),
            'torch': torch.__version__, 'numpy': np.__version__}


@contextlib.contextmanager
def _one_thread():
    """Run with one thread in torch, and give each worker of a pool one thread too."""
    threads, omp = torch.get_num_threads(), os.environ.get('OMP_NUM_THREADS')
    torch.set_num_threads(1)
    os.environ['OMP_NUM_THREADS'] = '1'
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        if omp is None:
            os.environ.pop('OMP_NUM_THREADS', None)
        else:
            os.environ['OMP_NUM_THREADS'] = omp


def _array(values):
    """An array of numbers as a flat list, or as its shape and its sums when it is large."""
    array = np.asarray(values, dtype=float)
    if array.size <= LARGEST_STORED_ARRAY:
        return [float(v) for v in array.ravel()]
    return {'shape': list(array.shape), 'sum': float(array.sum()), 'abs_sum': float(np.abs(array).sum())}


def _value(value):
    """A value of a table or of `details` in a form that JSON stores, or None when it is no number or text."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, (list, tuple, np.ndarray)):
        try:
            return _array(value)
        except (TypeError, ValueError):
            return None
    return None


def _table(table):
    """The columns of a table whose values are all numbers, text, arrays of numbers or missing."""
    columns = {}
    for name in sorted(table.columns):
        values = [_value(v) for v in table[name].tolist()]
        if any(v is None for v, raw in zip(values, table[name].tolist()) if raw is not None):
            continue
        columns[name] = values
    return columns


def _details(entry, prefix, out):
    """The entries of one configuration of `details`: its scalars and arrays, the dictionaries that it holds,
    and the columns of its tables, such as the table of every network of a rigorous ladder. An entry that is
    none of these is stored as the name of its type, so that the snapshot still records that it exists."""
    for key, value in entry.items():
        name = f'{prefix}.{key}'
        if key == 'embeddings':
            continue
        if isinstance(value, dict):
            _details(value, name, out)
        elif isinstance(value, pd.DataFrame):
            out.update({f'{name}.{column}': values for column, values in _table(value).items()})
        else:
            stored = _value(value)
            out[name] = stored if stored is not None or value is None else f'<{type(value).__name__}>'


def _embeddings(details):
    """The shape and the sums of every returned embedding, by configuration, repeat and name."""
    out = {}
    for config_id, entry in details.items():
        for repeat, arrays in (entry.get('embeddings') or {}).items():
            for name, array in arrays.items():
                array = np.asarray(array.detach().cpu() if isinstance(array, torch.Tensor) else array, dtype=float)
                out[f'{config_id}.{repeat}.{name}'] = {'shape': list(array.shape), 'sum': float(array.sum()),
                                                       'abs_sum': float(np.abs(array).sum())}
    return out


def numbers_of(result):
    """Everything that the snapshot stores of one result."""
    details = {}
    for config_id, entry in result.details.items():
        _details(entry, str(config_id), details)
    return {
        'mode': result.mode,
        'columns': {name: sorted(getattr(result, name).columns) for name in ('dataframe', 'runs')
                    if getattr(result, name) is not None},
        'tables': {f'{name}.{column}': values for name in ('dataframe', 'runs') if getattr(result, name) is not None
                   for column, values in _table(getattr(result, name)).items()},
        'details': details,
        'embeddings': _embeddings(result.details),
    }


def run_result(name):
    """Run one case with one thread and without its warnings, and return its result."""
    with _one_thread(), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return CASES[name]()


def run_case(name):
    """Run one case and return what the snapshot stores of it."""
    return numbers_of(run_result(name))


def _equal(expected, actual):
    if isinstance(expected, float) and isinstance(actual, (int, float)) and not isinstance(actual, bool):
        if math.isnan(expected):
            return math.isnan(actual)
        return math.isclose(expected, actual, rel_tol=RELATIVE_TOLERANCE, abs_tol=ABSOLUTE_TOLERANCE)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(_equal(e, a) for e, a in zip(expected, actual))
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected) != set(actual):
            return False
        if 'abs_sum' in expected:
            # A sum near zero is compared on the scale of the values that it adds.
            scale = RELATIVE_TOLERANCE * max(expected['abs_sum'], ABSOLUTE_TOLERANCE)
            return (expected['shape'] == actual['shape'] and abs(expected['sum'] - actual['sum']) <= scale
                    and _equal(expected['abs_sum'], actual['abs_sum']))
        return all(_equal(expected[k], actual[k]) for k in expected)
    return expected == actual


def differences(expected, actual):
    """The parts of one case whose values differ from the snapshot, one line each."""
    lines = []
    for part in ('mode', 'columns'):
        if expected[part] != actual[part]:
            lines.append(f'{part}: the snapshot has {expected[part]}, this run gives {actual[part]}')
    for part in ('tables', 'details', 'embeddings'):
        one, two = expected[part], actual[part]
        for key in sorted(set(one) | set(two)):
            if key not in two:
                lines.append(f'{part} {key}: in the snapshot only')
            elif key not in one:
                lines.append(f'{part} {key}: in this run only')
            elif not _equal(one[key], two[key]):
                lines.append(f'{part} {key}: the snapshot has {str(one[key])[:120]}, '
                             f'this run gives {str(two[key])[:120]}')
    return lines


def _write():
    cases = {}
    for name in CASES:
        cases[name] = run_case(name)
        print(f'recorded  {name}', flush=True)
    snapshot = {'fingerprint': fingerprint(), 'cases': cases}
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1, sort_keys=True) + '\n')
    print(f'{len(cases)} cases written to {SNAPSHOT}')


def _twice():
    first = {name: run_case(name) for name in CASES}
    differ = 0
    for name in CASES:
        lines = differences(first[name], run_case(name))
        differ += bool(lines)
        for line in lines[:5]:
            print(f'DIFFERS  {name}: {line}')
    print(f'{differ} of {len(CASES)} cases differ between two runs in one process')
    return 1 if differ else 0


if __name__ == '__main__':
    sys.exit(_twice() if '--twice' in sys.argv[1:] else _write())
