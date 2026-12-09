"""The characterisation check: every case of `tests/characterisation/cases.py` gives the numbers of the stored
snapshot, within a relative tolerance of 1e-6.

A step that only moves or merges code must leave every number where it was. The oracle tests allow a
tolerance, so they cannot show this. The snapshot holds the numbers of one machine. Training amplifies the
rounding differences between machines, so the comparison skips on a machine with another platform or with
another version of Python, torch or numpy. `python -m tests.characterisation.record` writes the snapshot.
"""
import json

import pytest

from tests.characterisation.cases import CASES
from tests.characterisation.record import SNAPSHOT, differences, fingerprint, numbers_of, run_result

RECORD = 'python -m tests.characterisation.record'


def _snapshot():
    if not SNAPSHOT.exists():
        pytest.fail(f'{SNAPSHOT.name} does not exist. Write it with `{RECORD}`.')
    return json.loads(SNAPSHOT.read_text())


def test_the_snapshot_has_every_case_and_no_other():
    stored = set(_snapshot()['cases'])
    assert stored == set(CASES), (
        f'cases without a snapshot: {sorted(set(CASES) - stored)}. Snapshots without a case: '
        f'{sorted(stored - set(CASES))}. Write the snapshot again with `{RECORD}`.')


def _readable(result):
    """Every key of the tables of ``result`` that ``result.get`` reads without an error."""
    candidates = set(result.dataframe.columns if result.dataframe is not None else ()) | set(
        result.repeats.columns if result.repeats is not None else ())
    for entry in result.details.values():
        candidates |= set(entry)
        for embedding in (entry.get('embeddings') or {}).values():
            candidates |= set(embedding)
    readable = set()
    for key in candidates:
        try:
            result.get(key)
        except ValueError:
            continue
        readable.add(key)
    return readable


@pytest.mark.parametrize('name', list(CASES))
def test_a_case_gives_the_numbers_of_the_snapshot(name):
    """Each case also checks that result.keys() lists exactly the keys that result.get reads (A-07)."""
    snapshot = _snapshot()
    result = run_result(name)
    assert set(result.keys()) == _readable(result), name
    if snapshot['fingerprint'] != fingerprint():
        pytest.skip(f"the snapshot holds the numbers of {snapshot['fingerprint']}. This machine is "
                    f"{fingerprint()}. Numbers are compared only on the machine of the snapshot.")
    if name not in snapshot['cases']:
        pytest.fail(f'the snapshot has no numbers for {name}. Write it again with `{RECORD}`.')
    lines = differences(snapshot['cases'][name], numbers_of(result))
    assert not lines, f'{name} gives other numbers than the snapshot:\n' + '\n'.join(lines[:20])
