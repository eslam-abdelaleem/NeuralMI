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
from tests.characterisation.record import SNAPSHOT, differences, fingerprint, run_case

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


@pytest.mark.parametrize('name', list(CASES))
def test_a_case_gives_the_numbers_of_the_snapshot(name):
    snapshot = _snapshot()
    if snapshot['fingerprint'] != fingerprint():
        pytest.skip(f"the snapshot holds the numbers of {snapshot['fingerprint']}. This machine is "
                    f"{fingerprint()}. Numbers are compared only on the machine of the snapshot.")
    if name not in snapshot['cases']:
        pytest.fail(f'the snapshot has no numbers for {name}. Write it again with `{RECORD}`.')
    lines = differences(snapshot['cases'][name], run_case(name))
    assert not lines, f'{name} gives other numbers than the snapshot:\n' + '\n'.join(lines[:20])
