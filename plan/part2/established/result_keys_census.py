"""N-06: which keys of the results still have their old names.

Reads the tables of `plan/part2/names.md` ("The keys of a result", Today -> After) and the keys that the snapshot
of the characterisation cases stores (`tests/characterisation/snapshot.json`): the columns of `dataframe` and of
`runs`, and every segment of a path of `details`. Also the public attributes of `Results`. Prints, for each table
row, where the old name and the new name occur.
Run `python plan/part2/established/result_keys_census.py` from the root of the repository.

Result on 9 Dec 2026, after N-06 part 2 (commit 732d189):

    74 rows. 0 old names found, 70 new names found, 4 in neither.
    IN NEITHER: mode -> quantity (gone since A-07), params -> settings (an attribute of each result, which
    the census does not list), spectral_metrics_history and embeddings_at_bound (no case of the snapshot
    asks for them).
"""
import json
import pathlib
import re

text = pathlib.Path('plan/part2/names.md').read_text()
section = text[text.index('## The keys of a result'):text.index('## Suggestions that are more than a name')]
rows = re.findall(r'^\| `([^`]+)` \| `([^`]+)` \|', section, flags=re.M)

snapshot = json.loads(pathlib.Path('tests/characterisation/snapshot.json').read_text())
found = {}
for case, record in snapshot['cases'].items():
    for table, columns in record.get('columns', {}).items():
        for c in columns:
            found.setdefault(c, set()).add(f'{table} column')
    for path in record.get('details', {}):
        for segment in path.split('.')[1:]:
            found.setdefault(segment, set()).add('details')

import neural_mi  # noqa: E402
from neural_mi.results import Results  # noqa: E402
for name in dir(Results):
    if not name.startswith('_'):
        found.setdefault(name, set()).add('Results attribute')

todo, done, absent = [], [], []
for today, after in rows:
    old, new = found.get(today), found.get(after)
    if old:
        todo.append((today, after, sorted(old)))
    elif new:
        done.append((today, after))
    else:
        absent.append((today, after))
print(f"{len(rows)} rows. {len(todo)} old names found, {len(done)} new names found, {len(absent)} in neither.\n")
print('OLD NAMES STILL IN THE RESULTS:')
for today, after, where in todo:
    print(f"  {today:32s} -> {after:36s} {', '.join(where)}")
print('\nIN NEITHER (not in the snapshot cases):')
for today, after in absent:
    print(f"  {today:32s} -> {after}")
