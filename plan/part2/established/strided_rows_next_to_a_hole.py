"""How many strided rows that shift a quantity over time keeps next to missing rows, in two ways.

Rows that a `stride` thins and that shift are built at every step, in groups of `stride` rows, one for each
phase. The builder of W-14 kept a group only when every one of its rows read no missing row (whole groups). The
owner chose on 8 Dec 2026 to keep a group when its unmoved row reads no missing row. A phase whose moved row reads
a missing row then holds the unmoved row (W-14 h2, `offsets._rows_left`). The script counts the groups that each
way keeps for storage over a history of 3 rows with `stride=3` on 20 000 steps. The third column gives the share
of the kept rows that move at phases 1 and 2 under the new way. The count of the new way comes from the library.

Result on 8 Dec 2026 (W-14 h2, CPU):

ten holes, 10 % missing: groups 6665; whole groups keep 5982 (89.8%); the new way keeps 5989 (89.9%) and moves 99.9% of them at phases 1 and 2
single samples, 1 % missing: groups 6665; whole groups keep 6280 (94.2%); the new way keeps 6397 (96.0%) and moves 98.6% of them at phases 1 and 2
single samples, 5 % missing: groups 6665; whole groups keep 4924 (73.9%); the new way keeps 5437 (81.6%) and moves 92.8% of them at phases 1 and 2
"""
import numpy as np

from neural_mi.data.offsets import _reads, _rows_left, _touches

n, stride = 20000, 3
spec = {'A': [('x', s) for s in range(-3, 0)], 'B': [('x', 0)]}
read = _reads({g: list(spec.get(g) or []) for g in ('A', 'B', 'C')})
start, n_positions = 3, n - 3
for label, share in (('ten holes, 10 % missing', None), ('single samples, 1 % missing', 0.01),
                     ('single samples, 5 % missing', 0.05)):
    rng = np.random.default_rng(0)
    if share is None:
        marks = np.zeros(n, dtype=bool)
        for i in range(10):
            first = int((i + 0.5) * n / 10)
            marks[first:first + 200] = True
    else:
        marks = rng.random(n) < share
    touches = _touches(read, {'x': marks}, start, n_positions)
    n_groups = n_positions // stride
    whole = int((~touches[:n_groups * stride].reshape(n_groups, stride).any(axis=1)).sum())
    positions, total, kept = _rows_left(touches, 1, stride)
    by_phase = positions.reshape(kept, stride)
    moves = float(np.mean(by_phase[:, 1:] != by_phase[:, :1]))
    print(f"{label}: groups {total}; whole groups keep {whole} ({whole / total:.1%}); the new way keeps {kept} "
          f"({kept / total:.1%}) and moves {moves:.1%} of them at phases 1 and 2")
