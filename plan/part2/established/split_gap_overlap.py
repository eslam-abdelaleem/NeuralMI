"""The warning of the blocked split against the measured overlap of a held-out row with a training row (F-21).

Rows start `step` samples apart and cover `window` samples. With the random window offset, a training row of an
epoch starts up to step - 1 samples later, and a held-out row does not move. The script makes one held-out block
of ten rows among 60 rows with `create_blocked_split`, reads the number that the warning gives and counts the
largest number of samples that a training row shares with a held-out row.

Run it with `python plan/part2/established/split_gap_overlap.py 2>/dev/null`. It takes a few seconds.

Output on 10 Dec 2026 (commit f2a49a2, CPU):

    rows                               offset  gap rows | the warning says they share up to | measured largest overlap | training rows
    window 5, a row every 5 samples    off     0        | 5                                 | 0                        | 50
    window 5, a row every 5 samples    off     1        | no warning                        | 0                        | 48
    window 5, a row every 5 samples    off     2        | no warning                        | 0                        | 46
    window 5, a row every 5 samples    off     4        | no warning                        | 0                        | 42
    window 5, a row every 5 samples    off     5        | no warning                        | 0                        | 40
    window 5, a row every 5 samples    on      0        | 10                                | 4                        | 50
    window 5, a row every 5 samples    on      1        | 5                                 | 0                        | 48
    window 5, a row every 5 samples    on      2        | no warning                        | 0                        | 46
    window 5, a row every 5 samples    on      4        | no warning                        | 0                        | 42
    window 5, a row every 5 samples    on      5        | no warning                        | 0                        | 40
    window 5, a row every sample       off     0        | 5                                 | 4                        | 50
    window 5, a row every sample       off     1        | 4                                 | 3                        | 48
    window 5, a row every sample       off     2        | 3                                 | 2                        | 46
    window 5, a row every sample       off     4        | 1                                 | 0                        | 42
    window 5, a row every sample       off     5        | no warning                        | 0                        | 40
    window 5, a row every sample       on      0        | 6                                 | 4                        | 50
    window 5, a row every sample       on      1        | 5                                 | 3                        | 48
    window 5, a row every sample       on      2        | 4                                 | 2                        | 46
    window 5, a row every sample       on      4        | 2                                 | 0                        | 42
    window 5, a row every sample       on      5        | 1                                 | 0                        | 40
    window 10, a row every 2 samples   off     0        | 10                                | 8                        | 50
    window 10, a row every 2 samples   off     1        | 8                                 | 6                        | 48
    window 10, a row every 2 samples   off     2        | 6                                 | 4                        | 46
    window 10, a row every 2 samples   off     4        | 2                                 | 0                        | 42
    window 10, a row every 2 samples   off     5        | no warning                        | 0                        | 40
    window 10, a row every 2 samples   on      0        | 12                                | 9                        | 50
    window 10, a row every 2 samples   on      1        | 10                                | 7                        | 48
    window 10, a row every 2 samples   on      2        | 8                                 | 5                        | 46
    window 10, a row every 2 samples   on      4        | 4                                 | 1                        | 42
    window 10, a row every 2 samples   on      5        | 2                                 | 0                        | 40
"""
import re, warnings
import numpy as np
from neural_mi.training.split import create_blocked_split

def measured(train, test, step, window, moves):
    offsets = range(step) if moves else [0]
    worst = 0
    held = [set(range(r * step, r * step + window)) for r in test]
    for o in offsets:
        for r in train:
            row = set(range(r * step + o, r * step + o + window))
            worst = max(worst, max(len(row & h) for h in held))
    return worst

def case(n, step, window, moves, gap_rows, block=10):
    span = window + (step if moves else 0)          # what a training row can cover over the epochs
    frac, k = 1 - block / n, 1                      # one held-out block of `block` rows
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        train, test = create_blocked_split(n, frac, k, rng=np.random.RandomState(0), gap_fraction=gap_rows / block,
                                           span=float(span), step=float(step))
    said = [re.search(r'can share\s+up to ([\d.]+)', str(c.message).replace('\n', ' ')) for c in caught if 'Blocked split' in str(c.message)]
    said = said[0].group(1) if said and said[0] else 'no warning'
    return said, measured(train, test, step, window, moves), len(train), len(test)

print(f"{'rows':34s} {'offset':7s} {'gap rows':8s} | {'the warning says they share up to':33s} | measured largest overlap | training rows")
for label, step, window in (('window 5, a row every 5 samples', 5, 5), ('window 5, a row every sample', 1, 5), ('window 10, a row every 2 samples', 2, 10)):
    for moves in (False, True):
        for gap in (0, 1, 2, 4, 5):
            said, real, n_train, n_test = case(60, step, window, moves, gap)
            print(f"{label:34s} {'on' if moves else 'off':7s} {gap:<8d} | {said:33s} | {real:<24d} | {n_train}")
