"""What does a quantity over time read inside a hole of a continuous recording, and at its end?

A quantity that is defined by time offsets counts rows, so with `processing=` every stream is put
on a grid whose rows are one time step wide (`one_step_series`, analysis/offsets.py). No window is
dropped on this route, because a dropped row would change what an offset means (`grid_rows`).
This script reads what the rows then contain.

Part 1. White noise at 100 Hz with a clock, where 40 samples are missing after sample 800.
Part 2. Recordings without a hole, at four rates and two lengths, with a clock and with a
`sample_rate`.

Result on 4 Dec 2026 (commit 146f6e7, CPU):

    a hole of 40 samples: 2000 samples recorded, 2040 rows in the series
      rows that are no recorded value: 800 to 839, 2039 to 2039
      the 40 rows of the hole lie on the straight line between the samples around it: True
      the last row is 0, and the last sample is 0.369
      warnings: 0
      one call of active_information_storage on this recording: 0 warnings that name a gap, a hole or padding
    no hole, the last row of the series against the last sample:
      100 Hz, 2000 samples: clock replaced by 0.0, sample_rate replaced by 0.0
      100 Hz, 3001 samples: clock kept, sample_rate kept
      30 Hz, 2000 samples: clock kept, sample_rate kept
      30 Hz, 3001 samples: clock kept, sample_rate kept
      1000 Hz, 2000 samples: clock kept, sample_rate kept
      1000 Hz, 3001 samples: clock kept, sample_rate kept
      25 Hz, 2000 samples: clock replaced by 0.0, sample_rate replaced by 0.0
      25 Hz, 3001 samples: clock kept, sample_rate kept

So a quantity over time trains on 40 rows that were never recorded, and no message says so. The
last sample of a recording can also be replaced by a zero. The time of the last row is computed
as a start plus a number of steps, and rounding can put it just after the last time stamp, where
the dataset pads with zeros (data/temporal.py, `move_data_to_windows`). The rule that a window
contains recorded samples only removes both: the rows of the hole do not exist, and the last row
takes its nearest sample.
"""
import warnings
from collections import OrderedDict

import numpy as np

import neural_mi as nmi
from neural_mi.analysis.offsets import one_step_series

RATE, N, HOLE_AT, HOLE = 100.0, 2000, 800, 40


def series_of(x, **spec):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rows = one_step_series(OrderedDict(x=dict(data=x, processor_type='continuous', **spec)), 'this script')
    s = np.asarray(rows['x']).reshape(-1)
    return s, np.isin(s, x.astype(np.float32).ravel()), caught


def with_a_hole():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((N, 1))
    t = np.arange(N) / RATE
    t[HOLE_AT:] += HOLE / RATE
    s, recorded, caught = series_of(x, time=t, processor_params={'window_size': 1.0 / RATE})
    idx = np.flatnonzero(~recorded)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    a, b = float(x[HOLE_AT - 1, 0]), float(x[HOLE_AT, 0])
    line = a + (b - a) * np.arange(1, HOLE + 1) / (HOLE + 1)
    print(f"a hole of {HOLE} samples: {N} samples recorded, {len(s)} rows in the series")
    print("  rows that are no recorded value:", ', '.join(f"{r[0]} to {r[-1]}" for r in runs))
    print("  the 40 rows of the hole lie on the straight line between the samples around it:",
          bool(np.allclose(s[HOLE_AT:HOLE_AT + HOLE], line, atol=1e-5)))
    print(f"  the last row is {s[-1]:.3g}, and the last sample is {x[-1, 0]:.3g}")
    print("  warnings:", len(caught))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.active_information_storage(
            x, k=3,
            processing=nmi.Processing(x='continuous', x_time=t, x_params={'window_size': 1.0 / RATE}),
            model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
            training=nmi.Training(n_epochs=1, patience=1), seed=0, show_progress=False, verbose=False)
    about = [w for w in caught if any(word in str(w.message).lower() for word in ('gap', 'hole', 'pad', 'interpol'))]
    print(f"  one call of active_information_storage on this recording: {len(about)} warnings that name "
          f"a gap, a hole or padding")


def without_a_hole():
    rng = np.random.default_rng(0)
    print("no hole, the last row of the series against the last sample:")
    for rate in (100.0, 30.0, 1000.0, 25.0):
        for n in (2000, 3001):
            x = rng.standard_normal((n, 1))
            found = []
            for label, spec in (
                    ('clock', dict(time=np.arange(n) / rate, processor_params={'window_size': 1.0 / rate})),
                    ('sample_rate', dict(time=None, processor_params={'window_size': 1.0 / rate,
                                                                      'sample_rate': rate}))):
                s, _, _ = series_of(x, **spec)
                kept = bool(np.isclose(s[-1], x[-1, 0]))
                found.append(f"{label} {'kept' if kept else f'replaced by {s[-1]:.1f}'}")
            print(f"  {rate:g} Hz, {n} samples: " + ', '.join(found))


if __name__ == '__main__':
    with_a_hole()
    without_a_hole()
