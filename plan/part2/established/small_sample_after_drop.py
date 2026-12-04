"""Does the small-sample warning count the windows that are left after a drop?

The owner agreed on 4 Dec 2026 that the small-sample warning names a drop of windows. The owner
expected that the library has this warning after a drop automatically. This script runs the
library of today on two continuous streams of 26 seconds at 100 Hz with windows of 10 samples.
Both streams have one pause of 7 seconds in the middle. The pause covers 70 windows.

The warning counts the 189 windows that are left, so it follows a drop of windows without new
code. Its text does not say that windows were dropped.

The run trains a network for two epochs. The table of the runs of a KSG result has no columns
for the windows that were built and kept.

Run `python plan/part2/established/small_sample_after_drop.py` (about 6 seconds).

Result on 4 Dec 2026 (commit 8bb2df9):

windows that the run reports as built and as kept: 259 and 189
the warning: Only 189 windows reach the estimator, which is fewer than Training(small_sample=200).
"""
import warnings

import numpy as np

import neural_mi as nmi

RATE, N_SAMPLES, WINDOW = 100.0, 2600, 0.1


def main():
    rng = np.random.default_rng(0)
    t = np.arange(N_SAMPLES) / RATE
    recorded = np.ones(N_SAMPLES, dtype=bool)
    recorded[800:1500] = False                              # a pause of 7 seconds in both streams
    signal = rng.standard_normal(N_SAMPLES)
    x = (signal + rng.standard_normal(N_SAMPLES))[recorded][:, None].astype(np.float32)
    y = (signal + rng.standard_normal(N_SAMPLES))[recorded][:, None].astype(np.float32)
    stamps = t[recorded]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.run(x, y, training=nmi.Training(n_epochs=2), seed=0, verbose=False, show_progress=False,
                         processing=nmi.Processing(x='continuous', x_time=stamps, x_params={'window_size': WINDOW},
                                                   y='continuous', y_time=stamps, y_params={'window_size': WINDOW}))
    run = result.runs.iloc[0]
    print(f"windows that the run reports as built and as kept: {int(run['n_windows_built'])} and "
          f"{int(run['n_windows_retained'])}")
    small = [str(w.message) for w in caught if 'reach the estimator' in str(w.message)]
    assert len(small) == 1, [str(w.message)[:80] for w in caught]
    print(f"the warning: {small[0].split('). ')[0]}).")


if __name__ == '__main__':
    main()
