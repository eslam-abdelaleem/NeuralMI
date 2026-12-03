"""With `shift_windows` on, does a continuous stream on the grid in time keep its recorded values?

`shift_windows` is on by default. On the grid in time, each epoch draws one offset inside one step
and windows every stream again at the rows' starts plus that offset (`GridShifter`, data/plan.py).
This script reads what the training rows then contain.

Two continuous streams of white noise at 100 Hz, where Y starts 0.25 s after X. The starts differ,
so the plan takes the grid in time. The grid starts at 0.25 s, on a sample of both streams, and the
step of 0.1 s is 10 samples of each. The unmoved rows therefore sit exactly on the samples.

The control is the same pair with both streams starting together. That plan is cut by sample
number, and its rows move by whole samples (`BundleShifter`, data/shift_windowing.py).

Result on 3 Dec 2026 (commit b712070, CPU):

    Y starts 0.25 s late -> route grid, 596 rows of 10 samples
      unmoved rows: 100.0 % of the values of X are recorded values, variance 1.002 of the recording
      200 drawn offsets: 0 of them left the rows on the samples
      moved rows: 0.0 % of the values of X are recorded values on average, variance 0.689 of the recording
    both start together -> route unfold, 599 rows of 10 samples
      unmoved rows: 100.0 % of the values of X are recorded values, variance 1.001 of the recording
      200 drawn offsets: 200 of them left the rows on the samples
      moved rows: 100.0 % of the values of X are recorded values on average, variance 1.001 of the recording
    a call of run() on the late pair: 20 offsets drawn while it trained, 0 of them on the samples

So the training rows of a default call on the grid in time are interpolated in every epoch, also
when the grid sits on the samples. White noise read at a random place between two samples keeps
two thirds of its variance on average. The rows that give the estimate are the unmoved ones.
"""
import warnings
from collections import OrderedDict

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.data import plan as plan_module
from neural_mi.data.plan import RowPlan, resolve_stream

RATE, WINDOW, LATE = 100.0, 0.1, 0.25


def streams():
    rng = np.random.default_rng(0)
    n = 6000
    x = rng.standard_normal((n, 1))
    y = x + rng.standard_normal((n, 1))
    tx = np.arange(n) / RATE
    late = int(round(LATE * RATE))
    return x, tx, y[late:], tx[late:]


def share_recorded(windows, recorded):
    """The share of the values of the rows that are values of the recording."""
    return float(np.isin(windows.ravel(), recorded.astype(np.float32).ravel()).mean())


def read_rows(label, x, tx, y, ty):
    params = {'window_size': WINDOW}
    plan = RowPlan(OrderedDict(x=resolve_stream(x, tx, 'continuous', params),
                               y=resolve_stream(y, ty, 'continuous', params)), shift=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rows = plan.rows()
    shifter = rows['shifter']
    base = rows['windows']['x'].numpy()
    print(f"{label} -> route {plan.route}, {base.shape[0]} rows of {base.shape[-1]} samples")
    print(f"  unmoved rows: {100 * share_recorded(base, x):.1f} % of the values of X are recorded values, "
          f"variance {base.var() / x.var():.3f} of the recording")
    # The grid in time draws its offset in seconds, and the route by sample number draws it in samples.
    in_samples = RATE if plan.route == 'grid' else 1.0
    generator = torch.Generator().manual_seed(0)
    shares, variances, on_samples = [], [], 0
    for _ in range(200):
        shift = shifter.random_shift(generator)
        moved = shifter.windows_at(shift)['x'].numpy()
        shares.append(share_recorded(moved, x))
        variances.append(moved.var() / x.var())
        on_samples += on_a_sample(float(shift) * in_samples)
    print(f"  200 drawn offsets: {on_samples} of them left the rows on the samples")
    print(f"  moved rows: {100 * np.mean(shares):.1f} % of the values of X are recorded values on average, "
          f"variance {np.mean(variances):.3f} of the recording")


def on_a_sample(offset_in_samples):
    part = offset_in_samples % 1.0
    return int(np.isclose(part, 0.0) or np.isclose(part, 1.0))


def main():
    x, tx, y, ty = streams()
    read_rows(f"Y starts {LATE} s late", x, tx, y, ty)
    read_rows("both start together", x, tx, x + np.random.default_rng(2).standard_normal(x.shape), tx)

    # The same through the public call: the offsets that a default call draws while it trains.
    drawn = []
    original = plan_module.GridShifter.windows_at

    def recording_windows_at(self, shift):
        drawn.append(float(shift))
        return original(self, shift)

    plan_module.GridShifter.windows_at = recording_windows_at
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            nmi.run(x, y, processing=nmi.Processing(x='continuous', x_params={'window_size': WINDOW},
                                                    x_time=tx, y_time=ty),
                    training=nmi.Training(n_epochs=20, patience=20), seed=0, show_progress=False,
                    verbose=False, device='cpu')
    finally:
        plan_module.GridShifter.windows_at = original
    moving = [s for s in drawn if s]
    on = sum(on_a_sample(s * RATE) for s in moving)
    print(f"a call of run() on the late pair: {len(moving)} offsets drawn while it trained, "
          f"{on} of them on the samples")


if __name__ == '__main__':
    main()
