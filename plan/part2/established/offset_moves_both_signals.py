"""Which signal moves when a call moves its windows (`Training(use_random_window_offset=True)`, the default).

The owner said on 11 Dec 2026 that the offset is meant to move both signals together, as an augmentation of the
training, and that a move of one signal against the other destroys the information. This script checks what the
library does.

Part 1 builds the moved rows of signals whose samples hold their own number. It trains nothing.

Part 2 repeats the two tests of step F-35 (`dimension_and_precision.py`, part 3). There Y had one sample for each
window. The part runs each test again in the other order of the two signals, and with the same Y written on a
clock that is fine enough to follow the offset.

Part 3 runs two recordings without events, with X at 100 Hz and Y at 20 Hz. In the first, Y is the mean of the
five samples of X of its own period. In the second, X and Y read one slow process. The exact values follow from
the covariance. Each line gives the estimate, the held-out value, the diagnosis of the curve and the number of
rows that the call read.

Part 4 runs `nmi.coding_precision` on the spike times of part 2 with the default offset.

Part 5 repeats three calls over several seeds. Its first line has one clock. Its other two lines have two
clocks. Their third column lets both signals move by whole samples of both, through a wrapper around
`BundleShifter.random_shift` that changes no file of the library. Each cell gives the mean with the lowest and the
highest value.

Run it with `python plan/part2/established/offset_moves_both_signals.py 2>/dev/null`. It takes about ten minutes.
Step F-35 changed part 1 on 14 Dec 2026. A plan whose only offset is 0 keeps no shifter since that step, so the
script gives the plan one to read its moved rows, and the line says when the plan does not move its rows.
`python ... 1` runs part 1 alone in a few seconds. The lines below are its output of 11 Dec 2026 on commit f2a49a2
(Apple M3 Pro, CPU).

Part 1 | the moved rows. A sample of X holds its number, and a sample of Y holds the number of its period of 50 ms
X at 100 Hz, Y at 20 Hz | route 'unfold' | the offsets of 200 draws: [0.0, 1.0, 2.0, 3.0, 4.0] | 399 rows, and 400 without the offset
   offset 0 | row 10 of X holds the samples 50 to 54 | row 10 of Y holds period 10
   offset 1 | row 10 of X holds the samples 51 to 55 | row 10 of Y holds period 10
   offset 2 | row 10 of X holds the samples 52 to 56 | row 10 of Y holds period 10
   offset 3 | row 10 of X holds the samples 53 to 57 | row 10 of Y holds period 10
   offset 4 | row 10 of X holds the samples 54 to 58 | row 10 of Y holds period 10
Y at 20 Hz first, X at 100 Hz second | route 'unfold' | the offsets of 200 draws: [0.0] | 399 rows, and 400 without the offset
X at 100 Hz, Y written at 100 Hz | route 'unfold' | the offsets of 200 draws: [0.0, 1.0, 2.0, 3.0, 4.0] | 399 rows, and 400 without the offset
   offset 0 | row 10 of X holds the samples 50 to 54 | row 10 of Y holds period 10
   offset 2 | row 10 of X holds the samples 52 to 56 | row 10 of Y holds periods 10 (3 samples) and 11 (2 samples)
   offset 4 | row 10 of X holds the samples 54 to 58 | row 10 of Y holds periods 10 (1 samples) and 11 (4 samples)
spike times, Y at 20 Hz | route 'grid' | the offsets of 200 draws: times between 0 and 0.05 s | 399 rows, and 400 without the offset
   offset 0 | the spike of row 10 lies 25 ms after the start of its window | row 10 of Y holds period 10
   offset 0.01 | the spike of row 10 lies 15 ms after the start of its window | row 10 of Y holds period 10
   offset 0.02 | the spike of row 10 lies 5 ms after the start of its window | row 10 of Y holds period 10
   offset 0.027 | the spike of row 10 lies 48 ms after the start of its window | row 10 of Y holds period 10
   offset 0.028 | the spike of row 10 lies 47 ms after the start of its window | row 10 of Y holds period 11
   offset 0.04 | the spike of row 10 lies 35 ms after the start of its window | row 10 of Y holds period 11
spike times, Y written at 1 kHz | route 'grid' | the offsets of 200 draws: times between 0 and 0.05 s | 399 rows, and 400 without the offset
   offset 0 | the spike of row 10 lies 25 ms after the start of its window | row 10 of Y holds period 10
   offset 0.01 | the spike of row 10 lies 15 ms after the start of its window | row 10 of Y holds periods 10 (40 samples) and 11 (10 samples)
   offset 0.04 | the spike of row 10 lies 35 ms after the start of its window | row 10 of Y holds periods 10 (10 samples) and 11 (40 samples)
Part 2 | the two tests of F-35, where the place inside a window of 50 ms gives the class
a  mi(X at 100 Hz, Y at 20 Hz, window_size=0.05) | exact 2.00 | the default: 0.36 (held-out 0.35, 'not_resolved', 5999 rows) | the offset off: 1.84 (held-out 1.77, 'ok', 6000 rows)
b  the other order, mi(Y at 20 Hz, X at 100 Hz, window_size=0.05) | exact 2.00 | the default: 1.76 (held-out 1.70, 'ok', 5999 rows) | the offset off: 1.77 (held-out 1.71, 'ok', 6000 rows)
c  Y written at 100 Hz, mi(X, Y, window_size=0.05) | exact 2.00 | the default: 0.59 (held-out 0.57, 'not_resolved', 5999 rows) | the offset off: 1.84 (held-out 1.77, 'ok', 6000 rows)
d  mi(spike times, Y at 20 Hz, window_size=0.05) | exact 3.32 | the default: 0.88 (held-out 0.87, 'not_resolved', 5999 rows) | the offset off: 3.09 (held-out 3.05, 'ok', 6000 rows)
e  Y written at 1 kHz, mi(spike times, Y, window_size=0.05) | exact 3.32 | the default: 0.68 (held-out 0.66, 'not_resolved', 5999 rows) | the offset off: 3.08 (held-out 3.03, 'ok', 6000 rows)
Part 3 | recordings without events. X at 100 Hz, Y at 20 Hz
a  Y is the mean of the 5 samples of X of its period, mi(X, Y, window_size=0.05) | exact 2.00 | the default: 1.04 (held-out 1.07, 'not_resolved', 5999 rows) | the offset off: 1.95 (held-out 1.94, 'ok', 6000 rows)
b  the other order, mi(Y, X, window_size=0.05) | exact 2.00 | the default: 1.94 (held-out 1.96, 'ok', 5999 rows) | the offset off: 1.93 (held-out 1.93, 'ok', 6000 rows)
c  X and Y read one slow process, mi(X, Y, window_size=0.05) | exact 1.00 | the default: 0.89 (held-out 1.00, 'ok', 5999 rows) | the offset off: 0.95 (held-out 0.82, 'ok', 6000 rows)
d  the other order, mi(Y, X, window_size=0.05) | exact 1.00 | the default: 0.89 (held-out 1.00, 'ok', 5999 rows) | the offset off: 0.94 (held-out 0.83, 'ok', 6000 rows)
e  Y is the mean of its period, mi(X, Y, window_size=0.1) | exact 4.00 | the default: 1.91 (held-out 1.96, 'ok', 2999 rows) | the offset off: 3.89 (held-out 3.58, 'ok', 3000 rows)
Part 4 | nmi.coding_precision on the spike times of part 2 with the default offset. The right answer is 0.01
Y at 20 Hz | baseline 0.88 | level: estimate 0: 0.88 ; 0.00125: 0.88 ; 0.0025: 0.88 ; 0.005: 0.89 ; 0.01: 0.86 ; 0.02: 0.76 | coding_precision = 0.02
Y written at 1 kHz | baseline 0.68 | level: estimate 0: 0.68 ; 0.00125: 0.68 ; 0.0025: 0.68 ; 0.005: 0.69 ; 0.01: 0.67 ; 0.02: 0.64 | coding_precision = None
Part 5 | several seeds
a  one clock, white noise in time, mi(x, y, window_size=10), 5 seeds | exact 2.08 | the default: 2.06 (1.88 to 2.29), held-out 1.85 (1.47 to 2.10) | the offset off: 2.80 (2.20 to 3.13), held-out 1.16 (0.87 to 1.41)
b  X at 100 Hz, Y at 20 Hz is the mean of its period, mi(X, Y, window_size=0.1), 5 seeds | exact 4.00 | the default: 1.96 (1.56 to 2.49), held-out 1.96 (1.60 to 2.40) | the offset off: 3.90 (3.88 to 3.92), held-out 3.55 (3.49 to 3.64) | offsets of [0, 5] samples of X: 3.88 (3.84 to 3.91), held-out 3.68 (3.59 to 3.78)
c  the same signals, mi(X, Y, window_size=0.2), 3 seeds | exact 8.00 | the default: 4.17 (4.08 to 4.30), held-out 4.16 (4.01 to 4.34) | the offset off: 7.11 (7.00 to 7.18), held-out 6.05 (5.84 to 6.18) | offsets of [0, 5, 10, 15] samples of X: 6.99 (6.97 to 7.01), held-out 6.19 (6.05 to 6.27)
"""
import sys
import warnings
from collections import OrderedDict

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.data import shifters
from neural_mi.data.plan import RowPlan, check_clocks, resolve_streams, signal_entry

QUIET = dict(seed=0, show_progress=False, device='cpu')
FIXED = nmi.Training(use_random_window_offset=False)


def moving_plan(signals, shift=True, **window):
    """The row plan of a call that moves its windows, built as `nmi.data.create_dataset` builds its plan."""
    entries = OrderedDict((name, signal_entry(signal, window, where=name)) for name, signal in signals.items())
    check_clocks(entries, repr)
    return RowPlan(resolve_streams(entries, where=lambda name: name), shift=shift)


def part_1():
    print("Part 1 | the moved rows. A sample of X holds its number, and a sample of Y holds the number of its period of 50 ms")
    n = 400
    x100 = np.arange(5 * n, dtype=float)[:, None]
    y20 = np.arange(n, dtype=float)[:, None]
    y100 = np.repeat(np.arange(n, dtype=float), 5)[:, None]
    y1000 = np.repeat(np.arange(n, dtype=float), 50)[:, None]
    spikes = np.arange(n) * 0.05 + 0.025                  # one spike in the middle of each period
    spikes[0] = 0.0                                       # the first spike puts the grid on the clock of the periods
    cases = (
        ("X at 100 Hz, Y at 20 Hz", OrderedDict(x=nmi.Continuous(x100, sample_rate=100.0), y=nmi.Continuous(y20, sample_rate=20.0)), (0, 1, 2, 3, 4)),
        ("Y at 20 Hz first, X at 100 Hz second", OrderedDict(x=nmi.Continuous(y20, sample_rate=20.0), y=nmi.Continuous(x100, sample_rate=100.0)), None),
        ("X at 100 Hz, Y written at 100 Hz", OrderedDict(x=nmi.Continuous(x100, sample_rate=100.0), y=nmi.Continuous(y100, sample_rate=100.0)), (0, 2, 4)),
        ("spike times, Y at 20 Hz", OrderedDict(x=nmi.Spikes([spikes]), y=nmi.Continuous(y20, sample_rate=20.0)), (0.0, 0.01, 0.02, 0.027, 0.028, 0.04)),
        ("spike times, Y written at 1 kHz", OrderedDict(x=nmi.Spikes([spikes]), y=nmi.Continuous(y1000, sample_rate=1000.0)), (0.0, 0.01, 0.04)),
    )
    for label, signals, shifts in cases:
        plan = moving_plan(signals, window_size=0.05)
        moves = plan.shift
        # Since F-35 a plan whose only offset is 0 keeps no shifter. The script reads the rows at every offset all
        # the same, so it gives the plan a shifter.
        plan.shift = True
        rows = plan.rows()
        shifter = rows['shifter']
        fixed_rows = len(moving_plan(signals, shift=False, window_size=0.05).rows()['times'])
        draws = sorted({round(float(shifter.random_shift(torch.Generator().manual_seed(i))), 3) for i in range(200)})
        drawn = f"{draws}" if len(draws) <= 6 else f"times between {draws[0]:g} and {draws[-1]:g} s"
        if not moves:
            drawn += ", so the plan does not move its rows"
            rows_of_the_call = fixed_rows
        else:
            rows_of_the_call = len(rows['times'])
        print(f"{label} | route '{plan.route}' | the offsets of 200 draws: {drawn} | {rows_of_the_call} rows, and {fixed_rows} without the offset")
        for shift in shifts or ():
            moved = shifter.windows_at(shift)
            x_row, y_row = (np.asarray(moved[name][10]).ravel() for name in ('x', 'y'))
            if isinstance(signals['x'], nmi.Spikes):
                x_text = f"the spike of row 10 lies {1000 * float(x_row[0]):.0f} ms after the start of its window"
            else:
                x_text = f"row 10 of X holds the samples {int(x_row[0])} to {int(x_row[-1])}"
            periods = sorted({int(v) for v in y_row})
            y_text = f"period {periods[0]}" if len(periods) == 1 else f"periods {periods[0]} ({int((y_row == periods[0]).sum())} samples) and {periods[1]} ({int((y_row == periods[1]).sum())} samples)"
            print(f"   offset {shift:g} | {x_text} | row 10 of Y holds {y_text}")


def estimate(label, exact, x, y, **call):
    """One line with the estimate, the held-out value and the diagnosis of the curve, for the default and without the offset."""
    cells = []
    for name, training in (('the default', None), ('the offset off', FIXED)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = nmi.mi(x, y, training=training, **call, **QUIET)
        cells.append(f"{name}: {r.dataframe['estimate_mean'][0]:.2f} (held-out {r.repeats['test_mi'][0]:.2f}, '{r.repeats['curve_diagnosis'][0]}', "
                     f"{int(r.repeats['n_windows_retained'][0])} rows)")
    print(f"{label} | exact {exact:.2f} | " + ' | '.join(cells), flush=True)


def aligned_data():
    """The data of step F-35: the place of a raised sample or of a spike inside its window of 50 ms gives the class."""
    rng = np.random.default_rng(5)
    n = 6000
    place = np.tile(np.arange(5), n)
    classes = rng.integers(0, 4, n)
    x = (rng.normal(size=5 * n) + 3 * (place == np.repeat(classes, 5))).reshape(-1, 1)   # the class sets which sample is raised
    y = classes[:, None] + 0.05 * rng.normal(size=(n, 1))                                 # 2 bits
    rng = np.random.default_rng(0)
    inside = rng.uniform(0.002, 0.048, size=n)
    inside[0] = 0.0                                                                       # puts the grid on the clock of the windows
    spikes = np.arange(n) * 0.05 + inside
    label = np.floor(inside / 0.005) + 0.05 * rng.normal(size=n)                          # the bin of 5 ms of the spike: 3.32 bits
    return x, y, spikes, label[:, None]


def part_2():
    print("Part 2 | the two tests of F-35, where the place inside a window of 50 ms gives the class")
    x, y, spikes, label = aligned_data()
    X, Y = nmi.Continuous(x, sample_rate=100.0), nmi.Continuous(y, sample_rate=20.0)
    estimate("a  mi(X at 100 Hz, Y at 20 Hz, window_size=0.05)", 2.0, X, Y, window_size=0.05)
    estimate("b  the other order, mi(Y at 20 Hz, X at 100 Hz, window_size=0.05)", 2.0, Y, X, window_size=0.05)
    estimate("c  Y written at 100 Hz, mi(X, Y, window_size=0.05)", 2.0, X, nmi.Continuous(np.repeat(y, 5, axis=0), sample_rate=100.0), window_size=0.05)
    S = nmi.Spikes([spikes])
    estimate("d  mi(spike times, Y at 20 Hz, window_size=0.05)", np.log2(10), S, nmi.Continuous(label, sample_rate=20.0), window_size=0.05)
    estimate("e  Y written at 1 kHz, mi(spike times, Y, window_size=0.05)", np.log2(10), S, nmi.Continuous(np.repeat(label, 50, axis=0), sample_rate=1000.0), window_size=0.05)


def gaussian_information(cov, n_x):
    """The information in bits between the first `n_x` variables and the rest of a Gaussian with the covariance `cov`."""
    sign = np.linalg.slogdet
    return 0.5 * (sign(cov[:n_x, :n_x])[1] + sign(cov[n_x:, n_x:])[1] - sign(cov)[1]) / np.log(2)


def part_3():
    print("Part 3 | recordings without events. X at 100 Hz, Y at 20 Hz")
    rng = np.random.default_rng(1)
    n = 6000
    x = rng.normal(size=(5 * n, 1))
    sigma = np.sqrt(0.2 / 15)
    y = x.reshape(n, 5).mean(axis=1, keepdims=True) + sigma * rng.normal(size=(n, 1))    # 0.5 log2(1 + 0.2 / sigma^2) = 2 bits
    X, Y = nmi.Continuous(x, sample_rate=100.0), nmi.Continuous(y, sample_rate=20.0)
    estimate("a  Y is the mean of the 5 samples of X of its period, mi(X, Y, window_size=0.05)", 2.0, X, Y, window_size=0.05)
    estimate("b  the other order, mi(Y, X, window_size=0.05)", 2.0, Y, X, window_size=0.05)

    phi, noise_x, noise_y = 0.98, 1.0, 0.3
    z = np.zeros(5 * n)
    steps = np.sqrt(1 - phi ** 2) * rng.normal(size=5 * n)
    z[0] = rng.normal()
    for i in range(1, 5 * n):
        z[i] = phi * z[i - 1] + steps[i]
    slow_x = (z + noise_x * rng.normal(size=5 * n))[:, None]
    slow_y = (z[2::5] + noise_y * rng.normal(size=n))[:, None]                           # the middle sample of each period
    lags = np.abs(np.subtract.outer(np.arange(5), np.arange(5)))
    cov = np.zeros((6, 6))
    cov[:5, :5] = phi ** lags + noise_x ** 2 * np.eye(5)
    cov[:5, 5] = cov[5, :5] = phi ** np.abs(np.arange(5) - 2)
    cov[5, 5] = 1 + noise_y ** 2
    exact = gaussian_information(cov, 5)
    SX, SY = nmi.Continuous(slow_x, sample_rate=100.0), nmi.Continuous(slow_y, sample_rate=20.0)
    estimate("c  X and Y read one slow process, mi(X, Y, window_size=0.05)", exact, SX, SY, window_size=0.05)
    estimate("d  the other order, mi(Y, X, window_size=0.05)", exact, SY, SX, window_size=0.05)

    estimate("e  Y is the mean of its period, mi(X, Y, window_size=0.1)", 4.0, X, Y, window_size=0.1)


def part_4():
    print("Part 4 | nmi.coding_precision on the spike times of part 2 with the default offset. The right answer is 0.01")
    _, _, spikes, label = aligned_data()
    levels = [0.00125, 0.0025, 0.005, 0.01, 0.02]
    for name, y in (("Y at 20 Hz", nmi.Continuous(label, sample_rate=20.0)), ("Y written at 1 kHz", nmi.Continuous(np.repeat(label, 50, axis=0), sample_rate=1000.0))):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = nmi.coding_precision(nmi.Spikes([spikes]), y, window_size=0.05, corruption_levels=levels, **QUIET)
        frame = r.dataframe
        cells = ' ; '.join(f"{float(level):g}: {float(value):.2f}" for level, value in zip(frame['corruption_level'], frame['estimate_mean']))
        print(f"{name} | baseline {r.get('baseline_mi'):.2f} | level: estimate {cells} | coding_precision = {r.get('coding_precision')}", flush=True)


def over_seeds(label, exact, x, y, seeds, follow=None, **call):
    """The mean, the lowest and the highest estimate and held-out value over `seeds`, for the default, without the
    offset and, when `follow` gives the offsets, with offsets that both signals follow."""
    cells = []
    columns = [('the default', None, None), ('the offset off', FIXED, None)]
    if follow is not None:
        columns.append((f"offsets of {follow} samples of X", None, follow))
    original = shifters.BundleShifter.random_shift
    for name, training, offsets in columns:
        if offsets is not None:
            shifters.BundleShifter.random_shift = lambda self, generator=None: offsets[int(torch.randint(0, len(offsets), (1,), generator=generator).item())]
        estimates, held = [], []
        try:
            for seed in seeds:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    r = nmi.mi(x, y, training=training, seed=seed, show_progress=False, device='cpu', **call)
                estimates.append(float(r.dataframe['estimate_mean'][0]))
                held.append(float(r.repeats['test_mi'][0]))
        finally:
            shifters.BundleShifter.random_shift = original
        cells.append(f"{name}: {np.mean(estimates):.2f} ({min(estimates):.2f} to {max(estimates):.2f}), held-out {np.mean(held):.2f} ({min(held):.2f} to {max(held):.2f})")
    print(f"{label} | exact {exact:.2f} | " + ' | '.join(cells), flush=True)


def part_5():
    print("Part 5 | several seeds")
    rng = np.random.default_rng(0)
    n = 5000
    white_x = rng.normal(size=(n, 1))
    white_y = 0.5 * white_x + np.sqrt(0.75) * rng.normal(size=(n, 1))
    over_seeds("a  one clock, white noise in time, mi(x, y, window_size=10), 5 seeds", 10 * -0.5 * np.log2(0.75), white_x, white_y, range(5), window_size=10)
    rng = np.random.default_rng(1)
    n = 6000
    x = rng.normal(size=(5 * n, 1))
    y = x.reshape(n, 5).mean(axis=1, keepdims=True) + np.sqrt(0.2 / 15) * rng.normal(size=(n, 1))
    X, Y = nmi.Continuous(x, sample_rate=100.0), nmi.Continuous(y, sample_rate=20.0)
    over_seeds("b  X at 100 Hz, Y at 20 Hz is the mean of its period, mi(X, Y, window_size=0.1), 5 seeds", 4.0, X, Y, range(5), follow=[0, 5], window_size=0.1)
    over_seeds("c  the same signals, mi(X, Y, window_size=0.2), 3 seeds", 8.0, X, Y, range(3), follow=[0, 5, 10, 15], window_size=0.2)


if __name__ == '__main__':
    wanted = sys.argv[1:] or ['1', '2', '3', '4', '5']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for number, part in (('1', part_1), ('2', part_2), ('3', part_3), ('4', part_4), ('5', part_5)):
            if number in wanted:
                part()
