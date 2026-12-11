"""What the offset of the windows does where the moved windows of both signals stay paired, and where they do not.

The owner said on 11 Dec 2026 how the offset is meant: with it the network still sees the same paired windows,
with a slightly different start, so the training gets better and a precision does not change. This script
measures that statement.

Part 1 has data in which the pairing is exact and a window may start anywhere. Line a is white noise on one
clock, with the exact information after X is rounded to each level. Line b has two spike signals. Each spike of
Y follows a spike of X by 5 ms with a jitter of 1 ms, so the information lies in the time of one signal against
the other. Each line runs `nmi.coding_precision` with the default and with `Training(use_random_window_offset=False)`.

Part 2 takes the windows that are cut on the clock of trials (`offset_moves_both_signals.py`, part 2 c), where both
signals follow the offset. It estimates the information of the rows at one fixed offset, given as rows that are
built before the call. It then trains at that one offset in every epoch and reads the estimate on the unmoved
rows, as the library does. Three lines give the held-out value on the unmoved rows after each of the first eight
epochs, next to the offset of the rows that the epoch trained on. The first epoch of every call trains on the
unmoved rows. The same runs on white noise follow. Line c has trials in which the class sets the level of every
sample, so the place of a sample inside its window carries nothing. A reader on a smaller model proposed this
case on 11 Dec 2026.

Part 3 and part 4 have recordings without events whose rows are cut on a grid in time. In part 3 both signals
have 100 Hz. Y starts 3.3 periods after X, so its clock lies 0.3 periods after the clock of X. Each seed draws its
own recording. In part 4, X is spike times and each sample of Y at 100 Hz counts the spikes of its period. The
third column of each line draws offsets of whole periods only (a wrapper around `GridShifter.random_shift`, no
change of the library).

Run it with `python plan/part2/established/offset_with_exact_pairing.py 2>/dev/null`. It takes about twenty
minutes. `python ... 2` runs one part alone. The lines below are its output of 11 Dec 2026 on commit f2a49a2 (Apple
M3 Pro, CPU), from one run of each part. The precisions of part 1 are printed here as plain numbers.

Part 1 | the pairing is exact, and a window may start anywhere
a  white noise on one clock, 5000 samples, nmi.coding_precision(x, y, window_size=10). The level is the width of the rounding of X
   exact | 0: 2.08 ; 0.25: 2.06 ; 0.5: 2.03 ; 1: 1.89 ; 2: 1.51 ; 4: 1.25
   the default | the estimate at each level, mean of 3 seeds | 0: 2.05 ; 0.25: 2.05 ; 0.5: 2.00 ; 1: 1.85 ; 2: 1.26 ; 4: 0.00 | coding_precision of each seed: [2.0, 1.0, 2.0]
   the offset off | the estimate at each level, mean of 3 seeds | 0: 2.68 ; 0.25: 2.67 ; 0.5: 2.61 ; 1: 2.41 ; 2: 1.71 ; 4: 0.01 | coding_precision of each seed: [2.0, 1.0, 2.0]
a  white noise on one clock, 50000 samples, nmi.coding_precision(x, y, window_size=10). The level is the width of the rounding of X
   exact | 0: 2.08 ; 0.25: 2.06 ; 0.5: 2.03 ; 1: 1.89 ; 2: 1.51 ; 4: 1.25
   the default | the estimate at each level, mean of 2 seeds | 0: 2.04 ; 0.25: 2.03 ; 0.5: 2.00 ; 1: 1.87 ; 2: 1.28 ; 4: 0.00 | coding_precision of each seed: [2.0, 2.0]
   the offset off | the estimate at each level, mean of 2 seeds | 0: 2.12 ; 0.25: 2.10 ; 0.5: 2.07 ; 1: 1.92 ; 2: 1.34 ; 4: 0.00 | coding_precision of each seed: [2.0, 2.0]
b  two spike signals, nmi.mi(X, Y, window_size=0.05), the default | estimates [3.77, 3.63, 3.72] | held-out [3.75, 3.52, 3.5] | 3509 rows
b  two spike signals, nmi.mi(X, Y, window_size=0.05), the offset off | estimates [3.49, 3.45, 3.25] | held-out [3.05, 3.31, 2.96] | 3510 rows
b  the same spike signals, nmi.coding_precision(X, Y, window_size=0.05). The level is the width of the rounding of the spike times of X, in s
   the default | the estimate at each level, mean of 3 seeds | 0: 3.71 ; 0.0005: 3.71 ; 0.001: 3.70 ; 0.002: 3.68 ; 0.004: 3.58 ; 0.008: 3.15 ; 0.016: 1.49 | coding_precision of each seed: [0.008, 0.008, 0.008]
   the offset off | the estimate at each level, mean of 3 seeds | 0: 3.39 ; 0.0005: 3.39 ; 0.001: 3.39 ; 0.002: 3.37 ; 0.004: 3.30 ; 0.008: 2.98 ; 0.016: 1.86 | coding_precision of each seed: [0.008, 0.008, 0.008]
Part 2 | windows that are cut on the clock of trials, and windows of a recording without events
a  trials of 5 samples. The rows at the offset 0, built before the call | 1.84 (held-out 1.77, 'ok')
a  the rows at the offset 2, built before the call | 2.30 (held-out 2.23, 'ok')
a  nmi.mi(X, Y, window_size=0.05) with the offset off | 1.84 (held-out 1.77, 'ok')
a  the same call, trained at the offset 2 in every epoch and read on the unmoved rows | 0.59 (held-out 0.57, 'not_resolved')
a  the same call with the default, which draws the offsets 0 to 4 | 0.59 (held-out 0.57, 'not_resolved')
a  by epoch, the offset off | epoch: the offset of its rows, the held-out value after it | 1: offset 0, 0.59 ; 2: offset 0, 1.40 ; 3: offset 0, 1.60 ; 4: offset 0, 1.64 ; 5: offset 0, 1.67 ; 6: offset 0, 1.68 ; 7: offset 0, 1.68 ; 8: offset 0, 1.68 | the reported held-out value 1.77 is that of epoch 75
a  by epoch, the offset 2 in every epoch | epoch: the offset of its rows, the held-out value after it | 1: offset 0, 0.57 ; 2: offset 2, 0.02 ; 3: offset 2, -1.47 ; 4: offset 2, -3.06 ; 5: offset 2, -5.38 ; 6: offset 2, -6.65 ; 7: offset 2, -8.32 ; 8: offset 2, -8.74 | the reported held-out value 0.57 is that of epoch 1
a  by epoch, the default | epoch: the offset of its rows, the held-out value after it | 1: offset 0, 0.57 ; 2: offset 2, 0.02 ; 3: offset 0, 0.65 ; 4: offset 3, -0.12 ; 5: offset 2, -0.53 ; 6: offset 2, -3.06 ; 7: offset 2, -3.69 ; 8: offset 0, 0.18 | the reported held-out value 0.57 is that of epoch 1
b  white noise on one clock, exact 2.08. The rows at the offset 0, built before the call | 2.10 (held-out 1.70, 'ok')
b  the rows at the offset 5, built before the call | 2.09 (held-out 1.74, 'ok')
b  nmi.mi(x, y, window_size=10) with the offset off | 2.10 (held-out 1.70, 'ok')
b  the same call, trained at the offset 5 in every epoch and read on the unmoved rows | 1.80 (held-out 1.71, 'ok')
b  the same call with the default, which draws the offsets 0 to 9 | 1.94 (held-out 1.85, 'ok')
b  by epoch, the offset 5 in every epoch | epoch: the offset of its rows, the held-out value after it | 1: offset 0, 0.02 ; 2: offset 5, 0.13 ; 3: offset 5, 0.32 ; 4: offset 5, 0.59 ; 5: offset 5, 0.78 ; 6: offset 5, 0.92 ; 7: offset 5, 1.05 ; 8: offset 5, 1.13 | the reported held-out value 1.71 is that of epoch 20
c  trials of 8 samples in which the class sets the level of every sample, 3 recordings, the default | 1.71 (1.69 to 1.72), held-out 1.66 (1.63 to 1.68)
c  trials of 8 samples in which the class sets the level of every sample, 3 recordings, the offset off | 1.73 (1.71 to 1.76), held-out 1.66 (1.63 to 1.71)
Part 3 | 100 Hz and 100 Hz on a grid in time, the clock of Y lies 0.3 periods after the clock of X
a  correlation 0.5 between the paired samples, nmi.mi(X, Y, window_size=0.1), 5 recordings | exact 2.08 | the default: 1.89 (1.75 to 2.01), held-out 1.79 (1.64 to 1.85) | the offset off: 2.25 (2.06 to 2.40), held-out 1.73 (1.50 to 1.94) | offsets of whole periods: 2.04 (1.92 to 2.13), held-out 1.89 (1.75 to 2.10)
a  correlation 0.7 between the paired samples, nmi.mi(X, Y, window_size=0.1), 5 recordings | exact 4.86 | the default: 4.08 (3.53 to 4.44), held-out 3.84 (3.50 to 4.16) | the offset off: 4.77 (4.53 to 4.95), held-out 4.02 (3.70 to 4.31) | offsets of whole periods: 4.59 (4.43 to 4.67), held-out 4.21 (4.04 to 4.43)
Part 4 | spike times beside a signal on a clock, on a grid in time
a  spike times and a signal at 100 Hz that counts the spikes of each of its periods, nmi.mi(X, Y, window_size=0.05), 3 seeds | exact not known | the default: 2.74 (2.30 to 3.24), held-out 2.71 (2.30 to 3.20) | the offset off: 3.78 (3.74 to 3.83), held-out 3.56 (3.49 to 3.65) | offsets of whole periods: 3.76 (3.71 to 3.79), held-out 3.68 (3.63 to 3.73)
"""
import sys
import warnings

import numpy as np
import torch
from scipy.stats import norm

import neural_mi as nmi
from neural_mi.data import shifters

FIXED = nmi.Training(use_random_window_offset=False)
QUIET = dict(show_progress=False, device='cpu')


def exact_after_rounding(level, rho):
    """The information in bits between Y and X rounded to `level`, for one sample of a Gaussian pair with the
    correlation `rho`. The rounding is that of `neural_mi.data.corruption`: level * (floor(x / level) + 0.5)."""
    y = np.linspace(-8, 8, 4001)
    edges = np.arange(-8.0, 8.0 + level, level)
    edges = edges - edges[np.argmin(np.abs(edges))]                       # one edge lies on 0, as floor(x / level) has it
    fine = np.linspace(-8, 8, 40001)
    weight = norm.pdf(fine) * (fine[1] - fine[0])
    cond = norm.pdf((y[None, :] - rho * fine[:, None]) / np.sqrt(1 - rho ** 2)) / np.sqrt(1 - rho ** 2)
    joint = weight[:, None] * cond                                        # p(x, y) dx
    cell = np.floor(fine / level).astype(int)
    cell -= cell.min()
    binned = np.zeros((cell.max() + 1, len(y)))
    np.add.at(binned, cell, joint)                                        # p(k, y)
    dy = y[1] - y[0]
    p_k = binned.sum(1) * dy
    p_y = binned.sum(0)
    ratio = np.where(binned > 0, binned / (p_k[:, None] * p_y[None, :] + 1e-300), 1.0)
    return float((binned * np.log2(ratio)).sum() * dy)


def precision(x, y, levels, training, seed, **call):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = nmi.coding_precision(x, y, corruption_levels=levels, training=training, seed=seed, **call, **QUIET)
    frame = r.dataframe
    curve = {round(float(level), 6): float(value) for level, value in zip(frame['corruption_level'], frame['estimate_mean'])}
    return float(r.get('baseline_mi')), curve, r.get('coding_precision')


def precision_lines(label, x, y, levels, seeds, exact=None, **call):
    print(label, flush=True)
    if exact is not None:
        print("   exact | " + ' ; '.join(f"{level:g}: {exact[level]:.2f}" for level in [0.0] + levels), flush=True)
    for name, training in (('the default', None), ('the offset off', FIXED)):
        runs = [precision(x, y, levels, training, seed, **call) for seed in seeds]
        curve = ' ; '.join(f"{level:g}: {np.mean([run[1][round(level, 6)] for run in runs]):.2f}" for level in [0.0] + levels)
        print(f"   {name} | the estimate at each level, mean of {len(runs)} seeds | {curve} | coding_precision of each seed: {[None if run[2] is None else float(run[2]) for run in runs]}", flush=True)


def part_1():
    print("Part 1 | the pairing is exact, and a window may start anywhere")
    rho = 0.5
    levels = [0.25, 0.5, 1.0, 2.0, 4.0]
    per_sample = {0.0: -0.5 * np.log2(1 - rho ** 2), **{level: exact_after_rounding(level, rho) for level in levels}}
    for n, seeds in ((5000, range(3)), (50000, range(2))):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(n, 1))
        y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=(n, 1))
        exact = {level: 10 * value for level, value in per_sample.items()}
        precision_lines(f"a  white noise on one clock, {n} samples, nmi.coding_precision(x, y, window_size=10). The level is the width of the rounding of X",
                        x, y, levels, seeds, exact=exact, window_size=10)
    rng = np.random.default_rng(3)
    seconds = 300.0
    n_spikes = rng.poisson(20.0 * seconds)
    spikes_x = np.sort(rng.uniform(0.0, seconds - 0.1, n_spikes))
    spikes_y = np.sort(spikes_x + 0.005 + 0.001 * rng.normal(size=n_spikes))
    X, Y = nmi.Spikes([spikes_x]), nmi.Spikes([spikes_y])
    for name, training in (('the default', None), ('the offset off', FIXED)):
        values = []
        for seed in range(3):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                r = nmi.mi(X, Y, window_size=0.05, training=training, seed=seed, **QUIET)
            values.append((float(r.dataframe['estimate_mean'][0]), float(r.repeats['test_mi'][0]), int(r.repeats['n_windows_retained'][0])))
        print(f"b  two spike signals, nmi.mi(X, Y, window_size=0.05), {name} | estimates {[round(v[0], 2) for v in values]} | held-out {[round(v[1], 2) for v in values]} | {values[0][2]} rows", flush=True)
    precision_lines("b  the same spike signals, nmi.coding_precision(X, Y, window_size=0.05). The level is the width of the rounding of the spike times of X, in s",
                    X, Y, [0.0005, 0.001, 0.002, 0.004, 0.008, 0.016], range(3), window_size=0.05)


def one_estimate(x, y, **call):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = nmi.mi(x, y, seed=0, **call, **QUIET)
    return f"{r.dataframe['estimate_mean'][0]:.2f} (held-out {r.repeats['test_mi'][0]:.2f}, '{r.repeats['curve_diagnosis'][0]}')"


def rows_at(signal, width, offset):
    """The rows of `width` samples that start `offset` samples after each step, as rows built before the call."""
    n = (len(signal) - offset) // width
    return signal[offset:offset + n * width].reshape(n, width)[:, None, :]


def trained_at(offset, x, y, **call):
    """The estimate of a call that moves its windows by `offset` samples in every epoch after the first."""
    original = shifters.BundleShifter.random_shift
    shifters.BundleShifter.random_shift = lambda self, generator=None: offset
    try:
        return one_estimate(x, y, **call)
    finally:
        shifters.BundleShifter.random_shift = original


def by_epoch(label, x, y, training=None, fixed=None, **call):
    """The held-out value on the unmoved rows after each of the first eight epochs, with the offset of the rows
    that the epoch trained on."""
    drawn = []
    original = shifters.BundleShifter.random_shift

    def watched(self, generator=None):
        drawn.append(fixed if fixed is not None else original(self, generator))
        return drawn[-1]

    shifters.BundleShifter.random_shift = watched
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = nmi.mi(x, y, seed=0, training=training, **call, **QUIET)
    finally:
        shifters.BundleShifter.random_shift = original
    history = np.asarray(r.repeats['test_mi_history'][0], dtype=float)
    offsets = [0] + drawn                                                   # the first epoch trains on the unmoved rows
    cells = ' ; '.join(f"{epoch + 1}: offset {offsets[epoch] if training is None else 0}, {history[epoch]:.2f}" for epoch in range(min(8, len(history))))
    print(f"{label} | epoch: the offset of its rows, the held-out value after it | {cells} | the reported held-out value {r.repeats['test_mi'][0]:.2f} is that of epoch {int(r.repeats['best_epoch'][0]) + 1}", flush=True)


def part_2():
    print("Part 2 | windows that are cut on the clock of trials, and windows of a recording without events")
    rng = np.random.default_rng(5)
    n = 6000
    place = np.tile(np.arange(5), n)
    classes = rng.integers(0, 4, n)
    x = rng.normal(size=5 * n) + 3 * (place == np.repeat(classes, 5))      # the class of a trial sets which of its 5 samples is raised
    y = np.repeat(classes + 0.05 * rng.normal(size=n), 5)                  # the class, written on the clock of X
    X, Y = nmi.Continuous(x[:, None], sample_rate=100.0), nmi.Continuous(y[:, None], sample_rate=100.0)
    print(f"a  trials of 5 samples. The rows at the offset 0, built before the call | {one_estimate(rows_at(x, 5, 0), rows_at(y, 5, 0))}", flush=True)
    print(f"a  the rows at the offset 2, built before the call | {one_estimate(rows_at(x, 5, 2), rows_at(y, 5, 2))}", flush=True)
    print(f"a  nmi.mi(X, Y, window_size=0.05) with the offset off | {one_estimate(X, Y, window_size=0.05, training=FIXED)}", flush=True)
    print(f"a  the same call, trained at the offset 2 in every epoch and read on the unmoved rows | {trained_at(2, X, Y, window_size=0.05)}", flush=True)
    print(f"a  the same call with the default, which draws the offsets 0 to 4 | {one_estimate(X, Y, window_size=0.05)}", flush=True)
    by_epoch("a  by epoch, the offset off", X, Y, training=FIXED, window_size=0.05)
    by_epoch("a  by epoch, the offset 2 in every epoch", X, Y, fixed=2, window_size=0.05)
    by_epoch("a  by epoch, the default", X, Y, window_size=0.05)
    rng = np.random.default_rng(0)
    m = 30000
    wx = rng.normal(size=m)
    wy = 0.5 * wx + np.sqrt(0.75) * rng.normal(size=m)
    print(f"b  white noise on one clock, exact 2.08. The rows at the offset 0, built before the call | {one_estimate(rows_at(wx, 10, 0), rows_at(wy, 10, 0))}", flush=True)
    print(f"b  the rows at the offset 5, built before the call | {one_estimate(rows_at(wx, 10, 5), rows_at(wy, 10, 5))}", flush=True)
    print(f"b  nmi.mi(x, y, window_size=10) with the offset off | {one_estimate(wx[:, None], wy[:, None], window_size=10, training=FIXED)}", flush=True)
    print(f"b  the same call, trained at the offset 5 in every epoch and read on the unmoved rows | {trained_at(5, wx[:, None], wy[:, None], window_size=10)}", flush=True)
    print(f"b  the same call with the default, which draws the offsets 0 to 9 | {one_estimate(wx[:, None], wy[:, None], window_size=10)}", flush=True)
    by_epoch("b  by epoch, the offset 5 in every epoch", wx[:, None], wy[:, None], fixed=5, window_size=10)
    for name, training in (('the default', None), ('the offset off', FIXED)):
        estimates, held = [], []
        for seed in range(11, 14):
            rng = np.random.default_rng(seed)
            trial_class = rng.integers(0, 4, 3000)
            level_x = rng.normal(size=8 * 3000) + 1.2 * np.repeat(trial_class, 8)          # the class sets the level of all 8 samples of its trial
            level_y = np.repeat(trial_class + 0.05 * rng.normal(size=3000), 8)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                r = nmi.mi(nmi.Continuous(level_x[:, None], sample_rate=100.0), nmi.Continuous(level_y[:, None], sample_rate=100.0), window_size=0.08,
                           training=training, seed=seed, **QUIET)
            estimates.append(float(r.dataframe['estimate_mean'][0]))
            held.append(float(r.repeats['test_mi'][0]))
        print(f"c  trials of 8 samples in which the class sets the level of every sample, 3 recordings, {name} | {np.mean(estimates):.2f} ({min(estimates):.2f} to {max(estimates):.2f}), "
              f"held-out {np.mean(held):.2f} ({min(held):.2f} to {max(held):.2f})", flush=True)


def three_ways(label, exact, make, period, seeds, **call):
    """The default, the offset off, and offsets of whole periods of `period` on a grid in time. `make(seed)` gives
    the two signals of a seed."""
    cells = []
    original = shifters.GridShifter.random_shift
    for name, training, whole in (('the default', None, False), ('the offset off', FIXED, False), ('offsets of whole periods', None, True)):
        if whole:
            shifters.GridShifter.random_shift = lambda self, generator=None: period * int(torch.randint(0, int(round(self.step / period)), (1,), generator=generator).item())
        estimates, held = [], []
        try:
            for seed in seeds:
                X, Y = make(seed)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    r = nmi.mi(X, Y, training=training, seed=seed, **call, **QUIET)
                estimates.append(float(r.dataframe['estimate_mean'][0]))
                held.append(float(r.repeats['test_mi'][0]))
        finally:
            shifters.GridShifter.random_shift = original
        cells.append(f"{name}: {np.mean(estimates):.2f} ({min(estimates):.2f} to {max(estimates):.2f}), held-out {np.mean(held):.2f} ({min(held):.2f} to {max(held):.2f})")
    print(f"{label} | exact {exact} | " + ' | '.join(cells), flush=True)


def part_3():
    print("Part 3 | 100 Hz and 100 Hz on a grid in time, the clock of Y lies 0.3 periods after the clock of X")
    period, n = 0.01, 20000

    def two_clocks(rho):
        def make(seed):
            rng = np.random.default_rng(seed)
            x = rng.normal(size=n)
            y = rho * x[3:] + np.sqrt(1 - rho ** 2) * rng.normal(size=n - 3)             # sample j of Y reads sample j + 3 of X
            return (nmi.Continuous(x[:, None], timestamps=np.arange(n) * period),
                    nmi.Continuous(y[:, None], timestamps=(np.arange(n - 3) + 3.3) * period))   # and is stamped 0.3 periods after it
        return make

    for rho in (0.5, 0.7):
        exact = 10 * -0.5 * np.log2(1 - rho ** 2)
        three_ways(f"a  correlation {rho} between the paired samples, nmi.mi(X, Y, window_size=0.1), 5 recordings", f"{exact:.2f}", two_clocks(rho), period, range(61, 66), window_size=0.1)


def part_4():
    print("Part 4 | spike times beside a signal on a clock, on a grid in time")
    period = 0.01
    rng = np.random.default_rng(4)
    seconds = 300.0
    spikes = np.sort(rng.uniform(0.0, seconds, rng.poisson(40.0 * seconds)))
    counts = np.histogram(spikes, bins=np.arange(0.0, seconds + period / 2, period))[0]
    counted = counts + 0.3 * rng.normal(size=len(counts))                   # sample j of Y counts the spikes of its period
    X, Y = nmi.Spikes([spikes]), nmi.Continuous(counted[:, None], sample_rate=100.0)
    three_ways("a  spike times and a signal at 100 Hz that counts the spikes of each of its periods, nmi.mi(X, Y, window_size=0.05), 3 seeds", "not known",
               lambda seed: (X, Y), period, range(3), window_size=0.05)


if __name__ == '__main__':
    wanted = sys.argv[1:] or ['1', '2', '3', '4']
    for number, part in (('1', part_1), ('2', part_2), ('3', part_3), ('4', part_4)):
        if number in wanted:
            part()
