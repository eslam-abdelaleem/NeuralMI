"""`dimensionality` and `coding_precision` on data whose right answer is known.

Part 1 gives `nmi.dimensionality` two views that share d factors, for d of 1, 2 and 4, and one recording of 12
channels with 2 factors. The right `dimension_at_most` is d, because the factors have equal strength and each one
carries the same share of the information.

Part 2 gives `nmi.coding_precision` a signal X and a variable Y that is the bin of X at a known width. Rounding X
to a finer width keeps every bit of the information. Rounding to twice the width merges two bins, so the exact
information falls by one bit. The right coding precision at a threshold of 0.9 is twice the width. The table gives
the exact information between the rounded X and Y at each level. The function scores a network that it trained
on the clean data, so its value at a coarse level can lie below the exact one. Part 2 b adds uniform noise in
place of the rounding. Part 2 c does the same with spike times: one spike in each window of 50 ms, and Y is the
bin of 5 ms that the spike falls in. Its windows are aligned to a clock, so it turns the random offset of the
windows off.

Part 3 shows why. In its data the information lies in the place of a sample or of a spike inside its window, as
in windows that are aligned to trials. By default the library starts the windows of the training rows at a random
offset at each epoch (`Training(use_random_window_offset=True)`). Part 3 runs each call with the default and with
the offset off (step F-35). In its first two tests Y has one sample for each window. Such a Y cannot follow the
offset, so X moves against Y. `offset_moves_both_signals.py` separates this cause from the windows that are
aligned to a clock.

Run it with `python plan/part2/established/dimension_and_precision.py 2>/dev/null`. It takes about half an hour,
most of it in part 1. `python ... 2 3` runs the parts 2 and 3 alone in a few minutes. The lines below are its
output of 10 Dec 2026 on commit f2a49a2 (Apple M3 Pro, CPU).

Part 2 | nmi.coding_precision, Y is the bin of X at a known width
a  X uniform on (0, 1), bins of 0.1, rounding | baseline 3.14 | level: estimate (exact) 0.025: 3.18 (exact 3.32) ; 0.05: 3.26 (exact 3.32) ; 0.1: 3.31 (exact 3.32) ; 0.2: 2.21 (exact 2.32) ; 0.4: 0.00 (exact 1.52) ; 0.8: 0.00 (exact 0.72) | coding_precision = 0.2 | by threshold {0.9: {'coding_precision': np.float64(0.2), 'threshold_mi': 2.822562618039812}, 0.5: {'coding_precision': np.float64(0.4), 'threshold_mi': 1.568090343355451}} | warnings: ['coding_precision(): MI goes negative from corruption_level=0']
b  the same data, uniform noise | baseline 3.14 | level: estimate (exact) 0.025: 3.09 (exact 3.16) ; 0.05: 2.94 (exact 3.00) ; 0.1: 2.35 (exact 2.67) ; 0.2: 0.03 (exact 2.11) ; 0.4: 0.00 (exact 1.43) | coding_precision = 0.1 | by threshold {0.9: {'coding_precision': np.float64(0.1), 'threshold_mi': 2.822562618039812}, 0.5: {'coding_precision': np.float64(0.2), 'threshold_mi': 1.568090343355451}} | warnings: ['coding_precision(): MI goes negative from corruption_level=0']
c  one spike in each window of 50 ms, bins of 5 ms, rounding, Training(use_random_window_offset=False) | baseline 3.04 | level: estimate (exact) 0.00125: 3.10 (exact 3.32) ; 0.0025: 3.20 (exact 3.32) ; 0.005: 3.28 (exact 3.32) ; 0.01: 2.05 (exact 2.32) ; 0.02: 0.00 (exact 1.52) | coding_precision = 0.01 | by threshold {0.9: {'coding_precision': np.float64(0.01), 'threshold_mi': 2.7393455791460055}, 0.5: {'coding_precision': np.float64(0.02), 'threshold_mi': 1.5218586550811142}} | warnings: ['coding_precision(): MI goes negative from corruption_level=0']
Part 3 | windows that are aligned to a clock: the default against Training(use_random_window_offset=False)
mi of the spike times and Y (exact 3.32 bits), the default | 0.85 bits, diagnosis 'not_resolved' | warnings: ['The held-out MI curve does not rise clearly above its own noise']
mi of the spike times and Y (exact 3.32 bits), the offset off | 3.04 bits, diagnosis 'ok' | warnings: []
coding_precision of the same spikes with the default (the right answer is 0.01) | baseline 0.85 | level: estimate (exact) 0.00125: 0.85 (exact 3.32) ; 0.0025: 0.85 (exact 3.32) ; 0.005: 0.86 (exact 3.32) ; 0.01: 0.83 (exact 2.32) ; 0.02: 0.74 (exact 1.52) | coding_precision = 0.02 | by threshold {0.9: {'coding_precision': np.float64(0.02), 'threshold_mi': 0.7637358780234571}, 0.5: {'coding_precision': None, 'threshold_mi': 0.42429771001303174}} | warnings: ['MI never dropped below 50% of baseline', 'The held-out MI curve does not rise clearly above its own no']
mi of a continuous X in windows of 5 samples, where the class of Y sets which sample is raised (2 bits), the default | 0.36 bits, diagnosis 'not_resolved'
mi of a continuous X in windows of 5 samples, where the class of Y sets which sample is raised (2 bits), the offset off | 1.84 bits, diagnosis 'ok'
white noise in time, windows of 10 samples (exact 2.08 bits) | the default: estimate 2.13, held-out 1.99 | the offset off: estimate 2.20, held-out 1.12
a slow process, windows of 10 samples | the default: estimate 3.06, held-out 3.02 | the offset off: estimate 3.19, held-out 2.27
Part 1 | nmi.dimensionality on views that share d factors of equal strength
two views, d = 1 | dimension_at_most = 2 | the curve {1: 2.9, 2: 3.01, 3: 3.05, 4: 3.05, 5: 3.05, 6: 3.05, 64: 3.05} | 243 s | warnings: ['Dimensionality: at the reference fit the held-out MI (2', 'Dimensionality: the restarts at embedding_dim [1] below the reported d']
two views, d = 2 | dimension_at_most = 2 | the curve {1: 2.51, 2: 5.24, 3: 5.24, 4: 5.28, 5: 5.28, 6: 5.31, 64: 5.31} | 307 s | warnings: ['Dimensionality: at the reference fit the held-out MI (4', 'The held-out MI stays within Evaluation(band_within_se=1) standard err']
two views, d = 4 | dimension_at_most = 4 | the curve {1: 2.94, 2: 5.72, 3: 7.61, 4: 9.21, 5: 9.21, 6: 9.21, 64: 9.21} | 355 s | warnings: ["'The held-out MI (7", 'Dimensionality: at the reference fit the held-out MI (7', "Dimensionality: the reference fits' MI (7", 'The held-out MI (7']
one recording of 12 channels, d = 2, three random splits | dimension_at_most = 3 (std 0.5773502691896258), by split {0: 2, 1: 3, 2: 3} | 771 s | warnings: ['Dimensionality: the restarts at embedding_dim [1, 2] below the reporte', 'The held-out MI stays within Evaluation(band_within_se=1) standard err']
"""
import time
import warnings

import numpy as np

import neural_mi as nmi

QUIET = dict(seed=0, show_progress=False, device='cpu')


def entropy(shares):
    shares = np.asarray([s for s in shares if s > 0], dtype=float)
    return float(-(shares * np.log2(shares)).sum())


def part_1():
    print("Part 1 | nmi.dimensionality on views that share d factors of equal strength")
    n = 4000
    for d in (1, 2, 4):
        rng = np.random.default_rng(d)
        z = rng.normal(size=(n, d))
        x = z @ rng.normal(size=(d, 8)) + 0.3 * rng.normal(size=(n, 8))
        y = z @ rng.normal(size=(d, 8)) + 0.3 * rng.normal(size=(n, 8))
        start = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = nmi.dimensionality(x, y, n_workers=4, **QUIET)
        curve = r.dataframe.groupby('embedding_dim')['mi_running_max'].max().round(2).to_dict()
        print(f"two views, d = {d} | dimension_at_most = {r.get('dimension_at_most')} | the curve {curve} | {time.time() - start:.0f} s | "
              f"warnings: {sorted({str(w.message).split('.')[0][:70] for w in caught})}", flush=True)
    rng = np.random.default_rng(9)
    z = rng.normal(size=(n, 2))
    x = z @ rng.normal(size=(2, 12)) + 0.3 * rng.normal(size=(n, 12))
    start = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        r = nmi.dimensionality(x, n_channel_splits=3, n_workers=4, **QUIET)
    print(f"one recording of 12 channels, d = 2, three random splits | dimension_at_most = {r.get('dimension_at_most')} (std {r.get('dimension_at_most_std')}), "
          f"by split {r.get('dimension_at_most_per_split')} | {time.time() - start:.0f} s | warnings: {sorted({str(w.message).split('.')[0][:70] for w in caught})}", flush=True)


def exact_after_rounding(level, width, low, high):
    """The information between Y and X rounded to `level`, where Y is the bin of X at `width` and X is uniform."""
    edges = np.arange(low, high + 1e-12, width)
    fine = np.linspace(low, high, 200001)[:-1] + (high - low) / 400002
    label = np.minimum(np.floor((fine - low) / width), len(edges) - 2)
    rounded = level * (np.floor(fine / level) + 0.5)
    joint = {}
    for a, b in zip(rounded.round(9), label):
        joint[(a, b)] = joint.get((a, b), 0) + 1
    total = len(fine)
    p_r, p_l = {}, {}
    for (a, b), c in joint.items():
        p_r[a] = p_r.get(a, 0) + c
        p_l[b] = p_l.get(b, 0) + c
    return sum(c / total * np.log2(c * total / (p_r[a] * p_l[b])) for (a, b), c in joint.items())


def exact_after_noise(level, width, rng, draws=2_000_000):
    """The information between Y and X plus uniform noise of the width `level`, from two million draws."""
    x = rng.uniform(0, 1, draws)
    label = np.minimum(np.floor(x / width), round(1 / width) - 1).astype(int)
    moved = x + rng.uniform(-level / 2, level / 2, draws)
    cells = np.floor((moved + 0.5) * 1000).astype(int)
    joint = np.zeros((cells.max() + 1, label.max() + 1))
    np.add.at(joint, (cells, label), 1)
    joint /= draws
    px, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nonzero = joint > 0
    return float((joint[nonzero] * np.log2(joint[nonzero] / (px @ py)[nonzero])).sum())


def show_precision(label, result, levels, exact, caught):
    frame = result.dataframe
    measured = {round(float(level), 6): float(value) for level, value in zip(frame['corruption_level'], frame['estimate_mean'])}
    cells = ' ; '.join(f"{level:g}: {measured.get(round(level, 6), float('nan')):.2f} (exact {exact[level]:.2f})" for level in levels)
    print(f"{label} | baseline {result.get('baseline_mi'):.2f} | level: estimate (exact) {cells} | coding_precision = {result.get('coding_precision')} | "
          f"by threshold {result.get('coding_precision_by_threshold')} | warnings: {sorted({str(w.message).split('.')[0][:60] for w in caught})}", flush=True)


def part_2():
    print("Part 2 | nmi.coding_precision, Y is the bin of X at a known width")
    rng = np.random.default_rng(0)
    n = 6000
    x = rng.uniform(0, 1, size=(n, 1))
    y = np.floor(x / 0.1) + 0.05 * rng.normal(size=(n, 1))
    levels = [0.025, 0.05, 0.1, 0.2, 0.4, 0.8]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        r = nmi.coding_precision(x, y, corruption_levels=levels, threshold_fraction=[0.9, 0.5], **QUIET)
    show_precision("a  X uniform on (0, 1), bins of 0.1, rounding", r, levels, {level: exact_after_rounding(level, 0.1, 0.0, 1.0) for level in levels}, caught)

    levels = [0.025, 0.05, 0.1, 0.2, 0.4]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        r = nmi.coding_precision(x, y, corruption_levels=levels, corruption_method='noise', threshold_fraction=[0.9, 0.5], **QUIET)
    show_precision("b  the same data, uniform noise", r, levels, {level: exact_after_noise(level, 0.1, np.random.default_rng(1)) for level in levels}, caught)

    windows = 6000
    inside = rng.uniform(0.002, 0.048, size=windows)                       # the time of the one spike of each window of 50 ms
    spikes = np.arange(windows) * 0.05 + inside
    label = np.floor(inside / 0.005) + 0.05 * rng.normal(size=windows)     # Y is the bin of 5 ms of that spike
    levels = [0.00125, 0.0025, 0.005, 0.01, 0.02]
    exact = {level: exact_after_rounding(level, 0.005, 0.0, 0.05) for level in levels}
    fixed = nmi.Training(use_random_window_offset=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        r = nmi.coding_precision(nmi.Spikes([spikes]), nmi.Continuous(label[:, None], sample_rate=20.0), window_size=0.05,
                                 corruption_levels=levels, threshold_fraction=[0.9, 0.5], training=fixed, **QUIET)
    show_precision("c  one spike in each window of 50 ms, bins of 5 ms, rounding, Training(use_random_window_offset=False)", r, levels, exact, caught)
    return spikes, label, levels, exact


def part_3(spikes, label, levels, exact):
    print("Part 3 | windows that are aligned to a clock: the default against Training(use_random_window_offset=False)")
    fixed = nmi.Training(use_random_window_offset=False)
    signals = (nmi.Spikes([spikes]), nmi.Continuous(label[:, None], sample_rate=20.0))
    for name, training in (('the default', None), ('the offset off', fixed)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = nmi.mi(*signals, window_size=0.05, training=training, verbose=True, **QUIET)
        print(f"mi of the spike times and Y (exact 3.32 bits), {name} | {r.dataframe['estimate_mean'][0]:.2f} bits, diagnosis '{r.repeats['curve_diagnosis'][0]}' | "
              f"warnings: {sorted({str(w.message).split('.')[0][:70] for w in caught})}", flush=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        r = nmi.coding_precision(*signals, window_size=0.05, corruption_levels=levels, threshold_fraction=[0.9, 0.5], **QUIET)
    show_precision("coding_precision of the same spikes with the default (the right answer is 0.01)", r, levels, exact, caught)
    rng = np.random.default_rng(5)
    n_windows = 6000
    place = np.tile(np.arange(5), n_windows)                               # the place of a sample in its window of 5 samples
    classes = rng.integers(0, 4, n_windows)                                # one of four classes for each window: 2 bits
    x = (rng.normal(size=5 * n_windows) + 3 * (place == np.repeat(classes, 5))).reshape(-1, 1)   # the class sets which sample is raised
    y = classes[:, None] + 0.05 * rng.normal(size=(n_windows, 1))
    for name, training in (('the default', None), ('the offset off', fixed)):
        r = nmi.mi(nmi.Continuous(x, sample_rate=100.0), nmi.Continuous(y, sample_rate=20.0), window_size=0.05, training=training, **QUIET)
        print(f"mi of a continuous X in windows of 5 samples, where the class of Y sets which sample is raised (2 bits), {name} | "
              f"{r.dataframe['estimate_mean'][0]:.2f} bits, diagnosis '{r.repeats['curve_diagnosis'][0]}'", flush=True)
    # what the offset gives on a recording without events: white noise in time, and a slow process
    rng = np.random.default_rng(0)
    n = 5000
    white_x = rng.normal(size=(n, 1))
    white_y = 0.5 * white_x + np.sqrt(0.75) * rng.normal(size=(n, 1))
    slow = np.zeros(n)
    steps = rng.normal(size=n)
    for i in range(1, n):
        slow[i] = 0.9 * slow[i - 1] + steps[i]
    partner = slow + 2.0 * rng.normal(size=n)
    for label, a, b, exact in (("white noise in time, windows of 10 samples (exact 2.08 bits)", white_x, white_y, None),
                               ("a slow process, windows of 10 samples", slow[:, None], partner[:, None], None)):
        cells = []
        for name, training in (('the default', None), ('the offset off', fixed)):
            r = nmi.mi(a, b, window_size=10, training=training, **QUIET)
            cells.append(f"{name}: estimate {r.dataframe['estimate_mean'][0]:.2f}, held-out {r.repeats['test_mi'][0]:.2f}")
        print(f"{label} | " + ' | '.join(cells), flush=True)


if __name__ == '__main__':
    import sys
    wanted = sys.argv[1:] or ['2', '3', '1']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        made = part_2() if ('2' in wanted or '3' in wanted) else None
    if '3' in wanted:
        part_3(*made)
    if '1' in wanted:
        part_1()
