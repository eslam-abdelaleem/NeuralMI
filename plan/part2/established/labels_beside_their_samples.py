"""The labels of a categorical window against the samples that a continuous window on the same time stamps holds.

A categorical window holds the labels of the samples that a continuous window with the same start holds (ruling
G-31 of `6_audit_fixes.md`). This script counts the rows in which it does not. Each sample holds its own number.
The label of a sample is its number modulo 50. The audit wrote the script on 11 Dec 2026, when it reviewed the
batch `bugs`. F-32 had given the reader of a categorical window a rule of its own (`grid.slotted_samples`). The
script counted the rows in which that rule and the rule of a continuous window (`grid.nearest_samples`) disagree.
F-37 then gave both readers one rule, and F-38 gave a chunk the clock of the whole plan.

Part 1 gives X and the labels the same time stamps, as two channels of one device have them. A line compares
each slot of the labels with the sample of X in the same slot. The stamps come in seven kinds. "next" counts the
rows that hold the label of the sample after the sample of X.

Part 2 puts the labels and a continuous signal W on a second clock that lies d periods after the clock of X.
Both calls have X first, so both have the grid of X.

Part 3 cuts chunks of 40 rows from the plan of X beside a second signal, as a rigorous call does
(`RowPlan.cut`). It compares the rows of each chunk with the same rows of the whole plan. The second signal is a
categorical or a continuous one, 0.3, 0.44 or 0.48 periods late.

Part 4 estimates `nmi.mi(X, labels, window_size=0.01)` for white noise X and the sign of X as the label. The
exact value is 1 bit.

Run it with `python plan/part2/established/labels_beside_their_samples.py 2>/dev/null`. It takes about two
minutes. The lines below are its output of 11 Dec 2026 on commit ae32624, after F-37 and F-38.

Part 1 | X and the labels have the same time stamps
a regular clock at 100 Hz, up to 0.00 periods off one line, window of 1 sample | route unfold | two continuous signals keep 20000 windows, X and the labels keep 20000 | right 20000, next 0, with an empty slot 0
a regular clock at 100 Hz, up to 0.00 periods off one line, window of 5 samples | route unfold | two continuous signals keep 4000 windows, X and the labels keep 4000 | right 4000, next 0, with an empty slot 0
100 Hz with a jitter of 5 % of a period, up to 0.20 periods off one line, window of 1 sample | route grid | two continuous signals keep 20000 windows, X and the labels keep 20000 | right 20000, next 0, with an empty slot 0
100 Hz with a jitter of 5 % of a period, up to 0.20 periods off one line, window of 5 samples | route grid | two continuous signals keep 4000 windows, X and the labels keep 4000 | right 4000, next 0, with an empty slot 0
100.02 Hz with a jitter of 1 % of a period, up to 0.04 periods off one line, window of 1 sample | route grid | two continuous signals keep 19996 windows, X and the labels keep 19996 | right 19996, next 0, with an empty slot 0
100.02 Hz with a jitter of 1 % of a period, up to 0.04 periods off one line, window of 5 samples | route grid | two continuous signals keep 3999 windows, X and the labels keep 3999 | right 3999, next 0, with an empty slot 0
each interval is 10 ms with a noise of 1 %, up to 0.84 periods off one line, window of 1 sample | route grid | two continuous signals keep 20000 windows, X and the labels keep 20000 | right 20000, next 0, with an empty slot 0
each interval is 10 ms with a noise of 1 %, up to 0.84 periods off one line, window of 5 samples | route grid | two continuous signals keep 4000 windows, X and the labels keep 4000 | right 4000, next 0, with an empty slot 0
each interval is 10 ms with a noise of 2 %, up to 1.30 periods off one line, window of 1 sample | route grid | two continuous signals keep 19995 windows, X and the labels keep 19995 | right 19995, next 0, with an empty slot 0
each interval is 10 ms with a noise of 2 %, up to 1.30 periods off one line, window of 5 samples | route grid | two continuous signals keep 3999 windows, X and the labels keep 3999 | right 3999, next 0, with an empty slot 0
a rate that falls by 0.04 % over the recording, up to 0.67 periods off one line, window of 1 sample | route grid | two continuous signals keep 20003 windows, X and the labels keep 20003 | right 20003, next 0, with an empty slot 0
a rate that falls by 0.04 % over the recording, up to 0.67 periods off one line, window of 5 samples | route grid | two continuous signals keep 4000 windows, X and the labels keep 4000 | right 4000, next 0, with an empty slot 0
a rate that falls by 0.2 % over the recording, up to 3.33 periods off one line, window of 1 sample | route grid | two continuous signals keep 20019 windows, X and the labels keep 20019 | right 20019, next 0, with an empty slot 0
a rate that falls by 0.2 % over the recording, up to 3.33 periods off one line, window of 5 samples | route grid | two continuous signals keep 4003 windows, X and the labels keep 4003 | right 4003, next 0, with an empty slot 0
Part 2 | the labels and a continuous W on a second clock d periods after the clock of X, with a jitter of 1 % of a period
d = 0.3 | 799 rows | the labels of the samples of W in 799 rows | the first row holds the samples [1, 2] of W and the labels of the samples [1, 2]
d = 0.4 | 799 rows | the labels of the samples of W in 799 rows | the first row holds the samples [1, 2] of W and the labels of the samples [1, 2]
d = 0.44 | 799 rows | the labels of the samples of W in 799 rows | the first row holds the samples [1, 2] of W and the labels of the samples [1, 2]
d = 0.46 | 799 rows | the labels of the samples of W in 799 rows | the first row holds the samples [0, 1] of W and the labels of the samples [0, 1]
d = 0.48 | 799 rows | the labels of the samples of W in 799 rows | the first row holds the samples [0, 1] of W and the labels of the samples [0, 1]
d = 0.499 | 799 rows | the labels of the samples of W in 799 rows | the first row holds the samples [0, 1] of W and the labels of the samples [0, 1]
d = 0.52 | 799 rows | the labels of the samples of W in 799 rows | the first row holds the samples [0, 1] of W and the labels of the samples [0, 1]
d = 0.56 | 799 rows | the labels of the samples of W in 799 rows | the first row holds the samples [0, 1] of W and the labels of the samples [0, 1]
d = 0.7 | 799 rows | the labels of the samples of W in 799 rows | the first row holds the samples [0, 1] of W and the labels of the samples [0, 1]
Part 3 | chunks of 40 rows against the same rows of the whole plan, jitter of 5 % of a period in both clocks
labels 0.3 periods late, window of 1 sample | 0 of 113 chunks hold other rows than the whole plan (0 rows)
labels 0.3 periods late, window of 5 samples | 0 of 22 chunks hold other rows than the whole plan (0 rows)
a continuous signal 0.3 periods late, window of 1 sample | 0 of 113 chunks hold other rows than the whole plan (0 rows)
a continuous signal 0.3 periods late, window of 5 samples | 0 of 22 chunks hold other rows than the whole plan (0 rows)
labels 0.44 periods late, window of 1 sample | 0 of 113 chunks hold other rows than the whole plan (0 rows)
labels 0.44 periods late, window of 5 samples | 0 of 22 chunks hold other rows than the whole plan (0 rows)
a continuous signal 0.44 periods late, window of 1 sample | 0 of 113 chunks hold other rows than the whole plan (0 rows)
a continuous signal 0.44 periods late, window of 5 samples | 0 of 22 chunks hold other rows than the whole plan (0 rows)
labels 0.48 periods late, window of 1 sample | 0 of 113 chunks hold other rows than the whole plan (0 rows)
labels 0.48 periods late, window of 5 samples | 0 of 22 chunks hold other rows than the whole plan (0 rows)
a continuous signal 0.48 periods late, window of 1 sample | 0 of 113 chunks hold other rows than the whole plan (0 rows)
a continuous signal 0.48 periods late, window of 5 samples | 0 of 22 chunks hold other rows than the whole plan (0 rows)
Part 4 | nmi.mi(X, labels, window_size=0.01) for white noise X and its sign as the label, exact value 1 bit
a regular clock at 100 Hz | estimate 0.99 bits | 20000 of 20000 windows kept | warnings about dropped windows: 0
100.02 Hz with a jitter of 1 % of a period | estimate 0.99 bits | 19995 of 19995 windows kept | warnings about dropped windows: 0
each interval is 10 ms with a noise of 1 % | estimate 0.99 bits | 19998 of 19998 windows kept | warnings about dropped windows: 0
each interval is 10 ms with a noise of 2 % | estimate 0.99 bits | 19995 of 19995 windows kept | warnings about dropped windows: 0

On commit 2034380, after F-32 and before F-37, the lines below differed. Every other line was the same.

Part 1 | X and the labels have the same time stamps
100.02 Hz with a jitter of 1 % of a period, up to 0.04 periods off one line, window of 1 sample | route grid | two continuous signals keep 19996 windows, X and the labels keep 19996 | right 18996, next 1000, with an empty slot 0
100.02 Hz with a jitter of 1 % of a period, up to 0.04 periods off one line, window of 5 samples | route grid | two continuous signals keep 3999 windows, X and the labels keep 3999 | right 3799, next 200, with an empty slot 0
each interval is 10 ms with a noise of 2 %, up to 1.30 periods off one line, window of 1 sample | route grid | two continuous signals keep 19995 windows, X and the labels keep 18397 | right 17697, next 668, with an empty slot 0
each interval is 10 ms with a noise of 2 %, up to 1.30 periods off one line, window of 5 samples | route grid | two continuous signals keep 3999 windows, X and the labels keep 3999 | right 3532, next 292, with an empty slot 324
a rate that falls by 0.04 % over the recording, up to 0.67 periods off one line, window of 1 sample | route grid | two continuous signals keep 20003 windows, X and the labels keep 19311 | right 18421, next 890, with an empty slot 0
a rate that falls by 0.04 % over the recording, up to 0.67 periods off one line, window of 5 samples | route grid | two continuous signals keep 4000 windows, X and the labels keep 4000 | right 3684, next 316, with an empty slot 104
a rate that falls by 0.2 % over the recording, up to 3.33 periods off one line, window of 1 sample | route grid | two continuous signals keep 20019 windows, X and the labels keep 7347 | right 7194, next 152, with an empty slot 0
a rate that falls by 0.2 % over the recording, up to 3.33 periods off one line, window of 5 samples | route grid | two continuous signals keep 4003 windows, X and the labels keep 4003 | right 1438, next 493, with an empty slot 2534
Part 2 | the labels and a continuous W on a second clock d periods after the clock of X, with a jitter of 1 % of a period
d = 0.46 | 799 rows | the labels of the samples of W in 0 rows | the first row holds the samples [0, 1] of W and the labels of the samples [1, 2]
d = 0.48 | 799 rows | the labels of the samples of W in 0 rows | the first row holds the samples [0, 1] of W and the labels of the samples [1, 2]
d = 0.499 | 799 rows | the labels of the samples of W in 0 rows | the first row holds the samples [0, 1] of W and the labels of the samples [1, 2]
Part 3 | chunks of 40 rows against the same rows of the whole plan, jitter of 5 % of a period in both clocks
labels 0.44 periods late, window of 1 sample | 3 of 113 chunks hold other rows than the whole plan (9 rows)
a continuous signal 0.44 periods late, window of 1 sample | 35 of 113 chunks hold other rows than the whole plan (340 rows)
labels 0.48 periods late, window of 1 sample | 76 of 113 chunks hold other rows than the whole plan (1385 rows)
labels 0.48 periods late, window of 5 samples | 8 of 22 chunks hold other rows than the whole plan (80 rows)
Part 4 | nmi.mi(X, labels, window_size=0.01) for white noise X and its sign as the label, exact value 1 bit
100.02 Hz with a jitter of 1 % of a period | estimate 0.84 bits | 19995 of 19995 windows kept | warnings about dropped windows: 0
each interval is 10 ms with a noise of 1 % | estimate 0.97 bits | 19834 of 19998 windows kept | warnings about dropped windows: 0
each interval is 10 ms with a noise of 2 % | estimate 0.83 bits | 13245 of 19995 windows kept | warnings about dropped windows: 0

On commit da39d55, before the batch `bugs`, the lines below differed from the output of commit ae32624.

Part 1 | X and the labels have the same time stamps
100 Hz with a jitter of 5 % of a period, up to 0.20 periods off one line, window of 1 sample | route grid | two continuous signals keep 20000 windows, X and the labels keep 16727 | right 12543, next 4184, with an empty slot 0
100 Hz with a jitter of 5 % of a period, up to 0.20 periods off one line, window of 5 samples | route grid | two continuous signals keep 4000 windows, X and the labels keep 4000 | right 941, next 134, with an empty slot 2694
100.02 Hz with a jitter of 1 % of a period, up to 0.04 periods off one line, window of 1 sample | route grid | two continuous signals keep 19996 windows, X and the labels keep 19887 | right 8896, next 10988, with an empty slot 3
100.02 Hz with a jitter of 1 % of a period, up to 0.04 periods off one line, window of 5 samples | route grid | two continuous signals keep 3999 windows, X and the labels keep 3999 | right 1750, next 2181, with an empty slot 90
each interval is 10 ms with a noise of 1 %, up to 0.84 periods off one line, window of 1 sample | route grid | two continuous signals keep 20000 windows, X and the labels keep 19906 | right 7201, next 12705, with an empty slot 0
each interval is 10 ms with a noise of 1 %, up to 0.84 periods off one line, window of 5 samples | route grid | two continuous signals keep 4000 windows, X and the labels keep 4000 | right 1399, next 2516, with an empty slot 88
each interval is 10 ms with a noise of 2 %, up to 1.30 periods off one line, window of 1 sample | route grid | two continuous signals keep 19995 windows, X and the labels keep 19838 | right 9404, next 10397, with an empty slot 4
each interval is 10 ms with a noise of 2 %, up to 1.30 periods off one line, window of 5 samples | route grid | two continuous signals keep 3999 windows, X and the labels keep 3999 | right 1815, next 2026, with an empty slot 143
a rate that falls by 0.04 % over the recording, up to 0.67 periods off one line, window of 1 sample | route grid | two continuous signals keep 20003 windows, X and the labels keep 20000 | right 10288, next 9711, with an empty slot 0
a rate that falls by 0.04 % over the recording, up to 0.67 periods off one line, window of 5 samples | route grid | two continuous signals keep 4000 windows, X and the labels keep 4000 | right 2001, next 1971, with an empty slot 59
a rate that falls by 0.2 % over the recording, up to 3.33 periods off one line, window of 1 sample | route grid | two continuous signals keep 20019 windows, X and the labels keep 20001 | right 8263, next 11737, with an empty slot 0
a rate that falls by 0.2 % over the recording, up to 3.33 periods off one line, window of 5 samples | route grid | two continuous signals keep 4003 windows, X and the labels keep 4003 | right 1590, next 2375, with an empty slot 78
Part 2 | the labels and a continuous W on a second clock d periods after the clock of X, with a jitter of 1 % of a period
d = 0.46 | 799 rows | the labels of the samples of W in 0 rows | the first row holds the samples [0, 1] of W and the labels of the samples [1, 2]
d = 0.48 | 799 rows | the labels of the samples of W in 0 rows | the first row holds the samples [0, 1] of W and the labels of the samples [1, 2]
d = 0.499 | 799 rows | the labels of the samples of W in 0 rows | the first row holds the samples [0, 1] of W and the labels of the samples [1, 2]
d = 0.52 | 799 rows | the labels of the samples of W in 0 rows | the first row holds the samples [0, 1] of W and the labels of the samples [1, 2]
d = 0.56 | 799 rows | the labels of the samples of W in 0 rows | the first row holds the samples [0, 1] of W and the labels of the samples [1, 2]
d = 0.7 | 799 rows | the labels of the samples of W in 0 rows | the first row holds the samples [0, 1] of W and the labels of the samples [1, 2]
Part 3 | chunks of 40 rows against the same rows of the whole plan, jitter of 5 % of a period in both clocks
a continuous signal 0.44 periods late, window of 1 sample | 35 of 113 chunks hold other rows than the whole plan (340 rows)
Part 4 | nmi.mi(X, labels, window_size=0.01) for white noise X and its sign as the label, exact value 1 bit
100.02 Hz with a jitter of 1 % of a period | estimate 0.16 bits | 19892 of 19995 windows kept | warnings about dropped windows: 0
each interval is 10 ms with a noise of 1 % | estimate 0.03 bits | 19874 of 19998 windows kept | warnings about dropped windows: 0
each interval is 10 ms with a noise of 2 % | estimate 0.22 bits | 19791 of 19995 windows kept | warnings about dropped windows: 0
"""
import warnings

import numpy as np

import neural_mi as nmi

K, P, N = 50, 0.01, 20000


def rows_of(first, second, window):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return nmi.data.create_dataset(first, second, window_size=window)


def cont(stamps):
    return nmi.Continuous(np.arange(len(stamps), dtype=float)[:, None], timestamps=stamps)


def cat(stamps):
    return nmi.Categorical(np.arange(len(stamps)) % K, timestamps=stamps, encoding_method='full_trajectory')


def labels_of(rows, key='y'):
    data = np.asarray(rows.signal(key).data)[:, 0, :]
    slots = data.reshape(len(data), -1, K)
    return np.where(slots.sum(2) > 0, slots.argmax(2), -1)


def samples_of(rows, key='x'):
    return np.rint(np.asarray(rows.signal(key).data)[:, 0, :]).astype(int)


def off_one_line(stamps):
    """How far the stamps lie off their least-squares line, in periods."""
    k = np.arange(len(stamps))
    slope, intercept = np.polyfit(k, stamps, 1)
    return float(np.max(np.abs(stamps - (slope * k + intercept))) / slope)


def the_stamps():
    rng = np.random.default_rng(5)
    k = np.arange(N)
    yield "a regular clock at 100 Hz", k * P
    yield "100 Hz with a jitter of 5 % of a period", k * P + rng.normal(0, 0.05 * P, N)
    yield "100.02 Hz with a jitter of 1 % of a period", k / 100.02 + rng.normal(0, 0.01 / 100.02, N)
    yield "each interval is 10 ms with a noise of 1 %", np.concatenate([[0.0], np.cumsum(P * (1 + rng.normal(0, 0.01, N - 1)))])
    yield "each interval is 10 ms with a noise of 2 %", np.concatenate([[0.0], np.cumsum(P * (1 + rng.normal(0, 0.02, N - 1)))])
    yield "a rate that falls by 0.04 % over the recording", P * k * (1 + 2e-4 * k / N)
    yield "a rate that falls by 0.2 % over the recording", P * k * (1 + 1e-3 * k / N)


def part_1():
    print("Part 1 | X and the labels have the same time stamps")
    for name, stamps in the_stamps():
        for window, words in ((0.01, "1 sample"), (0.05, "5 samples")):
            both = rows_of(cont(stamps), cont(stamps), window)
            rows = rows_of(cont(stamps), cat(stamps), window)
            lab, sam = labels_of(rows), samples_of(rows)[:, :labels_of(rows).shape[1]]
            right = np.all(lab == sam % K, axis=1)
            following = np.all((lab == (sam + 1) % K) | (lab < 0), axis=1) & ~right & (lab >= 0).any(axis=1)
            empty = (lab < 0).any(axis=1)
            print(f"{name}, up to {off_one_line(stamps):.2f} periods off one line, window of {words} | route {rows.plan.route} | "
                  f"two continuous signals keep {both.n_windows_retained} windows, X and the labels keep {rows.n_windows_retained} | "
                  f"right {int(right.sum())}, next {int(following.sum())}, with an empty slot {int(empty.sum())}")


def part_2():
    print("Part 2 | the labels and a continuous W on a second clock d periods after the clock of X, with a jitter of 1 % of a period")
    n = 4000
    t = np.arange(n) * P
    rng = np.random.default_rng(7)
    late = rng.normal(0, 0.01 * P, n)
    for d in (0.30, 0.40, 0.44, 0.46, 0.48, 0.499, 0.52, 0.56, 0.70):
        ry = rows_of(cont(t), cat(t + d * P + late), 0.05)
        rw = rows_of(cont(t), cont(t + d * P + late), 0.05)
        ty, tw = np.round(np.asarray(ry.window_times), 9), np.round(np.asarray(rw.window_times), 9)
        _, iy, iw = np.intersect1d(ty, tw, return_indices=True)
        lab, sam = labels_of(ry)[iy], samples_of(rw, 'y')[iw]
        same = np.all(lab == sam % K, axis=1)
        print(f"d = {d:g} | {len(iy)} rows | the labels of the samples of W in {int(same.sum())} rows | the first row holds the samples "
              f"{sam[0, :2].tolist()} of W and the labels of the samples {lab[0, :2].tolist()}")


def part_3():
    print("Part 3 | chunks of 40 rows against the same rows of the whole plan, jitter of 5 % of a period in both clocks")
    n = 6000
    t = np.arange(n) * P
    rng = np.random.default_rng(2)
    jx, jy = rng.normal(0, 0.05 * P, n), rng.normal(0, 0.05 * P, n)

    def seven(stamps):
        # Seven labels, so that every chunk holds every label and has the width of the whole plan.
        return nmi.Categorical(np.arange(len(stamps)) % 7, timestamps=stamps, encoding_method='full_trajectory')

    for d in (0.30, 0.44, 0.48):
        for kind, make in (("labels", seven), ("a continuous signal", cont)):
            for window, words in ((0.01, "1 sample"), (0.05, "5 samples")):
                plan = rows_of(cont(t + jx), make(t + d * P + jy), window).plan
                whole = np.asarray(plan.rows()['windows']['y'])
                chunks = differing = rows = 0
                for lo in range(0, len(whole) - 40, 53):
                    part = np.asarray(plan.cut(np.arange(lo, lo + 40)).rows()['windows']['y'])
                    chunks += 1
                    differ = (part != whole[lo:lo + 40]).reshape(40, -1).any(axis=1)
                    differing += int(differ.any())
                    rows += int(differ.sum())
                print(f"{kind} {d:g} periods late, window of {words} | {differing} of {chunks} chunks hold other rows than the whole plan "
                      f"({rows} rows)")


def part_4():
    print("Part 4 | nmi.mi(X, labels, window_size=0.01) for white noise X and its sign as the label, exact value 1 bit")
    rng = np.random.default_rng(11)
    n = 20000
    k = np.arange(n)
    values = rng.normal(size=n)
    cases = [("a regular clock at 100 Hz", k * P),
             ("100.02 Hz with a jitter of 1 % of a period", k / 100.02 + rng.normal(0, 0.01 / 100.02, n)),
             ("each interval is 10 ms with a noise of 1 %", np.concatenate([[0.0], np.cumsum(P * (1 + rng.normal(0, 0.01, n - 1)))])),
             ("each interval is 10 ms with a noise of 2 %", np.concatenate([[0.0], np.cumsum(P * (1 + rng.normal(0, 0.02, n - 1)))]))]
    for name, stamps in cases:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.mi(nmi.Continuous(values[:, None], timestamps=stamps),
                            nmi.Categorical((values > 0).astype(int), timestamps=stamps), window_size=0.01,
                            training=nmi.Training(max_epochs=40, patience=10), seed=0, show_progress=False, verbose=False)
        about_windows = [str(w.message) for w in caught if 'windows' in str(w.message) and 'dropped' in str(w.message)]
        row = result.repeats.iloc[0]
        print(f"{name} | estimate {result.estimate:.2f} bits | {int(row['n_windows_retained'])} of {int(row['n_windows_built'])} windows kept | "
              f"warnings about dropped windows: {len(about_windows)}")


if __name__ == '__main__':
    part_1()
    part_2()
    part_3()
    part_4()
