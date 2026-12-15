"""Which sample a window starts with when the time stamps of a signal drift (F-64 and point 22 of "What waits for the
owner" in plan/part2/6_audit_fixes.md).

A window of a signal that is read by its samples starts with one sample. Two sentences of the plan say which one.
Item 3 of "The rule in detail" names "the sample nearest to the start of the window, and the earlier one at a tie".
W-13, "As executed", reads it on the clock of the stretch, the least-squares line of the stamps: "A start between two
samples of one stretch reads the sample that is nearer on that clock." The line removes the small errors of the
stamps, so a second signal half a period off the grid keeps one alignment from row to row (item 8). The two sentences
agree while the stamps lie on their line. They differ where the stamps leave it. The question holds for every window
of a call, with the offset of the windows on or off, in the training rows and in the held-out rows.

The script compares three readers on five kinds of time stamps at 100 Hz.

    a  grid.nearest_samples, the reader of the library today
    b  the reader of today where both samples around a start lie within a quarter of a period of the clock, and the
       nearer of the two by their time stamps elsewhere. Item 2 of "The rule in detail" takes the stamps of a clock to
       be off by less than a quarter of a period.
    c  the nearer of the two samples by their time stamps, everywhere

Each reader takes the earlier sample up to 0.55 of the way to the later one, as the library does at a tie.

Part 0 prints one window of the recording whose rate falls, with the time stamps of the samples around its start.

Part 1 counts the starts that read another sample than item 3 gives on the time stamps. It also gives the largest
distance of a start from the sample that it reads. The grid starts on the first sample and steps by the window.
Reader c is the rule of item 3 on the time stamps, so its count is 0.

Part 2 is the case of item 8. A second signal lies d periods after the grid, and its stamps have small errors. The
part counts the rows whose alignment differs from the alignment of most rows.

Part 3 measures what a wrong first sample costs. X is white noise on the stamps. Y lies on a regular clock and holds,
at each of its samples, the value of the sample of X that item 3 gives for that time, plus noise. nmi.mi(X, Y,
window_size=0.01) with the Gaussian estimator reads the rows of the library. The other two numbers give the same
estimator the rows of the readers b and c, built by hand. The exact value for rows that pair each sample of X with
its value in Y is 2.04 bits.

Run it with

    python plan/part2/established/a_window_on_stamps_that_drift.py 2>/dev/null

It takes about 5 seconds.

Output on 12369ec (15 Dec 2026):

Part 0 | one window of the recording whose rate falls by 0.2 %
the window starts at 112.8500 s | the clock of the library puts sample k at -0.0333 s + k * 10.0100 ms
sample 11278 | stamped 112.8436 s, -6.4 ms from the start | on the clock of the library at 112.8594 s, +9.4 ms from the start | read by a
sample 11279 | stamped 112.8536 s, +3.6 ms from the start | on the clock of the library at 112.8695 s, +19.5 ms from the start | read by b, c
sample 11280 | stamped 112.8636 s, +13.6 ms from the start | on the clock of the library at 112.8795 s, +29.5 ms from the start
Part 1 | the starts that read another sample than item 3 gives on the time stamps, window and step of 0.01 s
a regular clock, each stamp off by about 2 % of a period, up to 0.08 periods off the clock | a: 0 of 19999 starts, up to 0.09 periods from the sample | b: 0 of 19999 starts, up to 0.09 periods from the sample | c: 0 of 19999 starts, up to 0.09 periods from the sample
a regular clock, each stamp off by about 10 % of a period, up to 0.44 periods off the clock | a: 0 of 19999 starts, up to 0.40 periods from the sample | b: 0 of 19999 starts, up to 0.40 periods from the sample | c: 0 of 19999 starts, up to 0.40 periods from the sample
each interval is 10 ms with a noise of 1 %, up to 0.84 periods off the clock | a: 3831 of 19998 starts, up to 0.91 periods from the sample | b: 0 of 19998 starts, up to 0.56 periods from the sample | c: 0 of 19998 starts, up to 0.56 periods from the sample
each interval is 10 ms with a noise of 2 %, up to 1.30 periods off the clock | a: 6249 of 19994 starts, up to 1.05 periods from the sample | b: 573 of 19994 starts, up to 0.79 periods from the sample | c: 0 of 19994 starts, up to 0.58 periods from the sample
a rate that falls by 0.2 % over the recording, up to 3.33 periods off the clock | a: 7756 of 20018 starts, up to 1.00 periods from the sample | b: 4 of 20018 starts, up to 0.55 periods from the sample | c: 0 of 20018 starts, up to 0.55 periods from the sample
Part 2 | a second signal d periods after the grid: the rows whose alignment differs from most rows
d = 0.3, each stamp off by about 1% of a period | a: 0 of 3990 rows | b: 0 of 3990 rows | c: 0 of 3990 rows
d = 0.3, each stamp off by about 5% of a period | a: 0 of 3990 rows | b: 0 of 3990 rows | c: 0 of 3990 rows
d = 0.44, each stamp off by about 1% of a period | a: 0 of 3990 rows | b: 0 of 3990 rows | c: 325 of 3990 rows
d = 0.44, each stamp off by about 5% of a period | a: 0 of 3990 rows | b: 0 of 3990 rows | c: 1578 of 3990 rows
d = 0.5, each stamp off by about 1% of a period | a: 0 of 3989 rows | b: 0 of 3989 rows | c: 1 of 3990 rows
d = 0.5, each stamp off by about 5% of a period | a: 0 of 3989 rows | b: 0 of 3989 rows | c: 334 of 3990 rows
d = 0.56, each stamp off by about 1% of a period | a: 0 of 3989 rows | b: 0 of 3989 rows | c: 1 of 3990 rows
d = 0.56, each stamp off by about 5% of a period | a: 0 of 3989 rows | b: 0 of 3989 rows | c: 5 of 3990 rows
Part 3 | nmi.mi(X, Y, window_size=0.01), X on the stamps and Y on a regular clock, exact 2.04 bits for paired rows
a regular clock, each stamp off by about 2 % of a period | the rows of the library: 2.05 bits | a by hand: 2.05 | b by hand: 2.05 | c by hand: 2.05
a regular clock, each stamp off by about 10 % of a period | the rows of the library: 2.05 bits | a by hand: 2.05 | b by hand: 2.05 | c by hand: 2.05
each interval is 10 ms with a noise of 1 % | the rows of the library: 0.71 bits | a by hand: 0.71 | b by hand: 2.04 | c by hand: 2.04
each interval is 10 ms with a noise of 2 % | the rows of the library: 0.43 bits | a by hand: 0.43 | b by hand: 1.53 | c by hand: 2.04
a rate that falls by 0.2 % over the recording | the rows of the library: 0.34 bits | a by hand: 0.34 | b by hand: 2.04 | c by hand: 2.04
"""
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi.data.grid import fitted_clock, nearest_samples, sample_clock, stretches

P, N = 0.01, 20000


def the_stamps():
    rng = np.random.default_rng(5)
    k = np.arange(N)
    return [("a regular clock, each stamp off by about 2 % of a period", k * P + rng.normal(0, 0.02 * P, N)),
            ("a regular clock, each stamp off by about 10 % of a period", k * P + rng.normal(0, 0.10 * P, N)),
            ("each interval is 10 ms with a noise of 1 %", np.concatenate([[0.0], np.cumsum(P * (1 + rng.normal(0, 0.01, N - 1)))])),
            ("each interval is 10 ms with a noise of 2 %", np.concatenate([[0.0], np.cumsum(P * (1 + rng.normal(0, 0.02, N - 1)))])),
            ("a rate that falls by 0.2 % over the recording", P * k * (1 + 1e-3 * k / N))]


def clock_of(stamps):
    period = sample_clock(len(stamps), stamps)[1]
    stretch = stretches(stamps, period, 1.5)
    return period, stretch, fitted_clock(stamps, stretch, period)


def reader_a(stamps, starts, period, stretch, clock):
    return nearest_samples(stamps, starts, period, stretch, clock)


def reader_b(stamps, starts, period, stretch, clock):
    """The reader of today, and the nearer sample by its time stamp where a sample around the start lies a quarter of a
    period or more off the clock."""
    at, hit = nearest_samples(stamps, starts, period, stretch, clock)
    left = np.clip(np.searchsorted(stamps, starts, side='right') - 1, 0, len(stamps) - 2)
    right = left + 1
    off = (np.abs(stamps[left] - clock[left]) >= 0.25 * period) | (np.abs(stamps[right] - clock[right]) >= 0.25 * period)
    inside = (starts >= stamps[left]) & (starts <= stamps[right]) & (stretch[left] == stretch[right])
    share = (starts - stamps[left]) / np.maximum(stamps[right] - stamps[left], 1e-12)
    return np.where(off & inside, np.where(share <= 0.55, left, right), at), hit


def reader_c(stamps, starts, period=None, stretch=None, clock=None):
    """The sample that item 3 gives on the time stamps: the nearer one, the earlier one up to 0.55 of the pause."""
    left = np.clip(np.searchsorted(stamps, starts, side='right') - 1, 0, len(stamps) - 2)
    share = (starts - stamps[left]) / np.maximum(stamps[left + 1] - stamps[left], 1e-12)
    return np.where(share <= 0.55, left, left + 1), np.ones(len(starts), dtype=bool)


READERS = (("a", reader_a), ("b", reader_b), ("c", reader_c))


def part_0():
    print("Part 0 | one window of the recording whose rate falls by 0.2 %")
    name, stamps = the_stamps()[4]
    period, stretch, clock = clock_of(stamps)
    start = 112.85
    read = {letter: int(reader(stamps, np.array([start]), period, stretch, clock)[0][0]) for letter, reader in READERS}
    first = read['c'] - 1
    print(f"the window starts at {start:.4f} s | the clock of the library puts sample k at {clock[0]:.4f} s + k * {period * 1000:.4f} ms")
    for sample in range(first, first + 3):
        readers = ', '.join(letter for letter, at in read.items() if at == sample)
        print(f"sample {sample} | stamped {stamps[sample]:.4f} s, {(stamps[sample] - start) * 1000:+.1f} ms from the start | on the clock of the library at "
              f"{clock[sample]:.4f} s, {(clock[sample] - start) * 1000:+.1f} ms from the start" + (f" | read by {readers}" if readers else ''), flush=True)


def part_1():
    print("Part 1 | the starts that read another sample than item 3 gives on the time stamps, window and step of 0.01 s")
    for name, stamps in the_stamps():
        period, stretch, clock = clock_of(stamps)
        starts = np.arange(stamps[0], stamps[-1] - P, P)
        truth = reader_c(stamps, starts)[0]
        off_line = float(np.max(np.abs(stamps - clock)) / period)
        text = f"{name}, up to {off_line:.2f} periods off the clock"
        for letter, reader in READERS:
            at, hit = reader(stamps, starts, period, stretch, clock)
            other = int((at[hit] != truth[hit]).sum())
            far = float(np.max(np.abs(stamps[at[hit]] - starts[hit])) / period)
            text += f" | {letter}: {other} of {int(hit.sum())} starts, up to {far:.2f} periods from the sample"
        print(text, flush=True)


def part_2():
    print("Part 2 | a second signal d periods after the grid: the rows whose alignment differs from most rows")
    rng = np.random.default_rng(7)
    k = np.arange(4000)
    starts = k[:3990] * P
    for d in (0.30, 0.44, 0.50, 0.56):
        for error in (0.01, 0.05):
            stamps = k * P + d * P + rng.normal(0, error * P, len(k))
            period, stretch, clock = clock_of(stamps)
            text = f"d = {d:g}, each stamp off by about {error:.0%} of a period"
            for letter, reader in READERS:
                at, hit = reader(stamps, starts, period, stretch, clock)
                shift = (at - k[:3990])[hit]
                most = np.bincount(shift - shift.min()).argmax() + shift.min()
                text += f" | {letter}: {int((shift != most).sum())} of {int(hit.sum())} rows"
            print(text, flush=True)


def part_3():
    print("Part 3 | nmi.mi(X, Y, window_size=0.01), X on the stamps and Y on a regular clock, exact 2.04 bits for paired rows")
    for name, stamps in the_stamps():
        rng = np.random.default_rng(11)
        x = rng.standard_normal(N)
        regular = np.arange(stamps[0], stamps[-1] - P, P)
        y = x[reader_c(stamps, regular)[0]] + 0.25 * rng.standard_normal(len(regular))
        text = name
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            library = nmi.mi(nmi.Continuous(x[:, None], timestamps=stamps), nmi.Continuous(y[:, None], timestamps=regular), window_size=P,
                             training=nmi.Training(use_random_window_offset=False), estimator=nmi.Estimator('gaussian'), show_progress=False,
                             verbose=False, seed=0)
            text += f" | the rows of the library: {float(library.dataframe['estimate_mean'].iloc[0]):.2f} bits"
            period, stretch, clock = clock_of(stamps)
            for letter, reader in READERS:
                at, hit = reader(stamps, regular, period, stretch, clock)
                by_hand = nmi.mi(x[at[hit], None], y[hit, None], estimator=nmi.Estimator('gaussian'), show_progress=False, verbose=False, seed=0)
                text += f" | {letter} by hand: {float(by_hand.dataframe['estimate_mean'].iloc[0]):.2f}"
        print(text, flush=True)


if __name__ == '__main__':
    part_0()
    part_1()
    part_2()
    part_3()
