"""A spike on an edge, in the chunks of a plan and with time stamps in Unix time.

F-33 gave the two readers of spikes a tolerance. A spike less than a millionth of a bin before an edge counts in
the bin and the window that start there (`spikes_in_windows` in `data/processors/spikes.py` and the bins of
`data/processors/binned.py`). The audit wrote this script on 11 Dec 2026, when it reviewed the batch `bugs`. It
tests two places that F-33 did not name.

Part 1 cuts chunks of 50 rows from a plan, as a rigorous call does (`RowPlan.cut`), and compares the rows of each
chunk with the same rows of the whole plan. One spike lies one float number before the start of every window.
Another spike lies 4 ms after every sample of the clock. Before F-38 the cut of a chunk had no tolerance, so the
first row of a chunk lost the first of these spikes.

Part 2 puts one spike on the first edge of every bin, beside a continuous signal on the same clock, with time
stamps that start at 0 s, at 1000 s and at 1.7e9 s (Unix time). The spike times are written in two ways that
give the same times up to rounding. Every bin of every row should hold one spike. F-23, item 10, has the rows
that hold another count.

Run it with `python plan/part2/established/spikes_on_edges_after_the_fix.py 2>/dev/null`. The lines below are its
output of 11 Dec 2026 on commit ae32624, after F-38.

Part 1 | chunks of 50 rows against the same rows of the whole plan, one spike one float number before every start
binned spikes, window 0.02 s | row 1 of the whole plan [2.0, 1.0] | 0 of 40 chunks hold other rows than the whole plan, 0 of them in their first row only
binned spikes, window 0.05 s | row 1 of the whole plan [2.0, 1.0, 1.0, 1.0, 1.0] | 0 of 15 chunks hold other rows than the whole plan, 0 of them in their first row only
spike times, window 0.02 s | row 1 of the whole plan [0.0, 0.004, 0.014, 0.0] | 0 of 40 chunks hold other rows than the whole plan, 0 of them in their first row only
spike times, window 0.05 s | row 1 of the whole plan [0.0, 0.004, 0.014, 0.024, 0.034, 0.044, 0.0] | 0 of 15 chunks hold other rows than the whole plan, 0 of them in their first row only
Part 2 | one spike on the first edge of every bin, beside a continuous signal on the same clock
origin 0 s, bins of 0.01 s, spike times as origin + k * bin | another count than one spike in each bin in 0 of 1500 rows of 2 bins and in 0 of 500 rows of 6 bins
origin 0 s, bins of 0.01 s, spike times rounded to a microsecond | another count than one spike in each bin in 0 of 1500 rows of 2 bins and in 0 of 500 rows of 6 bins
origin 0 s, bins of 0.001 s, spike times as origin + k * bin | another count than one spike in each bin in 0 of 14998 rows of 2 bins and in 0 of 5000 rows of 6 bins
origin 0 s, bins of 0.001 s, spike times rounded to a microsecond | another count than one spike in each bin in 0 of 14998 rows of 2 bins and in 0 of 5000 rows of 6 bins
origin 1000 s, bins of 0.01 s, spike times as origin + k * bin | another count than one spike in each bin in 0 of 1500 rows of 2 bins and in 0 of 500 rows of 6 bins
origin 1000 s, bins of 0.01 s, spike times rounded to a microsecond | another count than one spike in each bin in 0 of 1500 rows of 2 bins and in 0 of 500 rows of 6 bins
origin 1000 s, bins of 0.001 s, spike times as origin + k * bin | another count than one spike in each bin in 0 of 14998 rows of 2 bins and in 0 of 5000 rows of 6 bins
origin 1000 s, bins of 0.001 s, spike times rounded to a microsecond | another count than one spike in each bin in 0 of 14998 rows of 2 bins and in 0 of 5000 rows of 6 bins
origin 1.7e+09 s, bins of 0.01 s, spike times as origin + k * bin | another count than one spike in each bin in 0 of 1500 rows of 2 bins and in 2 of 500 rows of 6 bins
origin 1.7e+09 s, bins of 0.01 s, spike times rounded to a microsecond | another count than one spike in each bin in 0 of 1500 rows of 2 bins and in 2 of 500 rows of 6 bins
origin 1.7e+09 s, bins of 0.001 s, spike times as origin + k * bin | another count than one spike in each bin in 4 of 14998 rows of 2 bins and in 4 of 5000 rows of 6 bins
origin 1.7e+09 s, bins of 0.001 s, spike times rounded to a microsecond | another count than one spike in each bin in 4 of 14998 rows of 2 bins and in 4 of 5000 rows of 6 bins
the distance between two float numbers at 1.7e9 s is 2.4e-07 s | a millionth of a bin of 0.01 s is 1e-08 s and of a bin of 0.001 s is 1e-09 s

On commit 2034380, after F-33 and before F-38, the lines below differed. Every other line was the same.

Part 1 | chunks of 50 rows against the same rows of the whole plan, one spike one float number before every start
binned spikes, window 0.02 s | row 1 of the whole plan [2.0, 1.0] | 40 of 40 chunks hold other rows than the whole plan, 40 of them in their first row only
binned spikes, window 0.05 s | row 1 of the whole plan [2.0, 1.0, 1.0, 1.0, 1.0] | 15 of 15 chunks hold other rows than the whole plan, 15 of them in their first row only
spike times, window 0.02 s | row 1 of the whole plan [0.0, 0.004, 0.014, 0.0] | 40 of 40 chunks hold other rows than the whole plan, 40 of them in their first row only
spike times, window 0.05 s | row 1 of the whole plan [0.0, 0.004, 0.014, 0.024, 0.034, 0.044, 0.0] | 15 of 15 chunks hold other rows than the whole plan, 15 of them in their first row only

On commit da39d55, before the batch `bugs`, the lines below differed from the output of commit ae32624.

Part 1 | chunks of 50 rows against the same rows of the whole plan, one spike one float number before every start
binned spikes, window 0.02 s | row 1 of the whole plan [1.0, 2.0] | 0 of 40 chunks hold other rows than the whole plan, 0 of them in their first row only
binned spikes, window 0.05 s | row 1 of the whole plan [1.0, 1.0, 1.0, 1.0, 2.0] | 0 of 15 chunks hold other rows than the whole plan, 0 of them in their first row only
spike times, window 0.02 s | row 1 of the whole plan [0.004, 0.014, 0.02, 0.0] | 0 of 40 chunks hold other rows than the whole plan, 0 of them in their first row only
spike times, window 0.05 s | row 1 of the whole plan [0.004, 0.014, 0.024, 0.034, 0.044, 0.05, 0.0] | 0 of 15 chunks hold other rows than the whole plan, 0 of them in their first row only
Part 2 | one spike on the first edge of every bin, beside a continuous signal on the same clock
origin 0 s, bins of 0.01 s, spike times as origin + k * bin | another count than one spike in each bin in 880 of 1500 rows of 2 bins and in 222 of 500 rows of 6 bins
origin 0 s, bins of 0.01 s, spike times rounded to a microsecond | another count than one spike in each bin in 1037 of 1500 rows of 2 bins and in 289 of 500 rows of 6 bins
origin 0 s, bins of 0.001 s, spike times as origin + k * bin | another count than one spike in each bin in 6941 of 14998 rows of 2 bins and in 3631 of 5000 rows of 6 bins
origin 0 s, bins of 0.001 s, spike times rounded to a microsecond | another count than one spike in each bin in 8306 of 14998 rows of 2 bins and in 3664 of 5000 rows of 6 bins
origin 1000 s, bins of 0.01 s, spike times as origin + k * bin | another count than one spike in each bin in 3 of 1500 rows of 2 bins and in 1 of 500 rows of 6 bins
origin 1000 s, bins of 0.01 s, spike times rounded to a microsecond | another count than one spike in each bin in 3 of 1500 rows of 2 bins and in 1 of 500 rows of 6 bins
origin 1000 s, bins of 0.001 s, spike times as origin + k * bin | another count than one spike in each bin in 1 of 14998 rows of 2 bins and in 2 of 5000 rows of 6 bins
origin 1000 s, bins of 0.001 s, spike times rounded to a microsecond | another count than one spike in each bin in 1 of 14998 rows of 2 bins and in 2 of 5000 rows of 6 bins
origin 1.7e+09 s, bins of 0.01 s, spike times as origin + k * bin | another count than one spike in each bin in 6 of 1500 rows of 2 bins and in 2 of 500 rows of 6 bins
origin 1.7e+09 s, bins of 0.01 s, spike times rounded to a microsecond | another count than one spike in each bin in 6 of 1500 rows of 2 bins and in 2 of 500 rows of 6 bins
"""
import warnings

import numpy as np

import neural_mi as nmi

P = 0.01


def rows_of(first, second, window):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return nmi.data.create_dataset(first, second, window_size=window)


def part_1():
    print("Part 1 | chunks of 50 rows against the same rows of the whole plan, one spike one float number before every start")
    k = np.arange(3000)
    t = k * P
    clock = nmi.Continuous(k.astype(float)[:, None], timestamps=t)
    for kind in ('binned spikes', 'spike times'):
        for window in (0.02, 0.05):
            starts = np.asarray(rows_of(nmi.Spikes([t + 0.004], bin_size=P), clock, window).plan.rows()['times'])
            spikes = np.sort(np.concatenate([np.nextafter(starts[1:], -np.inf), t + 0.004]))
            x = nmi.Spikes([spikes], bin_size=P) if kind == 'binned spikes' else nmi.Spikes([spikes])
            plan = rows_of(x, clock, window).plan
            whole = np.asarray(plan.rows()['windows']['x'])
            chunks = differing = first_row_only = 0
            for lo in range(1, len(whole) - 50, 37):
                part = np.asarray(plan.cut(np.arange(lo, lo + 50)).rows()['windows']['x'])
                chunks += 1
                same_shape = part.shape == whole[lo:lo + 50].shape
                differing += int(not same_shape or not np.array_equal(part, whole[lo:lo + 50]))
                first_row_only += int(same_shape and not np.array_equal(part[0], whole[lo])
                                      and np.array_equal(part[1:], whole[lo + 1:lo + 50]))
            print(f"{kind}, window {window:g} s | row 1 of the whole plan {np.round(whole[1, 0].astype(float), 3).tolist()} | {differing} of {chunks} "
                  f"chunks hold other rows than the whole plan, {first_row_only} of them in their first row only")


def part_2():
    print("Part 2 | one spike on the first edge of every bin, beside a continuous signal on the same clock")
    n = 3000
    k = np.arange(n)
    for origin in (0.0, 1000.0, 1.7e9):
        for bin_size, per_bin in ((0.01, 1), (0.001, 10)):
            stamps = origin + k * P
            edges = np.arange(n * per_bin)
            written = {"as origin + k * bin": origin + edges * bin_size,
                       "rounded to a microsecond": np.round(origin + edges * bin_size, 6)}
            for how, spikes in written.items():
                found = []
                for n_bins in (2, 6):
                    rows = rows_of(nmi.Spikes([spikes], bin_size=bin_size), nmi.Continuous(k.astype(float)[:, None], timestamps=stamps),
                                   n_bins * bin_size)
                    counts = np.rint(np.asarray(rows.stream('x').data)[:, 0, :]).astype(int)
                    found.append(f"{int((counts != 1).any(1).sum())} of {len(counts)} rows of {n_bins} bins")
                print(f"origin {origin:g} s, bins of {bin_size:g} s, spike times {how} | another count than one spike in each bin in "
                      f"{' and in '.join(found)}")
    print(f"the distance between two float numbers at 1.7e9 s is {np.spacing(1.7e9):.1e} s | a millionth of a bin of 0.01 s is 1e-08 s "
          f"and of a bin of 0.001 s is 1e-09 s")


if __name__ == '__main__':
    part_1()
    part_2()
