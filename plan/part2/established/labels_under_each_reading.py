"""Which labels a window of a categorical signal holds under four readings, for labels on a clock, for labels that
are slower than the window and for labels at random times.

The audit wrote this script on 11 Dec 2026 for the steps F-39 and F-40 of `6_audit_fixes.md`. The owner had asked
whether the rule of the plan for a window of labels can come back as it is written. This script answers by
running each reading on the same time stamps and the same window starts. It changes nothing in the library. The
two readings by stamps are written in this file.

The four readings are these.

- "the plan as written" holds the labels that are stamped from the start of the window to its end (item 11 of
  "The rule in detail" of `README.md`, and the library before the batch `bugs`).
- "by stamps with the edge of a continuous window" holds the labels that are stamped from e before the start of
  the window to e before its end. e is 0.55 label periods and at most 0.55 windows.
- "today" is `grid.slotted_samples` of the library, the reader since F-37.
- "today with a slot no longer than the window" is the reader of today with the change of F-39. When the label
  period is longer than the window, a window holds its label only when the label is stamped from 0.55 windows
  before the start of the window to 0.45 windows after it.

Part 1 compares the first three readings with a continuous window on the same stamps ("the twin"), for labels on
a clock that is at least as fast as the window. The twin starts with the sample nearest to the start of the window
and holds the samples that follow it (`grid.nearest_samples`). X has 100 samples in a second. Its stamps have a
jitter of 2 % of a period. The windows start on the clock of X, as the library places them.

Part 2 takes one label every 2 s and a window of 0.5 s. It counts the windows that hold each label and gives the
place of a label in the first window that holds it.

Part 3 gives the labels random times, about one every 0.3 s.

Part 4 tests a count for the warning of F-40. The reader of today gives each held label a slot. On a clock a slot
reads a label from 0.55 slots before its time to 0.45 slots after it, and a stamp lies less than a quarter of a
period from its clock (item 2 of "The rule in detail"). A held label whose stamp lies more than 0.8 slots before
the time of its slot, or more than 0.7 slots after it, was therefore not read where it was recorded. A slot is one
label period long and at most as long as the window. The part counts such labels for 22 cases on a clock and for 6
cases on no clock. The audit added it on 12 Dec 2026.

Run it with `python plan/part2/established/labels_under_each_reading.py`. It takes a few seconds. It imports
`_fitted_clock`, `nearest_samples`, `sample_clock`, `samples_in`, `slotted_samples` and `stretches` from
`neural_mi/data/grid.py`. The lines below are its output of 13 Dec 2026 on commit b542968.

Part 1 | labels on a clock that is at least as fast as the window: the windows whose labels are the samples of a continuous window
the stamps of X, window 0.5 s (50 slots), 399 windows | the plan as written: the first label in 196, every label in 96 | by stamps with the edge of a continuous window: the first label in 399, every label in 399 | today: the first label in 399, every label in 399
the clock of X with a jitter of its own, window 0.5 s (50 slots), 399 windows | the plan as written: the first label in 205, every label in 109 | by stamps with the edge of a continuous window: the first label in 399, every label in 399 | today: the first label in 399, every label in 399
a second clock -0.5 periods off, window 0.5 s (50 slots), 399 windows | the plan as written: the first label in 0, every label in 0 | by stamps with the edge of a continuous window: the first label in 394, every label in 389 | today: the first label in 399, every label in 399
a second clock -0.3 periods off, window 0.5 s (50 slots), 399 windows | the plan as written: the first label in 0, every label in 0 | by stamps with the edge of a continuous window: the first label in 399, every label in 399 | today: the first label in 399, every label in 399
a second clock +0.3 periods off, window 0.5 s (50 slots), 399 windows | the plan as written: the first label in 399, every label in 399 | by stamps with the edge of a continuous window: the first label in 399, every label in 399 | today: the first label in 399, every label in 399
a second clock +0.44 periods off, window 0.5 s (50 slots), 399 windows | the plan as written: the first label in 399, every label in 399 | by stamps with the edge of a continuous window: the first label in 290, every label in 213 | today: the first label in 399, every label in 399
a second clock +0.46 periods off, window 0.5 s (50 slots), 399 windows | the plan as written: the first label in 0, every label in 0 | by stamps with the edge of a continuous window: the first label in 270, every label in 182 | today: the first label in 399, every label in 399
a clock at 100.02 Hz, window 0.5 s (51 slots), 399 windows | the plan as written: the first label in 181, every label in 5 | by stamps with the edge of a continuous window: the first label in 392, every label in 3 | today: the first label in 399, every label in 399
the stamps of X with 3 labels missing in every 500, window 0.5 s (50 slots), 360 windows | the plan as written: the first label in 178, every label in 98 | by stamps with the edge of a continuous window: the first label in 360, every label in 360 | today: the first label in 360, every label in 360
the stamps of X, window 0.01 s (1 slots), 19999 windows | the plan as written: the first label in 9923, every label in 4944 | by stamps with the edge of a continuous window: the first label in 19999, every label in 19999 | today: the first label in 19999, every label in 19999
the clock of X with a jitter of its own, window 0.01 s (1 slots), 19998 windows | the plan as written: the first label in 9841, every label in 4849 | by stamps with the edge of a continuous window: the first label in 19998, every label in 19998 | today: the first label in 19998, every label in 19998
a second clock -0.5 periods off, window 0.01 s (1 slots), 19998 windows | the plan as written: the first label in 0, every label in 0 | by stamps with the edge of a continuous window: the first label in 19870, every label in 19742 | today: the first label in 19998, every label in 19998
a second clock -0.3 periods off, window 0.01 s (1 slots), 19998 windows | the plan as written: the first label in 0, every label in 0 | by stamps with the edge of a continuous window: the first label in 19998, every label in 19998 | today: the first label in 19998, every label in 19998
a second clock +0.3 periods off, window 0.01 s (1 slots), 19998 windows | the plan as written: the first label in 19998, every label in 19998 | by stamps with the edge of a continuous window: the first label in 19998, every label in 19998 | today: the first label in 19998, every label in 19998
a second clock +0.44 periods off, window 0.01 s (1 slots), 19998 windows | the plan as written: the first label in 19998, every label in 19998 | by stamps with the edge of a continuous window: the first label in 9696, every label in 9696 | today: the first label in 19998, every label in 19998
a second clock +0.46 periods off, window 0.01 s (1 slots), 19998 windows | the plan as written: the first label in 0, every label in 0 | by stamps with the edge of a continuous window: the first label in 13630, every label in 9302 | today: the first label in 19998, every label in 19998
a clock at 100.02 Hz, window 0.01 s (1 slots), 19993 windows | the plan as written: the first label in 9030, every label in 8803 | by stamps with the edge of a continuous window: the first label in 19570, every label in 19455 | today: the first label in 19993, every label in 19993
the stamps of X with 3 labels missing in every 500, window 0.01 s (1 slots), 19882 windows | the plan as written: the first label in 9867, every label in 4924 | by stamps with the edge of a continuous window: the first label in 19882, every label in 19882 | today: the first label in 19882, every label in 19882
a clock at 30 Hz, window 0.5 s (15 slots), 399 windows | the plan as written: the first label in 0, every label in 0 | by stamps with the edge of a continuous window: the first label in 399, every label in 399 | today: the first label in 399, every label in 399
a clock at 40 Hz, window 0.0625 s (3 slots), 3199 windows | the plan as written: the first label in 1599, every label in 1599 | by stamps with the edge of a continuous window: the first label in 3199, every label in 1600 | today: the first label in 3199, every label in 3199
Part 2 | one label every 2 s, window 0.5 s: the windows that hold each label, and the place of a label in the first window that holds it
the labels begin after X, so each lies up to one sample of X before a start | 387 windows, a label lies in 1 of them
    the plan as written: 96 windows hold a label | of 96 labels 96 are held by 1, 0 by more (up to 1) and 0 by none | a label lies +0.49 to +0.50 s from the start of the first window that holds it
    today: 97 windows hold a label | of 96 labels 96 are held by 1, 0 by more (up to 1) and 0 by none | a label lies -0.01 to -0.00 s from the start of the first window that holds it
    today with a slot no longer than the window: 97 windows hold a label | of 96 labels 96 are held by 1, 0 by more (up to 1) and 0 by none | a label lies -0.01 to -0.00 s from the start of the first window that holds it
    by stamps with the edge of a continuous window: 97 windows hold a label | of 96 labels 96 are held by 1, 0 by more (up to 1) and 0 by none | a label lies -0.01 to -0.00 s from the start of the first window that holds it
the labels begin before X and lie 0.15 s after a start | 392 windows, a label lies in 1 of them
    the plan as written: 98 windows hold a label | of 97 labels 97 are held by 1, 0 by more (up to 1) and 0 by none | a label lies +0.15 to +0.16 s from the start of the first window that holds it
    today: 98 windows hold a label | of 97 labels 97 are held by 1, 0 by more (up to 1) and 0 by none | a label lies +0.15 to +0.16 s from the start of the first window that holds it
    today with a slot no longer than the window: 98 windows hold a label | of 97 labels 97 are held by 1, 0 by more (up to 1) and 0 by none | a label lies +0.15 to +0.16 s from the start of the first window that holds it
    by stamps with the edge of a continuous window: 98 windows hold a label | of 97 labels 97 are held by 1, 0 by more (up to 1) and 0 by none | a label lies +0.15 to +0.16 s from the start of the first window that holds it
the labels begin before X and lie 0.40 s after a start | 392 windows, a label lies in 1 of them
    the plan as written: 98 windows hold a label | of 97 labels 97 are held by 1, 0 by more (up to 1) and 0 by none | a label lies +0.40 to +0.41 s from the start of the first window that holds it
    today: 98 windows hold a label | of 97 labels 97 are held by 1, 0 by more (up to 1) and 0 by none | a label lies -0.10 to -0.09 s from the start of the first window that holds it
    today with a slot no longer than the window: 98 windows hold a label | of 97 labels 97 are held by 1, 0 by more (up to 1) and 0 by none | a label lies -0.10 to -0.09 s from the start of the first window that holds it
    by stamps with the edge of a continuous window: 98 windows hold a label | of 97 labels 97 are held by 1, 0 by more (up to 1) and 0 by none | a label lies -0.10 to -0.09 s from the start of the first window that holds it
the labels lie 0.15 s after a start, and the windows start every 0.1 s | 1957 windows, a label lies in 5 of them
    the plan as written: 487 windows hold a label | of 97 labels 97 are held by 5, 0 by more (up to 5) and 0 by none | a label lies +0.45 to +0.45 s from the start of the first window that holds it
    today: 490 windows hold a label | of 97 labels 97 are held by 5, 0 by more (up to 5) and 0 by none | a label lies +0.15 to +0.15 s from the start of the first window that holds it
    today with a slot no longer than the window: 490 windows hold a label | of 97 labels 97 are held by 5, 0 by more (up to 5) and 0 by none | a label lies +0.15 to +0.15 s from the start of the first window that holds it
    by stamps with the edge of a continuous window: 490 windows hold a label | of 97 labels 97 are held by 5, 0 by more (up to 5) and 0 by none | a label lies +0.15 to +0.15 s from the start of the first window that holds it
one label every 1 to 3 s | 383 windows, a label lies in 1 of them
    the plan as written: 97 windows hold a label | of 97 labels 97 are held by 1, 0 by more (up to 1) and 0 by none | a label lies +0.00 to +0.50 s from the start of the first window that holds it
    today: 98 windows hold a label | of 97 labels 97 are held by 1, 0 by more (up to 1) and 0 by none | a label lies -1.42 to +1.13 s from the start of the first window that holds it
    today with a slot no longer than the window: 31 windows hold a label | of 97 labels 30 are held by 1, 0 by more (up to 1) and 67 by none | a label lies -0.27 to +0.22 s from the start of the first window that holds it
    by stamps with the edge of a continuous window: 98 windows hold a label | of 97 labels 97 are held by 1, 0 by more (up to 1) and 0 by none | a label lies -0.27 to +0.22 s from the start of the first window that holds it
Part 3 | labels at random times, about one every 0.3 s: the labels of a window against the labels stamped from its start to its end
window 0.5 s, label period 0.186 s | 394 windows, 658 labels stamped inside a window
    by stamps with the edge of a continuous window: 214 windows hold exactly these labels | 127 held labels are stamped outside their window, by up to 0.10 s | 126 labels stamped inside a window are not held by it | 0 labels are held by no window and 0 by two
    today: 207 windows hold exactly these labels | 98 held labels are stamped outside their window, by up to 0.20 s | 163 labels stamped inside a window are not held by it | 93 labels are held by no window and 27 by two
window 1 s, label period 0.186 s | 197 windows, 658 labels stamped inside a window
    by stamps with the edge of a continuous window: 100 windows hold exactly these labels | 78 held labels are stamped outside their window, by up to 0.10 s | 77 labels stamped inside a window are not held by it | 0 labels are held by no window and 0 by two
    today: 87 windows hold exactly these labels | 63 held labels are stamped outside their window, by up to 0.20 s | 102 labels stamped inside a window are not held by it | 70 labels are held by no window and 30 by two
Part 4 | the held labels whose stamp lies far from the time of their slot: more than 0.8 slots before it or more than 0.7 slots after it
on a clock | the stamps of X, window 0.5 s | 0 of 19950 held labels lie far from their slot | the farthest lies 0.08 slots away
on a clock | a second clock -0.5 periods off, window 0.5 s | 0 of 19950 held labels lie far from their slot | the farthest lies 0.57 slots away
on a clock | a second clock -0.3 periods off, window 0.5 s | 0 of 19950 held labels lie far from their slot | the farthest lies 0.37 slots away
on a clock | a second clock +0.3 periods off, window 0.5 s | 0 of 19950 held labels lie far from their slot | the farthest lies 0.38 slots away
on a clock | a second clock +0.44 periods off, window 0.5 s | 0 of 19950 held labels lie far from their slot | the farthest lies 0.52 slots away
on a clock | a second clock +0.46 periods off, window 0.5 s | 0 of 19950 held labels lie far from their slot | the farthest lies 0.62 slots away
on a clock | a clock at 100.02 Hz, window 0.5 s | 0 of 20349 held labels lie far from their slot | the farthest lies 0.60 slots away
on a clock | the stamps of X with 3 labels missing in every 500, window 0.5 s | 0 of 19833 held labels lie far from their slot | the farthest lies 0.08 slots away
on a clock | a clock with a jitter of 5 % of a period, window 0.5 s | 0 of 19950 held labels lie far from their slot | the farthest lies 0.24 slots away
on a clock | the stamps of X, window 0.01 s | 0 of 19999 held labels lie far from their slot | the farthest lies 0.08 slots away
on a clock | a second clock -0.5 periods off, window 0.01 s | 0 of 19998 held labels lie far from their slot | the farthest lies 0.57 slots away
on a clock | a second clock -0.3 periods off, window 0.01 s | 0 of 19998 held labels lie far from their slot | the farthest lies 0.37 slots away
on a clock | a second clock +0.3 periods off, window 0.01 s | 0 of 19998 held labels lie far from their slot | the farthest lies 0.38 slots away
on a clock | a second clock +0.44 periods off, window 0.01 s | 0 of 19998 held labels lie far from their slot | the farthest lies 0.52 slots away
on a clock | a second clock +0.46 periods off, window 0.01 s | 0 of 19998 held labels lie far from their slot | the farthest lies 0.62 slots away
on a clock | a clock at 100.02 Hz, window 0.01 s | 0 of 19994 held labels lie far from their slot | the farthest lies 0.60 slots away
on a clock | the stamps of X with 3 labels missing in every 500, window 0.01 s | 0 of 19882 held labels lie far from their slot | the farthest lies 0.08 slots away
on a clock | a clock with a jitter of 5 % of a period, window 0.01 s | 0 of 19997 held labels lie far from their slot | the farthest lies 0.24 slots away
on a clock | a clock at 30 Hz, window 0.5 s | 0 of 5985 held labels lie far from their slot | the farthest lies 0.37 slots away
on a clock | a clock at 40 Hz, window 0.0625 s | 0 of 9597 held labels lie far from their slot | the farthest lies 0.47 slots away
on a clock | one label every 2 s, window 0.5 s | 0 of 99 held labels lie far from their slot | the farthest lies 0.01 slots away
on a clock | one label every 2 s, window 3 s | 0 of 132 held labels lie far from their slot | the farthest lies 0.50 slots away
on no clock | a clock at 10 Hz with one more label a third of a period after another, window 0.5 s | 30 of 1995 held labels lie far from their slot | the farthest lies 0.90 slots away
on no clock | one label every 0.3 s with a jitter of 20 % of a period, window 0.5 s | 19 of 782 held labels lie far from their slot | the farthest lies 1.08 slots away
on no clock | one label every 1 to 3 s, window 0.5 s | 52 of 63 held labels lie far from their slot | the farthest lies 5.36 slots away
on no clock | one label every 1 to 3 s, window 3 s | 25 of 130 held labels lie far from their slot | the farthest lies 1.23 slots away
on no clock | labels at random times, about one every 0.3 s, window 0.5 s | 42 of 646 held labels lie far from their slot | the farthest lies 1.74 slots away
on no clock | labels at random times, about one every 0.3 s, window 1 s | 91 of 673 held labels lie far from their slot | the farthest lies 2.94 slots away

Six lines of part 2 changed with F-39 (commit 75c0545): the line "today" of each of its five cases, and the line
"today with a slot no longer than the window" of its last case. On ae32624 they printed, in the order of the cases:

    today: 387 windows hold a label | of 96 labels 0 are held by 1, 96 by more (up to 4) and 0 by none | a label lies +0.49 to +0.50 s from the start of the first window that holds it
    today: 392 windows hold a label | of 97 labels 0 are held by 1, 97 by more (up to 4) and 0 by none | a label lies +0.65 to +0.66 s from the start of the first window that holds it
    today: 392 windows hold a label | of 97 labels 0 are held by 1, 97 by more (up to 4) and 0 by none | a label lies +0.40 to +0.91 s from the start of the first window that holds it
    today: 1957 windows hold a label | of 97 labels 0 are held by 5, 97 by more (up to 20) and 0 by none | a label lies +0.85 to +0.85 s from the start of the first window that holds it
    today: 369 windows hold a label | of 97 labels 0 are held by 1, 97 by more (up to 5) and 0 by none | a label lies -0.48 to +1.78 s from the start of the first window that holds it
    today with a slot no longer than the window: 92 windows hold a label | of 97 labels 91 are held by 1, 0 by more (up to 1) and 6 by none | a label lies -0.27 to +0.22 s from the start of the first window that holds it
"""
import numpy as np

from neural_mi.data.grid import _fitted_clock, nearest_samples, sample_clock, samples_in, slotted_samples, stretches

RATE = 100.0


def starts_on(x_stamps, label_stamps, window, step=None):
    """The starts of the windows as the library places them: on the clock of X, from the first sample of X at or
    after the latest start of the two signals."""
    period = sample_clock(len(x_stamps), x_stamps)[1]
    clock = _fitted_clock(x_stamps, stretches(x_stamps, period, 1.5), period)
    first = clock[np.searchsorted(x_stamps, max(x_stamps[0], label_stamps[0]), side='left')]
    return np.arange(first, min(x_stamps[-1], label_stamps[-1]) - window, window if step is None else step)


def by_stamps(stamps, starts, low, high):
    """The labels stamped from `low` after each start to `high` after it."""
    a = np.searchsorted(stamps, starts + low - 1e-9, side='left')
    b = np.searchsorted(stamps, starts + high - 1e-9, side='left')
    return [tuple(range(i, j)) for i, j in zip(a, b)]


def today(stamps, starts, window, period, slot_within_window=False):
    """The labels of each window by the reader of the library, optionally with the change of F-39."""
    window_of, _, sample = slotted_samples(stamps, starts, samples_in(window, period), period, window_size=window)
    rows = [[] for _ in starts]
    for i, k in zip(window_of, sample):
        outside = not (starts[i] - 0.55 * window - 1e-9 <= stamps[k] < starts[i] + 0.45 * window - 1e-9)
        if slot_within_window and period > window and outside:
            continue
        rows[i].append(int(k))
    return [tuple(row) for row in rows]


def twin(stamps, starts, window, period):
    """The samples of a continuous window on the same stamps, or None where that window is dropped."""
    n = samples_in(window, period)
    stretch = stretches(stamps, period, 1.5)
    head, found = nearest_samples(stamps, starts, period, stretch)
    rows = []
    for h, f in zip(head, found):
        whole = f and h + n - 1 < len(stamps) and stretch[h + n - 1] == stretch[h]
        rows.append(tuple(range(h, h + n)) if whole else None)
    return rows


def part_1():
    print("Part 1 | labels on a clock that is at least as fast as the window: the windows whose labels are the samples of a continuous window")
    rng = np.random.default_rng(5)
    n = 20000
    x = np.arange(n) / RATE + rng.normal(0, 0.0002, n)
    missing = np.delete(np.arange(n), np.concatenate([np.arange(k, k + 3) for k in range(500, n, 500)]))
    kinds = [("the stamps of X", x.copy()), ("the clock of X with a jitter of its own", np.arange(n) / RATE + rng.normal(0, 0.0002, n))]
    kinds += [(f"a second clock {d:+g} periods off", (np.arange(n) + d) / RATE + rng.normal(0, 0.0002, n)) for d in (-0.5, -0.3, 0.3, 0.44, 0.46)]
    kinds += [("a clock at 100.02 Hz", np.arange(n) / 100.02 + rng.normal(0, 0.0002, n)), ("the stamps of X with 3 labels missing in every 500", x[missing])]
    cases = [(name, stamps, window) for window in (0.5, 0.01) for name, stamps in kinds]
    cases += [("a clock at 30 Hz", np.arange(6000) / 30.0 + rng.normal(0, 0.0006, 6000), 0.5),
              ("a clock at 40 Hz", np.arange(8000) / 40.0 + rng.normal(0, 0.0005, 8000), 0.0625)]
    for name, stamps, window in cases:
        starts = starts_on(x, stamps, window)
        period = sample_clock(len(stamps), stamps)[1]
        edge = 0.55 * min(period, window)
        samples = twin(stamps, starts, window, period)
        whole = [i for i in range(len(starts)) if samples[i] is not None]
        line = f"{name}, window {window:g} s ({samples_in(window, period)} slots), {len(whole)} windows"
        for label, rows in (("the plan as written", by_stamps(stamps, starts, 0.0, window)),
                            ("by stamps with the edge of a continuous window", by_stamps(stamps, starts, -edge, window - edge)),
                            ("today", today(stamps, starts, window, period))):
            first = sum(bool(rows[i]) and rows[i][0] == samples[i][0] for i in whole)
            line += f" | {label}: the first label in {first}, every label in {sum(rows[i] == samples[i] for i in whole)}"
        print(line)


def part_2():
    print("Part 2 | one label every 2 s, window 0.5 s: the windows that hold each label, and the place of a label in the first window that holds it")
    rng = np.random.default_rng(5)
    x = 1.0 + np.arange(20000) / RATE + rng.normal(0, 0.0002, 20000)
    on_a_clock = lambda first, n: first + np.arange(n) * 2.0 + rng.normal(0, 0.002, n)
    cases = [("the labels begin after X, so each lies up to one sample of X before a start", on_a_clock(3.004, 98), 0.5),
             ("the labels begin before X and lie 0.15 s after a start", on_a_clock(-0.85, 100), 0.5),
             ("the labels begin before X and lie 0.40 s after a start", on_a_clock(-0.60, 100), 0.5),
             ("the labels lie 0.15 s after a start, and the windows start every 0.1 s", on_a_clock(-0.85, 100), 0.1),
             ("one label every 1 to 3 s", 0.2 + np.cumsum(rng.uniform(1.0, 3.0, 99)), 0.5)]
    window = 0.5
    for name, stamps, step in cases:
        starts = starts_on(x, stamps, window, step)
        period = sample_clock(len(stamps), stamps)[1]
        share = max(1, round(window / step))
        print(f"{name} | {len(starts)} windows, a label lies in {share} of them")
        readings = (("the plan as written", by_stamps(stamps, starts, 0.0, window)), ("today", today(stamps, starts, window, period)),
                    ("today with a slot no longer than the window", today(stamps, starts, window, period, True)),
                    ("by stamps with the edge of a continuous window", by_stamps(stamps, starts, -0.55 * window, 0.45 * window)))
        for label, rows in readings:
            count, first = np.zeros(len(stamps), dtype=int), {}
            for i, row in enumerate(rows):
                for k in row:
                    count[k] += 1
                    first.setdefault(k, i)
            inner = np.array([k for k in range(len(stamps)) if starts[0] + window <= stamps[k] < starts[-1] - window])
            place = np.array([stamps[k] - starts[first[k]] for k in inner if k in first])
            print(f"    {label}: {sum(bool(row) for row in rows)} windows hold a label | of {len(inner)} labels {int((count[inner] == share).sum())} are held by "
                  f"{share}, {int((count[inner] > share).sum())} by more (up to {int(count[inner].max())}) and {int((count[inner] == 0).sum())} by none | "
                  f"a label lies {place.min():+.2f} to {place.max():+.2f} s from the start of the first window that holds it")


def part_3():
    print("Part 3 | labels at random times, about one every 0.3 s: the labels of a window against the labels stamped from its start to its end")
    rng = np.random.default_rng(5)
    x = np.arange(20000) / RATE + rng.normal(0, 0.0002, 20000)
    events = np.sort(np.random.default_rng(11).uniform(1.0, 199.0, 660))
    for window in (0.5, 1.0):
        starts = starts_on(x, events, window)
        period = sample_clock(len(events), events)[1]
        edge = 0.55 * min(period, window)
        written = by_stamps(events, starts, 0.0, window)
        print(f"window {window:g} s, label period {period:.3f} s | {len(starts)} windows, {sum(len(row) for row in written)} labels stamped inside a window")
        for label, rows in (("by stamps with the edge of a continuous window", by_stamps(events, starts, -edge, window - edge)),
                            ("today", today(events, starts, window, period))):
            count = np.zeros(len(events), dtype=int)
            for row in rows:
                for k in row:
                    count[k] += 1
            outside = [max(s - events[k], events[k] - (s + window)) for row, s in zip(rows, starts) for k in row if not (s <= events[k] < s + window)]
            inner = (events >= starts[0]) & (events < starts[-1])
            print(f"    {label}: {sum(a == b for a, b in zip(rows, written))} windows hold exactly these labels | {len(outside)} held labels are stamped "
                  f"outside their window, by up to {max(outside):.2f} s | {sum(len(set(b) - set(a)) for a, b in zip(rows, written))} labels stamped inside a "
                  f"window are not held by it | {int((count[inner] == 0).sum())} labels are held by no window and {int((count[inner] > 1).sum())} by two")


def part_4():
    print("Part 4 | the held labels whose stamp lies far from the time of their slot: more than 0.8 slots before it or more than 0.7 slots after it")
    rng = np.random.default_rng(5)
    n = 20000
    x = np.arange(n) / RATE + rng.normal(0, 0.0002, n)
    missing = np.delete(np.arange(n), np.concatenate([np.arange(k, k + 3) for k in range(500, n, 500)]))
    draw = np.random.default_rng(9)
    on_a_clock = [("the stamps of X", x.copy())]
    on_a_clock += [(f"a second clock {d:+g} periods off", (np.arange(n) + d) / RATE + rng.normal(0, 0.0002, n)) for d in (-0.5, -0.3, 0.3, 0.44, 0.46)]
    on_a_clock += [("a clock at 100.02 Hz", np.arange(n) / 100.02 + rng.normal(0, 0.0002, n)), ("the stamps of X with 3 labels missing in every 500", x[missing]),
                   ("a clock with a jitter of 5 % of a period", np.arange(n) / RATE + rng.normal(0, 0.0005, n))]
    cases = [("on a clock", name, stamps, window) for window in (0.5, 0.01) for name, stamps in on_a_clock]
    slow = np.arange(100) * 2.0 + 0.15 + draw.normal(0, 0.002, 100)
    cases += [("on a clock", "a clock at 30 Hz", np.arange(6000) / 30.0 + rng.normal(0, 0.0006, 6000), 0.5),
              ("on a clock", "a clock at 40 Hz", np.arange(8000) / 40.0 + rng.normal(0, 0.0005, 8000), 0.0625),
              ("on a clock", "one label every 2 s", slow, 0.5), ("on a clock", "one label every 2 s", slow, 3.0)]
    trials = np.cumsum(draw.uniform(1.0, 3.0, 100))
    events = np.sort(draw.uniform(0, 200.0, 666))
    cases += [("on no clock", "a clock at 10 Hz with one more label a third of a period after another", np.sort(np.concatenate([np.arange(2000) / 10.0, [50.033]])), 0.5),
              ("on no clock", "one label every 0.3 s with a jitter of 20 % of a period", np.sort(np.arange(0.05, 200.0, 0.3) + draw.normal(0, 0.06, 667)), 0.5),
              ("on no clock", "one label every 1 to 3 s", trials, 0.5), ("on no clock", "one label every 1 to 3 s", trials, 3.0),
              ("on no clock", "labels at random times, about one every 0.3 s", events, 0.5),
              ("on no clock", "labels at random times, about one every 0.3 s", events, 1.0)]
    for kind, name, stamps, window in cases:
        starts = starts_on(x, stamps, window)
        period = sample_clock(len(stamps), stamps)[1]
        slot_length = min(period, window)
        clock = _fitted_clock(stamps, stretches(stamps, period, 1.5), period)
        window_of, slot, sample = slotted_samples(stamps, starts, samples_in(window, period), period, window_size=window)
        # The change of F-39: a slot is no longer than the window. The reach is judged on the clock of the stretch.
        since = clock[sample] - starts[window_of]
        keep = np.ones(len(sample), dtype=bool) if period <= window else (since >= -0.55 * window - 1e-9) & (since < 0.45 * window - 1e-9)
        away = (stamps[sample[keep]] - (starts[window_of[keep]] + slot[keep] * period)) / slot_length
        far = int(((away < -0.8) | (away > 0.7)).sum())
        print(f"{kind} | {name}, window {window:g} s | {far} of {int(keep.sum())} held labels lie far from their slot | the farthest lies {np.abs(away).max():.2f} slots away")


if __name__ == '__main__':
    part_1()
    part_2()
    part_3()
    part_4()
