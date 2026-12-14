"""Two labels in one slot: what a row of `encoding_method='full_trajectory'` keeps when labels at random times are
read at their time stamps.

The audit wrote this script on 12 Dec 2026 for step F-40 of `6_audit_fixes.md`. Under `'full_trajectory'` a window
has one slot for each label period. A label goes into the slot that its stamp falls in. With labels at irregular
times two labels can fall into one slot. The owner asked on 12 Dec 2026 which ways the library has to
treat such a slot. This script measures them. It builds every row by hand from the time stamps, so it runs no
reader of the library.

The ways are these. "the later label stays" is what the library did before the batch `bugs` (commit `da39d55`).
"the earlier label stays" keeps the other one. "the slot marks each class" puts a 1 for each class that falls into
the slot. "the slot counts the labels of each class" puts the number of the labels of each class, as a bin of a
spike signal holds the number of its spikes. "a window with such a slot is dropped" keeps the other windows only.

Part 1 counts. X has 100 samples in a second. 666 labels lie at random times, about one every 0.3 s. The window
is 0.5 s. The windows start on the sample of X at or after the first label and follow each other. A window
without a label is left out, as `min_coverage_fraction` leaves it out.

Part 2 estimates. 6666 events of two classes lie at random times. X answers each event for 0.15 s, up or down by
the class of the event. The script gives the windows of X and the rows of each way to `nmi.mi`. No exact value
is known here. A higher estimate means that the rows of a way keep more of what the events say about X. The
encodings `'probability'` and `'majority_vote'` leave out no label and are in the list for comparison.

Part 3 is the check of the way that the owner chose on 13 Dec 2026, the count in each slot. It builds the rows of
the library with `nmi.Categorical(reading_method='timestamps', encoding_method='full_trajectory')`, the setting of
F-40, and compares each row with the row that the script builds by hand. The labels of part 1 have three classes
here, so that two labels of one class can fall into one slot. A version of the library without the setting prints
one line that says so. The audit added this part on 13 Dec 2026. It ran the comparison on the reader of commit
`da39d55`, where the later label of a slot stays. There 323 of 323 rows equal the rows built by hand with the later
label, and 200 of 323 equal the rows with a count. 59 rows built by hand have a slot with two labels of one class,
and the largest entry of a row is 3.

Run it with `python plan/part2/established/two_labels_in_one_slot.py 2>/dev/null`. It takes about ten minutes.
A number after the name of the file runs that part alone. The lines below are its output of 12 Dec 2026 on commit
ae32624. The line of part 3 is of 13 Dec 2026.

Part 1 | 666 labels at random times, window 0.5 s, 3 slots of 0.197 s | 323 windows hold 664 labels
two labels fall into one slot in 123 of 323 windows
the later label stays, or the earlier one | 158 of 664 labels are left out | every window is kept
the slot marks each class, or counts the labels of each class | no label is left out | 290 labels share their slot | every window is kept
a window with such a slot is dropped | 123 of 323 windows go, with 369 of 664 labels
Part 2 | 6666 events of 2 classes at random times, window 0.5 s, 3 slots of 0.193 s | 3224 windows with an event | two events fall into one slot in 1207 windows | where one label stays, 1640 of 6666 labels are left out
'full_trajectory', the later label stays | 1.09 and 1.25 bits with two seeds, on 3224 rows
'full_trajectory', the earlier label stays | 1.35 and 1.31 bits with two seeds, on 3224 rows
'full_trajectory', the slot marks each class | 1.54 and 1.50 bits with two seeds, on 3224 rows
'full_trajectory', the slot counts the labels of each class | 1.82 and 1.79 bits with two seeds, on 3224 rows
'full_trajectory', a window with such a slot is dropped | 1.45 bits on the 2017 other rows
'probability' | 0.58 bits on 3224 rows
'majority_vote' | 0.43 bits on 3224 rows
Part 3 | this version of the library has no setting `reading_method`

After F-40 part 3 prints the line below.

Part 3 | the rows of the call with reading_method='timestamps' and encoding_method='full_trajectory' against the rows with a count in each slot, built by hand | 323 of 323 rows are equal | 59 rows built by hand have a slot with two labels of one class | the largest entry of a row built by hand is 3
"""
import sys
import warnings

import numpy as np

import neural_mi as nmi

RATE, WINDOW = 100.0, 0.5


def label_period(stamps):
    """The period that the library measures for these stamps: the mean of the intervals near the median one."""
    intervals = np.diff(stamps)
    median = np.median(intervals)
    return float(intervals[(intervals > 0.5 * median) & (intervals <= 1.5 * median)].mean())


def slots_of(stamps, starts, period, n_slots):
    """For each window with a label: the numbers of the labels stamped inside it, and the slot of each."""
    first = np.searchsorted(stamps, starts, side='left')
    last = np.searchsorted(stamps, starts + WINDOW, side='left')
    out = []
    for w in np.flatnonzero(last > first):
        inside = np.arange(first[w], last[w])
        slot = np.floor((stamps[inside] - starts[w]) / period + 1e-6).astype(int).clip(0, n_slots - 1)
        out.append((w, inside, slot))
    return out


def random_times(n):
    """The time stamps of X and of the labels at random times of part 4 of labels_slower_than_the_window.py."""
    t = np.arange(n) / RATE + np.random.default_rng(3).normal(0, 0.0002, n)
    draw = np.random.default_rng(9)
    draw.normal(0, 0.002, 100), draw.uniform(1.0, 3.0, 100)       # the draws before these labels in that part
    return t, np.sort(draw.uniform(0, n / RATE, int(n / RATE / 0.3)))


def part_1():
    n = 20000
    t, stamps = random_times(n)
    period = label_period(stamps)
    n_slots = int(np.ceil(WINDOW / period))
    starts = np.arange(t[np.searchsorted(t, stamps[0], side='left')], min(t[-1], stamps[-1]) - WINDOW, WINDOW)
    windows = slots_of(stamps, starts, period, n_slots)
    total = sum(len(inside) for _, inside, _ in windows)
    shared = [np.array([np.sum(slot == j) > 1 for j in slot]) for _, _, slot in windows]
    with_two = sum(bool(s.any()) for s in shared)
    left_out = sum(len(slot) - len(np.unique(slot)) for _, _, slot in windows)
    print(f"Part 1 | {len(stamps)} labels at random times, window {WINDOW} s, {n_slots} slots of {period:.3f} s | {len(windows)} windows hold {total} labels")
    print(f"two labels fall into one slot in {with_two} of {len(windows)} windows")
    print(f"the later label stays, or the earlier one | {left_out} of {total} labels are left out | every window is kept")
    print(f"the slot marks each class, or counts the labels of each class | no label is left out | {sum(int(s.sum()) for s in shared)} labels share their slot | every window is kept")
    print(f"a window with such a slot is dropped | {with_two} of {len(windows)} windows go, with {sum(len(inside) for (_, inside, _), s in zip(windows, shared) if s.any())} of {total} labels")


def part_2():
    n, n_classes = 200000, 2
    rng = np.random.default_rng(21)
    clean = np.arange(n) / RATE
    t = clean + rng.normal(0, 0.0002, n)
    events = np.sort(rng.uniform(0.0, n / RATE - 1.0, int(n / RATE / 0.3)))
    classes = rng.integers(0, n_classes, len(events))
    x = rng.normal(size=n)
    for event, label in zip(events, classes):
        a, b = np.searchsorted(clean, [event, event + 0.15])
        x[a:b] += 0.6 * (2 * label - 1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rows = nmi.data.create_dataset(nmi.Continuous(x[:, None], timestamps=t), nmi.Continuous(x[:, None], timestamps=t), window_size=WINDOW)
    starts, data = np.asarray(rows.window_times), np.asarray(rows.stream('x').data)
    period = label_period(events)
    n_slots = int(np.ceil(WINDOW / period))
    windows = slots_of(events, starts, period, n_slots)
    keep = np.array([w for w, _, _ in windows])
    names = ('the later label stays', 'the earlier label stays', 'the slot marks each class', 'the slot counts the labels of each class')
    ways = {name: np.zeros((len(keep), n_slots, n_classes), dtype=np.float32) for name in names}
    shares = np.zeros((len(keep), n_classes), dtype=np.float32)
    clear = np.zeros(len(keep), dtype=bool)
    for r, (_, inside, slot) in enumerate(windows):
        for i, j in zip(inside, slot):
            ways['the later label stays'][r, j] = np.eye(n_classes)[classes[i]]
            ways['the slot marks each class'][r, j, classes[i]] = 1.0
            ways['the slot counts the labels of each class'][r, j, classes[i]] += 1.0
        for i, j in zip(inside[::-1], slot[::-1]):
            ways['the earlier label stays'][r, j] = np.eye(n_classes)[classes[i]]
        shares[r] = np.bincount(classes[inside], minlength=n_classes) / len(inside)
        clear[r] = len(np.unique(slot)) == len(slot)
    left_out = sum(len(slot) - len(np.unique(slot)) for _, _, slot in windows)
    print(f"Part 2 | {len(events)} events of {n_classes} classes at random times, window {WINDOW} s, {n_slots} slots of {period:.3f} s | {len(keep)} windows with an event | "
          f"two events fall into one slot in {int((~clear).sum())} windows | where one label stays, {left_out} of {sum(len(i) for _, i, _ in windows)} labels are left out", flush=True)
    training = nmi.Training(max_epochs=40, patience=10, use_random_window_offset=False)

    def estimate(windows_of_x, labels, seed):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return nmi.mi(windows_of_x, labels, training=training, seed=seed, show_progress=False, verbose=False).estimate

    for name in names:
        y = ways[name].reshape(len(keep), -1)
        print(f"'full_trajectory', {name} | {estimate(data[keep], y, 0):.2f} and {estimate(data[keep], y, 1):.2f} bits with two seeds, on {len(keep)} rows", flush=True)
    y = ways['the later label stays'][clear].reshape(int(clear.sum()), -1)
    print(f"'full_trajectory', a window with such a slot is dropped | {estimate(data[keep][clear], y, 0):.2f} bits on the {int(clear.sum())} other rows", flush=True)
    print(f"'probability' | {estimate(data[keep], shares, 0):.2f} bits on {len(keep)} rows", flush=True)
    print(f"'majority_vote' | {estimate(data[keep], np.eye(n_classes, dtype=np.float32)[shares.argmax(1)], 0):.2f} bits on {len(keep)} rows", flush=True)


def part_3():
    try:
        nmi.Categorical(np.zeros(3, dtype=int), timestamps=np.arange(3.0), reading_method='timestamps')
    except TypeError:
        print("Part 3 | this version of the library has no setting `reading_method`")
        return
    n, n_classes = 20000, 3
    t, stamps = random_times(n)
    classes = np.random.default_rng(5).integers(0, n_classes, len(stamps))
    labels = nmi.Categorical(classes, timestamps=stamps, reading_method='timestamps', encoding_method='full_trajectory')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rows = nmi.data.create_dataset(nmi.Continuous(np.arange(n, dtype=float)[:, None], timestamps=t), labels, window_size=WINDOW)
    starts, data = np.asarray(rows.window_times), np.asarray(rows.stream('y').data)[:, 0, :]
    period = label_period(stamps)
    n_slots = int(np.ceil(WINDOW / period))
    by_hand = np.zeros((len(starts), n_slots, n_classes), dtype=np.float32)
    for w, inside, slot in slots_of(stamps, starts, period, n_slots):
        np.add.at(by_hand[w], (slot, classes[inside]), 1.0)
    by_hand = by_hand.reshape(len(starts), -1)
    same = int((by_hand == data).all(axis=1).sum()) if by_hand.shape == data.shape else 0
    print(f"Part 3 | the rows of the call with reading_method='timestamps' and encoding_method='full_trajectory' against the rows with a count in each slot, "
          f"built by hand | {same} of {len(starts)} rows are equal | {int((by_hand.max(1) > 1).sum())} rows built by hand have a slot with two labels of one class | "
          f"the largest entry of a row built by hand is {by_hand.max():.0f}")


if __name__ == '__main__':
    parts = {'1': part_1, '2': part_2, '3': part_3}
    for number in (sys.argv[1:] or sorted(parts)):
        parts[number]()
