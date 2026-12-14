"""Three places where the two readers of labels leave their rule (steps F-52 and F-53 of plan/part2/6_audit_fixes.md).

Since F-39 a window that is shorter than one period of its labels holds a label only when the label lies at most 0.55
windows before its start or less than 0.45 windows after it. Since F-40 reading_method='timestamps' gives a window the
labels that are stamped inside it, and a slot counts its labels. The review of the third round of the batch `bugs`
tested both readers on about 9000 configurations and found the three places of this script.

Part 1 is the route by sample number. A row plan cuts streams on a regular clock that start within half a period of
the slowest stream and step together by sample number, without the function that holds the rule of F-39. A stream lies
on a regular clock when it has exact time stamps, a sample_rate or no time stamps. X is a continuous signal at 100 Hz
from 0 s. The labels come every 2 s. The window is 0.5 s and the step is 2 s, one window for each label. Each line
gives the place of the first label, the route, the kept windows and where the held labels are stamped. The second
line of each pair gives every time stamp a jitter of 0.01 ms, so the call takes the grid in time. One line gives the
labels a sample_rate and no time stamps, beside an X that is stamped from 0.9 s. The last two lines give nmi.mi for
labels of two classes. X answers each label for 0.3 s, so a row that holds the right label carries 1 bit.

Part 2 is a label exactly 0.45 windows after a start. With a step as long as the window that label lies 0.55 windows
before the next start. Each line counts the labels that two windows hold. The first three lines move the labels by a
billionth of a second around that place. The fourth line has time stamps in whole milliseconds.

Part 3 gives two labels one time stamp under reading_method='timestamps'. It runs the call, then the reader of F-40
alone, then spike times with one time stamp in the same call. Its last line gives every time stamp two labels and
prints the period that grid.sample_clock measures.

Part 4 moves the rows of part 1 by the offset of the windows, with the first label 0.1 s after the first sample of X.
It prints in how many rows X moves at each offset and whether the labels of the rows stay.

Run it with

    python plan/part2/established/label_readers_after_the_third_round.py

It takes about 7 seconds.

Step F-35 changed part 4 on 14 Dec 2026. No time inside one step of 2 s but 0 is a whole number of the periods of
both signals, so the plan does not move these rows since that step. The script gives the plan a shifter to read
the moved rows, and each line of part 4 says whether the plan moves its rows.

Output after step F-53 (14 Dec 2026):

Part 1 | X at 100 Hz from 0 s, one label every 2 s, window_size=0.5, step_size=2
the first label +0 s from the first sample of X, exact time stamps | route grid | 98 of 99 windows kept | a held label is stamped +0.00 to +0.00 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0 s from the first sample of X, a jitter of 0.01 ms | route grid | 98 of 99 windows kept | a held label is stamped -0.02 to -0.02 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.1 s from the first sample of X, exact time stamps | route grid | 98 of 99 windows kept | a held label is stamped +0.00 to +0.00 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.1 s from the first sample of X, a jitter of 0.01 ms | route grid | 98 of 99 windows kept | a held label is stamped -0.02 to -0.02 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.2 s from the first sample of X, exact time stamps | route grid | 98 of 99 windows kept | a held label is stamped +0.00 to +0.00 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.2 s from the first sample of X, a jitter of 0.01 ms | route grid | 98 of 99 windows kept | a held label is stamped -0.02 to -0.02 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.3 s from the first sample of X, exact time stamps | route grid | 98 of 99 windows kept | a held label is stamped +0.00 to +0.00 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.3 s from the first sample of X, a jitter of 0.01 ms | route grid | 98 of 99 windows kept | a held label is stamped -0.00 to +0.00 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.6 s from the first sample of X, exact time stamps | route grid | 98 of 99 windows kept | a held label is stamped +0.00 to +0.00 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.6 s from the first sample of X, a jitter of 0.01 ms | route grid | 98 of 99 windows kept | a held label is stamped -0.00 to +0.00 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.9 s from the first sample of X, exact time stamps | route grid | 98 of 99 windows kept | a held label is stamped +0.00 to +0.00 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.9 s from the first sample of X, a jitter of 0.01 ms | route grid | 98 of 99 windows kept | a held label is stamped -0.02 to -0.02 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label -0.3 s from the first sample of X, exact time stamps | the call stops: No window is left. 99 of 99 windows were dropped (100%). The signal `y` has no label in 99 of t
the first label -0.3 s from the first sample of X, a jitter of 0.01 ms | the call stops: No window is left. 99 of 99 windows were dropped (100%). The signal `y` has no label in 99 of t
the first label -0.9 s from the first sample of X, exact time stamps | the call stops: No window is left. 98 of 98 windows were dropped (100%). The signal `y` has no label in 98 of t
the first label -0.9 s from the first sample of X, a jitter of 0.01 ms | the call stops: No window is left. 98 of 98 windows were dropped (100%). The signal `y` has no label in 98 of t
labels with sample_rate=0.5 and no time stamps, X stamped from 0.9 s | the call stops: No window is left. 50 of 50 windows were dropped (100%). The signal `y` has no label in 50 of t
nmi.mi, the first label +0.1 s from the first sample of X | exact time stamps: 1.00 bits on 1500 of 1500 windows, 0 warnings about the labels or the windows | a jitter of 0.01 ms: 1.00 bits on 1500 of 1500 windows, 0 warnings about the labels or the windows
nmi.mi, the first label +0.9 s from the first sample of X | exact time stamps: 1.00 bits on 1500 of 1500 windows, 0 warnings about the labels or the windows | a jitter of 0.01 ms: 1.00 bits on 1500 of 1500 windows, 0 warnings about the labels or the windows
Part 2 | a label 0.45 windows after a start, with a step as long as the window
one label every 0.075 s, window_size=0.05, every third label 0.45 windows after a start | route grid | 533 of 799 windows kept | a held label is stamped -0.55 to -0.05 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
one label every 0.075 s, window_size=0.05, every third label a billionth of a second later | route grid | 533 of 799 windows kept | a held label is stamped -0.55 to -0.05 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
one label every 0.075 s, window_size=0.05, every third label a billionth of a second earlier | route grid | 533 of 799 windows kept | a held label is stamped -0.55 to -0.05 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
time stamps in whole milliseconds: one label every 0.3 s from -0.21 s, window_size=0.2 | route grid | 133 of 200 windows kept | a held label is stamped -0.55 to -0.05 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
Part 3 | two labels with one time stamp under reading_method='timestamps'
the call | runs and keeps 87 windows
grid.stamped_samples on the same time stamps | the two labels go into window [27, 27] and slot [1, 1] | every label inside a window is held once: yes
two spikes with one time stamp, nmi.Spikes([times]) | runs and keeps 119 windows
two labels on every time stamp | the call stops: The period of the labels of nmi.Categorical() of 'y' is 0, because half or more of the intervals between their time stamps are 0. The period of a signal is the median interval of its time stamps. A window has one slot for each period, so the labels need a period above 0. | grid.sample_clock gives a period of 0 s, where the time stamps without their copies give 0.226 s
Part 4 | the moved rows: X at 100 Hz from 0 s, one label every 2 s from 0.1 s, window_size=0.5, step_size=2
exact time stamps | route grid | 98 rows | offset 0.05 s: X moves in 98 rows, the labels stay in every row | offset 0.2 s: X moves in 98 rows, the labels stay in every row | offset 0.5 s: X moves in 0 rows, the labels stay in every row | offset 1.5 s: X moves in 0 rows, the labels stay in every row | offset 1.99 s: X moves in 97 rows, the labels stay in a part of the rows
a jitter of 0.01 ms | route grid | 98 rows | offset 0.05 s: X moves in 98 rows, the labels stay in every row | offset 0.2 s: X moves in 98 rows, the labels stay in every row | offset 0.5 s: X moves in 0 rows, the labels stay in every row | offset 1.5 s: X moves in 0 rows, the labels stay in every row | offset 1.99 s: X moves in 97 rows, the labels stay in a part of the rows

14 lines changed with F-52. The script now catches the refusal of the call with labels that have a
sample_rate, as it does for the other calls of part 1. On b542968 the changed lines printed:

the first label +0 s from the first sample of X, exact time stamps | route unfold | 98 of 98 windows kept | a held label is stamped +0.00 to +0.00 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.1 s from the first sample of X, exact time stamps | route unfold | 98 of 98 windows kept | a held label is stamped +0.20 to +0.20 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.2 s from the first sample of X, exact time stamps | route unfold | 98 of 98 windows kept | a held label is stamped +0.40 to +0.40 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.3 s from the first sample of X, exact time stamps | route unfold | 98 of 98 windows kept | a held label is stamped +0.60 to +0.60 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.6 s from the first sample of X, exact time stamps | route unfold | 98 of 98 windows kept | a held label is stamped +1.20 to +1.20 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label +0.9 s from the first sample of X, exact time stamps | route unfold | 98 of 98 windows kept | a held label is stamped +1.80 to +1.80 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label -0.3 s from the first sample of X, exact time stamps | route unfold | 98 of 98 windows kept | a held label is stamped -0.60 to -0.60 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
the first label -0.9 s from the first sample of X, exact time stamps | route unfold | 98 of 98 windows kept | a held label is stamped -1.80 to -1.80 windows after the start of its window | 0 labels are held by two windows | warning about dropped windows: no
labels with sample_rate=0.5 and no time stamps, X stamped from 0.9 s | route unfold | 50 of 50 windows kept | a held label is stamped -1.80 to -1.80 windows after the start of its window
nmi.mi, the first label +0.9 s from the first sample of X | exact time stamps: 0.01 bits on 1500 of 1500 windows, 0 warnings about the labels or the windows | a jitter of 0.01 ms: 1.00 bits on 1500 of 1500 windows, 0 warnings about the labels or the windows
one label every 0.075 s, window_size=0.05, every third label 0.45 windows after a start | route grid | 728 of 799 windows kept | a held label is stamped -0.55 to +0.45 windows after the start of its window | 195 labels are held by two windows | warning about dropped windows: no
one label every 0.075 s, window_size=0.05, every third label a billionth of a second earlier | route grid | 799 of 799 windows kept | a held label is stamped -0.55 to +0.45 windows after the start of its window | 266 labels are held by two windows | warning about dropped windows: no
time stamps in whole milliseconds: one label every 0.3 s from -0.21 s, window_size=0.2 | route grid | 163 of 200 windows kept | a held label is stamped -0.55 to +0.45 windows after the start of its window | 30 labels are held by two windows | warning about dropped windows: no
exact time stamps | route unfold | 97 rows | offset 0.05 s: X moves in 97 rows, the labels stay in every row | offset 0.2 s: X moves in 97 rows, the labels stay in every row | offset 0.5 s: X moves in 97 rows, the labels stay in every row | offset 1.5 s: X moves in 97 rows, the labels stay in every row | offset 1.99 s: X moves in 97 rows, the labels stay in every row

2 lines of part 3 changed with F-53. After F-52 they printed:

the call | stops: The timestamps of nmi.Categorical() of 'y' must increase from each sample to the next.
two labels on every time stamp | the call stops: The timestamps of nmi.Categorical() of 'y' must increase from each sample to the next. | grid.sample_clock gives a period of 0 s, where the time stamps without their copies give 0.226 s
"""
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi.data.grid import sample_clock, samples_in, stamped_samples
from neural_mi.data.plan import RowPlan, check_clocks, resolve_streams, signal_entry


def held_labels(x_stamps, label_stamps, window, step=None):
    """The rows of X beside labels that each hold their own number, or the message of the refusal."""
    x = nmi.Continuous(np.arange(len(x_stamps), dtype=float)[:, None], timestamps=x_stamps)
    y = nmi.Categorical(np.arange(len(label_stamps)), timestamps=label_stamps, encoding_method='full_trajectory',
                        warn_encoding_width_above=10 ** 9)
    settings = {} if step is None else {'step_size': step}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            rows = nmi.data.create_dataset(x, y, window_size=window, **settings)
        except ValueError as error:
            return None, str(error)
    return rows, [str(w.message) for w in caught]


def line(name, x_stamps, label_stamps, window, step=None):
    rows, said = held_labels(x_stamps, label_stamps, window, step)
    if rows is None:
        print(f"{name} | the call stops: {said[:95]}")
        return
    data = np.asarray(rows.stream('y').data)[:, 0, :]
    held = data.argmax(1)
    away = (label_stamps[held] - np.asarray(rows.window_times)) / window
    twice = int((np.bincount(held) > 1).sum())
    dropped = [m for m in said if 'dropped' in m]
    print(f"{name} | route {rows.plan.route} | {rows.n_windows_retained} of {rows.n_windows_built} windows kept | a held label is stamped "
          f"{away.min():+.2f} to {away.max():+.2f} windows after the start of its window | {twice} labels are held by two windows | "
          f"warning about dropped windows: {'yes' if dropped else 'no'}")


def part_1():
    print("Part 1 | X at 100 Hz from 0 s, one label every 2 s, window_size=0.5, step_size=2")
    rng = np.random.default_rng(0)
    tx = np.arange(20000) / 100.0
    for first in (0.0, 0.1, 0.2, 0.3, 0.6, 0.9, -0.3, -0.9):
        stamps = first + np.arange(98) * 2.0
        line(f"the first label {first:+g} s from the first sample of X, exact time stamps", tx, stamps, 0.5, 2.0)
        line(f"the first label {first:+g} s from the first sample of X, a jitter of 0.01 ms", tx + rng.normal(0, 1e-5, len(tx)),
             stamps + rng.normal(0, 1e-5, len(stamps)), 0.5, 2.0)
    # Labels with a sample rate and no time stamps are stamped 0 s, 2 s and so on.
    try:
        rows = nmi.data.create_dataset(nmi.Continuous(np.arange(10000, dtype=float)[:, None], timestamps=0.9 + np.arange(10000) / 100.0),
                                       nmi.Categorical(np.arange(50), sample_rate=0.5, encoding_method='full_trajectory'), window_size=0.5,
                                       step_size=2.0)
    except ValueError as error:
        print(f"labels with sample_rate=0.5 and no time stamps, X stamped from 0.9 s | the call stops: {str(error)[:95]}")
    else:
        away = (np.asarray(rows.stream('y').data)[:, 0, :].argmax(1) * 2.0 - np.asarray(rows.window_times)) / 0.5
        print(f"labels with sample_rate=0.5 and no time stamps, X stamped from 0.9 s | route {rows.plan.route} | {rows.n_windows_retained} of "
              f"{rows.n_windows_built} windows kept | a held label is stamped {away.min():+.2f} to {away.max():+.2f} windows after the start of its window")
    training = nmi.Training(max_epochs=40, patience=10, use_random_window_offset=False)
    n_labels = 1500
    n = n_labels * 200
    for first in (0.1, 0.9):
        text = f"nmi.mi, the first label {first:+g} s from the first sample of X"
        for name, jitter in (("exact time stamps", 0.0), ("a jitter of 0.01 ms", 1e-5)):
            rng = np.random.default_rng(4)
            clean = np.arange(n) / 100.0
            stamps = first + np.arange(n_labels) * 2.0
            labels = rng.integers(0, 2, n_labels)
            x = rng.normal(size=n)
            for stamp, label in zip(stamps, labels):
                a, b = np.searchsorted(clean, [stamp, stamp + 0.3])
                x[a:b] += 0.5 * (2 * label - 1)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    result = nmi.mi(nmi.Continuous(x[:, None], timestamps=clean + rng.normal(0, jitter, n)),
                                    nmi.Categorical(labels, timestamps=stamps + rng.normal(0, jitter, n_labels)), window_size=0.5,
                                    step_size=2.0, training=training, seed=0, show_progress=False, verbose=False)
                except ValueError as error:
                    text += f" | {name}: the call stops: {str(error)[:95]}"
                    continue
            row = result.repeats.iloc[0]
            about = [w for w in caught if 'label' in str(w.message) or 'dropped' in str(w.message)]
            text += (f" | {name}: {result.estimate:.2f} bits on {int(row['n_windows_retained'])} of {int(row['n_windows_built'])} windows, "
                     f"{len(about)} warnings about the labels or the windows")
        print(text, flush=True)


def part_2():
    print("Part 2 | a label 0.45 windows after a start, with a step as long as the window")
    tx = np.arange(0, 40.0, 0.01)
    for first, words in ((0.0075, "0.45 windows after a start"), (0.0075 + 1e-9, "a billionth of a second later"),
                         (0.0075 - 1e-9, "a billionth of a second earlier")):
        stamps = first + np.arange(533) * 0.075
        line(f"one label every 0.075 s, window_size=0.05, every third label {words}", tx, stamps, 0.05)
    stamps = np.round(-0.21 + np.arange(134) * 0.3, 3)
    line("time stamps in whole milliseconds: one label every 0.3 s from -0.21 s, window_size=0.2", tx, stamps, 0.2)


def part_3():
    print("Part 3 | two labels with one time stamp under reading_method='timestamps'")
    rng = np.random.default_rng(1)
    tx = np.arange(0, 60, 0.01)
    x = nmi.Continuous(rng.normal(size=(len(tx), 1)), timestamps=tx)
    stamps = np.sort(rng.uniform(0.1, 55, 200))
    stamps[50] = stamps[49]
    labels = rng.integers(0, 3, 200)
    try:
        rows = nmi.data.create_dataset(x, nmi.Categorical(labels, timestamps=stamps, reading_method='timestamps'), window_size=0.5)
        print(f"the call | runs and keeps {rows.n_windows_retained} windows")
    except ValueError as error:
        print(f"the call | stops: {error}")
    period, window = sample_clock(len(stamps), stamps)[1], 0.5
    starts = np.arange(0.0, 54.0, window)
    window_of, slot, sample = stamped_samples(stamps, starts, samples_in(window, period), period, window_size=window)
    both = np.isin(sample, [49, 50])
    inside = np.arange(len(stamps))[(stamps >= starts[0]) & (stamps < starts[-1] + window)]
    print(f"grid.stamped_samples on the same time stamps | the two labels go into window {window_of[both].tolist()} and slot {slot[both].tolist()} | "
          f"every label inside a window is held once: {'yes' if np.array_equal(np.sort(sample), inside) else 'no'}")
    spikes = np.sort(rng.uniform(0, 60, 500))
    spikes[50] = spikes[49]
    rows = nmi.data.create_dataset(x, nmi.Spikes([spikes]), window_size=0.5)
    print(f"two spikes with one time stamp, nmi.Spikes([times]) | runs and keeps {rows.n_windows_retained} windows")
    # Two labels on every time stamp: half of the intervals are 0.
    distinct = np.sort(rng.uniform(0.1, 55, 150))
    twice = np.repeat(distinct, 2)
    try:
        rows = nmi.data.create_dataset(x, nmi.Categorical(rng.integers(0, 3, 300), timestamps=twice, reading_method='timestamps'), window_size=0.5)
        said = f"the call runs and keeps {rows.n_windows_retained} windows"
    except ValueError as error:
        said = f"the call stops: {error}"
    print(f"two labels on every time stamp | {said} | grid.sample_clock gives a period of {sample_clock(len(twice), twice)[1]:.3g} s, where the "
          f"time stamps without their copies give {sample_clock(len(distinct), distinct)[1]:.3g} s")


def part_4():
    print("Part 4 | the moved rows: X at 100 Hz from 0 s, one label every 2 s from 0.1 s, window_size=0.5, step_size=2")
    rng = np.random.default_rng(0)
    tx = np.arange(20000) / 100.0
    stamps = 0.1 + np.arange(98) * 2.0
    for name, jitter in (("exact time stamps", 0.0), ("a jitter of 0.01 ms", 1e-5)):
        signals = {'x': nmi.Continuous(np.arange(len(tx), dtype=float)[:, None], timestamps=tx + rng.normal(0, jitter, len(tx))),
                   'y': nmi.Categorical(np.arange(98), timestamps=stamps + rng.normal(0, jitter, 98), encoding_method='full_trajectory',
                                        warn_encoding_width_above=10 ** 9)}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            entries = {key: signal_entry(signal, {'window_size': 0.5, 'step_size': 2.0}, where=key) for key, signal in signals.items()}
            check_clocks(entries, repr)
            plan = RowPlan(resolve_streams(entries, where=lambda key: key), shift=True)
            # Since F-35 no time inside one step of 2 s but 0 is a whole number of the periods of both signals, so
            # the plan does not move its rows. The script reads the reader at other offsets all the same.
            moves = plan.shift
            plan.shift = True
            shifter = plan.rows()['shifter']
        by_samples = plan.route == 'unfold'                      # this route counts an offset in samples of X
        base = shifter.windows_at(0 if by_samples else 0.0)
        first = np.rint(np.asarray(base['x'])[:, 0, 0]).astype(int)
        text = f"{name} | route {plan.route} | {len(first)} rows | the plan moves its rows: {'yes' if moves else 'no'}"
        for seconds in (0.05, 0.2, 0.5, 1.5, 1.99):
            moved = shifter.windows_at(int(round(seconds * 100)) if by_samples else seconds)
            moved_first = np.rint(np.asarray(moved['x'])[:, 0, 0]).astype(int)
            stay = bool((np.asarray(moved['y']) == np.asarray(base['y'])).all())
            text += f" | offset {seconds:g} s: X moves in {int((moved_first != first).sum())} rows, the labels stay in {'every row' if stay else 'a part of the rows'}"
        print(text)


if __name__ == '__main__':
    part_1()
    part_2()
    part_3()
    part_4()
