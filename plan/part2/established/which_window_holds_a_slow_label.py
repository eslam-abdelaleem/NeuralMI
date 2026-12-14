"""Which window should hold a label that is slower than the window: the window whose start is nearest to the
label, or the window that the label falls in?

The audit wrote this script on 11 Dec 2026 for step F-39 of `6_audit_fixes.md`. Both readings give each label one
window. "nearest start" is the reading of a continuous window, where a window starts with the sample nearest to
its start (item 3 of "The rule in detail" of `README.md`). "as written" is item 11 of that list, where a window is
built from the labels that fall inside it. The two readings choose another window for a label that lies in the
last 45 % of a window or just before a start.

X has 100 samples in a second. One label of two classes comes every 2 s. The window is 0.5 s. A label has one
of three meanings. In the first, X answers each label for 0.3 s. In the second, the label starts a state of X that
holds until the next label. In the third, X has a state that changes about every 6 s. The label is that state at
the time of the stamp. A row that holds the right label carries 1 bit. The script builds the rows of each
reading by hand and gives them to `nmi.mi` as rows, so it measures the readings and no reader of the library. The
windows start on the first sample of X. X starts 0.005 s after a label, 0.15 s before a window in which the label
lies 0.15 s after the start, or so that the label lies 0.40 s after a start.

Run it with `python plan/part2/established/which_window_holds_a_slow_label.py 2>/dev/null`. It takes about five
minutes. The lines below are its output of 11 Dec 2026 on commit ae32624.

a label 0.005 s before a start, X answers each label for 0.3 s | nearest start: 1.00 bits on 1500 rows, with the label -0.01 to +0.00 s from the start of its window | as written: 0.00 bits on 1499 rows, with the label +0.00 to +0.50 s from the start of its window
a label 0.005 s before a start, the label starts a state of X | nearest start: 1.00 bits on 1500 rows, with the label -0.01 to +0.00 s from the start of its window | as written: 0.00 bits on 1499 rows, with the label +0.00 to +0.50 s from the start of its window
a label 0.005 s before a start, the label is a sample of a state of X | nearest start: 0.90 bits on 1500 rows, with the label -0.01 to +0.00 s from the start of its window | as written: 0.87 bits on 1499 rows, with the label +0.00 to +0.50 s from the start of its window
a label 0.15 s after a start, X answers each label for 0.3 s | nearest start: 0.99 bits on 1499 rows, with the label +0.14 to +0.16 s from the start of its window | as written: 0.99 bits on 1499 rows, with the label +0.14 to +0.16 s from the start of its window
a label 0.15 s after a start, the label starts a state of X | nearest start: 0.99 bits on 1499 rows, with the label +0.14 to +0.16 s from the start of its window | as written: 0.99 bits on 1499 rows, with the label +0.14 to +0.16 s from the start of its window
a label 0.15 s after a start, the label is a sample of a state of X | nearest start: 0.99 bits on 1499 rows, with the label +0.14 to +0.16 s from the start of its window | as written: 0.99 bits on 1499 rows, with the label +0.14 to +0.16 s from the start of its window
a label 0.40 s after a start, X answers each label for 0.3 s | nearest start: 0.97 bits on 1500 rows, with the label -0.11 to -0.09 s from the start of its window | as written: 0.80 bits on 1499 rows, with the label +0.39 to +0.41 s from the start of its window
a label 0.40 s after a start, the label starts a state of X | nearest start: 1.00 bits on 1500 rows, with the label -0.11 to -0.09 s from the start of its window | as written: 0.78 bits on 1499 rows, with the label +0.39 to +0.41 s from the start of its window
a label 0.40 s after a start, the label is a sample of a state of X | nearest start: 0.79 bits on 1500 rows, with the label -0.11 to -0.09 s from the start of its window | as written: 0.97 bits on 1499 rows, with the label +0.39 to +0.41 s from the start of its window
"""
import warnings

import numpy as np

import neural_mi as nmi

RATE, WINDOW, EVERY = 100.0, 0.5, 2.0


def recording(meaning, x_starts, rng):
    """X and one label every 2 s, for one meaning of a label."""
    n_labels = 1500
    n = int(n_labels * EVERY * RATE)
    clean = x_starts + np.arange(n) / RATE
    t = clean + rng.normal(0, 0.0002, n)
    stamps = np.arange(n_labels) * EVERY + 0.05 + rng.normal(0, 0.002, n_labels)
    labels = rng.integers(0, 2, n_labels)
    x = rng.normal(size=n)
    if meaning == 'X answers each label for 0.3 s':
        for s, label in zip(stamps, labels):
            a, b = np.searchsorted(clean, [s, s + 0.3])
            x[a:b] += 0.5 * (2 * label - 1)
    elif meaning == 'the label starts a state of X':
        at = np.clip(np.searchsorted(stamps, clean, side='right') - 1, 0, n_labels - 1)
        x += 0.5 * (2 * labels[at] - 1)
    else:                                                    # a state that changes at its own times, about every 6 s
        changes = np.cumsum(rng.exponential(6.0, int(n / RATE / 6.0 * 3)))
        state = np.searchsorted(changes, clean) % 2
        labels = state[np.clip(np.searchsorted(clean, stamps), 0, n - 1)]
        x += 0.5 * (2 * state - 1)
    return x, t, labels, stamps


def main():
    training = nmi.Training(max_epochs=40, patience=10, use_random_window_offset=False)
    for place, x_starts in (("0.005 s before a start", 0.055), ("0.15 s after a start", 0.4), ("0.40 s after a start", 0.15)):
        for meaning in ('X answers each label for 0.3 s', 'the label starts a state of X', 'the label is a sample of a state of X'):
            x, t, labels, stamps = recording(meaning, x_starts, np.random.default_rng(4))
            signal = nmi.Continuous(x[:, None], timestamps=t)
            said = []
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                rows = nmi.data.create_dataset(signal, nmi.Continuous(x[:, None], timestamps=t), window_size=WINDOW)
                starts, data = np.asarray(rows.window_times), np.asarray(rows.stream('x').data)
                for reading in ('nearest start', 'as written'):
                    if reading == 'nearest start':
                        window = np.argmin(np.abs(starts[None, :] - stamps[:, None]), axis=1)
                        keep = np.abs(starts[window] - stamps) <= 0.55 * WINDOW
                    else:
                        window = np.searchsorted(starts, stamps, side='right') - 1
                        keep = (window >= 0) & (stamps < starts[np.clip(window, 0, len(starts) - 1)] + WINDOW)
                    since = stamps[keep] - starts[window[keep]]
                    own = nmi.mi(data[window[keep]], np.eye(2, dtype=np.float32)[labels[keep]], training=training, seed=0,
                                 show_progress=False, verbose=False)
                    said.append(f"{reading}: {own.estimate:.2f} bits on {int(keep.sum())} rows, with the label {since.min():+.2f} to {since.max():+.2f} s "
                                f"from the start of its window")
            print(f"a label {place}, {meaning} | " + " | ".join(said), flush=True)


if __name__ == '__main__':
    main()
