"""A categorical signal whose labels do not fill the slots of a window: fewer than one label for each window, and
labels at irregular times.

The audit wrote this script on 11 Dec 2026, when it reviewed the second round of the batch `bugs` of
`6_audit_fixes.md`. Since F-32 a label goes to a window by the start that is nearest to it. Since F-37 a
categorical window is read as a continuous window is read (ruling G-31). A window whose start lies up to about
half a label period from a label then holds that label. When the labels are slower than the windows, several
windows hold one label, and no window is dropped. Before the batch a window held the labels that are stamped
inside it (item 11 of "The rule in detail" of the plan). A window without a label was dropped, and the call
warned. F-39 has the question.

Part 1 puts a second signal with one sample every 2 s beside X at 100 Hz, with a window of 0.5 s. The second
signal is a categorical or a continuous one. Its samples lie on a clock or come every 1 to 3 s. Each sample holds
its own number, so a row shows which sample it holds.

Part 2 estimates `nmi.mi(X, labels, window_size=0.5)` with one label of two classes every 2 s, for three meanings
of a label. In the first, X answers each label for 0.3 s. In the second, the label starts a state of X that
holds until the next label. In the third, X has a state that changes about every 6 s, and the label is the state
at the time of the stamp. A row that holds the right label carries 1 bit. The labels lie on the starts of the
windows, or 0.15 s after them. The second number of a line gives one window to each label, the window whose
start is nearest to the label. The script builds these rows by hand and gives them to `nmi.mi` as rows.

Part 3 gives the labels random times, one about every 0.3 s, so that a window holds more than one label. It
compares the labels that a window holds with the labels that are stamped inside the window. It uses the
encoding `'full_trajectory'`.

Part 4 runs each of the three encodings on three kinds of labels: one label every 2 s on a clock, one label every
1 to 3 s, and labels at random times. It compares the labels of each row with the labels that are stamped inside
the window of the row. A row of `'majority_vote'` shows one label, so its line counts the rows whose label is
stamped inside the window. The audit added this part on 11 Dec 2026, for the steps F-39 and F-40.

Part 5 runs part 4 again with `nmi.Categorical(reading_method='timestamps')`, the setting of F-40. A version of
the library without the setting prints one line that says so. The last piece of each line of part 4 and of
part 5 says whether a warning or a line of the log of the call names `reading_method`. The audit added part 5
and this piece on 12 Dec 2026. The versions before F-40 print one line for part 5.

Run it with `python plan/part2/established/labels_slower_than_the_window.py 2>/dev/null`. It takes about three
minutes. A number after the name of the file runs that part alone. The lines below are its output of 13 Dec
2026 after F-40.

Part 1 | a second signal with one sample every 2 s, beside X at 100 Hz, window_size=0.5
labels, one sample every 2 s on a clock | kept 100 of 399 windows | 0 of the kept windows have a sample stamped inside them | one sample is held by up to 1 windows | a window starts up to 0.02 s from the stamp of the sample that it holds | warning about dropped windows: yes | the call says how far a window starts from its sample: no
a continuous signal, one sample every 2 s on a clock | kept 398 of 398 windows | 99 of the kept windows have a sample stamped inside them | one sample is held by up to 4 windows | a window starts up to 1.02 s from the stamp of the sample that it holds | warning about dropped windows: no | the call says how far a window starts from its sample: yes
labels, one sample every 1 to 3 s | kept 93 of 397 windows | 26 of the kept windows have a sample stamped inside them | one sample is held by up to 1 windows | a window starts up to 2.03 s from the stamp of the sample that it holds | warning about dropped windows: yes | the call says how far a window starts from its sample: no
a continuous signal, one sample every 1 to 3 s | kept 397 of 397 windows | 94 of the kept windows have a sample stamped inside them | one sample is held by up to 6 windows | a window starts up to 2.69 s from the stamp of the sample that it holds | warning about dropped windows: no | the call says how far a window starts from its sample: yes
Part 2 | nmi.mi(X, labels, window_size=0.5) with one label every 2 s. A row with the right label carries 1 bit
a label on the start of a window, an event with a response of 0.3 s | the call: 1.00 bits on 1500 of 5999 windows | one window for each label, built by hand: 1.00 bits on 1500 rows
a label on the start of a window, a state that starts at its label | the call: 1.00 bits on 1500 of 5999 windows | one window for each label, built by hand: 1.00 bits on 1500 rows
a label on the start of a window, a state that is sampled at the stamp | the call: 0.88 bits on 1500 of 5999 windows | one window for each label, built by hand: 0.96 bits on 1500 rows
a label 0.15 s after the start of a window, an event with a response of 0.3 s | the call: 0.99 bits on 1499 of 6000 windows | one window for each label, built by hand: 0.99 bits on 1499 rows
a label 0.15 s after the start of a window, a state that starts at its label | the call: 0.99 bits on 1499 of 6000 windows | one window for each label, built by hand: 0.99 bits on 1499 rows
a label 0.15 s after the start of a window, a state that is sampled at the stamp | the call: 0.98 bits on 1499 of 6000 windows | one window for each label, built by hand: 0.99 bits on 1499 rows
Part 3 | labels at random times, one about every 0.3 s, beside X at 100 Hz: the labels of a window against the labels stamped inside it
window_size=0.5, 3 slots of 0.193 s | kept 346 of 399 windows | 157 windows hold exactly the labels stamped inside them | of 643 held labels, 118 are stamped outside their window, by up to 0.18 s | 137 labels are stamped inside a kept window and not held
window_size=1, 6 slots of 0.193 s | kept 175 of 199 windows | 74 windows hold exactly the labels stamped inside them | of 638 held labels, 73 are stamped outside their window, by up to 0.15 s | 79 labels are stamped inside a kept window and not held
Part 4 | the three encodings, window_size=0.5: the labels of a row against the labels stamped inside its window
one label every 2 s on a clock, majority_vote | kept 100 of 399 windows | the label of a row is stamped inside its window in 48 rows and outside it in 52 | the call names `reading_method`: no
one label every 2 s on a clock, probability | kept 100 of 399 windows | 48 rows hold exactly the labels stamped inside their window | of 100 held labels, 52 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 2 s on a clock, full_trajectory | kept 100 of 399 windows | 48 rows hold exactly the labels stamped inside their window | of 100 held labels, 52 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 1 to 3 s, majority_vote | kept 63 of 394 windows | the label of a row is stamped inside its window in 5 rows and outside it in 58 | the call names `reading_method`: yes
one label every 1 to 3 s, probability | kept 63 of 394 windows | 5 rows hold exactly the labels stamped inside their window | of 63 held labels, 58 are stamped outside their window | 8 labels are stamped inside a kept window and not held | the call names `reading_method`: yes
one label every 1 to 3 s, full_trajectory | kept 63 of 394 windows | 5 rows hold exactly the labels stamped inside their window | of 63 held labels, 58 are stamped outside their window | 8 labels are stamped inside a kept window and not held | the call names `reading_method`: yes
labels at random times, about one every 0.3 s, majority_vote | kept 348 of 399 windows | the label of a row is stamped inside its window in 240 rows and outside it in 108 | the call names `reading_method`: yes
labels at random times, about one every 0.3 s, probability | kept 348 of 399 windows | 158 rows hold exactly the labels stamped inside their window | of 647 held labels, 112 are stamped outside their window | 128 labels are stamped inside a kept window and not held | the call names `reading_method`: yes
labels at random times, about one every 0.3 s, full_trajectory | kept 348 of 399 windows | 158 rows hold exactly the labels stamped inside their window | of 647 held labels, 112 are stamped outside their window | 128 labels are stamped inside a kept window and not held | the call names `reading_method`: yes
Part 5 | the three encodings with nmi.Categorical(reading_method='timestamps'), window_size=0.5
one label every 2 s on a clock, majority_vote | kept 99 of 399 windows | the label of a row is stamped inside its window in 99 rows and outside it in 0 | the call names `reading_method`: no
one label every 2 s on a clock, probability | kept 99 of 399 windows | 99 rows hold exactly the labels stamped inside their window | of 99 held labels, 0 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 2 s on a clock, full_trajectory | kept 99 of 399 windows | 99 rows hold exactly the labels stamped inside their window | of 99 held labels, 0 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 1 to 3 s, majority_vote | kept 97 of 394 windows | the label of a row is stamped inside its window in 97 rows and outside it in 0 | the call names `reading_method`: no
one label every 1 to 3 s, probability | kept 97 of 394 windows | 97 rows hold exactly the labels stamped inside their window | of 97 held labels, 0 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 1 to 3 s, full_trajectory | kept 97 of 394 windows | 97 rows hold exactly the labels stamped inside their window | of 97 held labels, 0 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
labels at random times, about one every 0.3 s, majority_vote | kept 323 of 399 windows | the label of a row is stamped inside its window in 323 rows and outside it in 0 | the call names `reading_method`: no
labels at random times, about one every 0.3 s, probability | kept 323 of 399 windows | 323 rows hold exactly the labels stamped inside their window | of 664 held labels, 0 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
labels at random times, about one every 0.3 s, full_trajectory | kept 323 of 399 windows | 323 rows hold exactly the labels stamped inside their window | of 664 held labels, 0 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no

On commit ae32624, before F-39 and F-40, the lines below differed.

Part 1 | a second signal with one sample every 2 s, beside X at 100 Hz, window_size=0.5
labels, one sample every 2 s on a clock | kept 399 of 399 windows | 99 of the kept windows have a sample stamped inside them | one sample is held by up to 4 windows | a window starts up to 1.02 s from the stamp of the sample that it holds | warning about dropped windows: no | the call says how far a window starts from its sample: no
labels, one sample every 1 to 3 s | kept 397 of 397 windows | 94 of the kept windows have a sample stamped inside them | one sample is held by up to 6 windows | a window starts up to 2.69 s from the stamp of the sample that it holds | warning about dropped windows: no | the call says how far a window starts from its sample: no
Part 2 | nmi.mi(X, labels, window_size=0.5) with one label every 2 s. A row with the right label carries 1 bit
a label on the start of a window, an event with a response of 0.3 s | the call: 0.14 bits on 5999 of 5999 windows | one window for each label, built by hand: 1.00 bits on 1500 rows
a label on the start of a window, a state that starts at its label | the call: 0.45 bits on 5999 of 5999 windows | one window for each label, built by hand: 1.00 bits on 1500 rows
a label on the start of a window, a state that is sampled at the stamp | the call: 0.60 bits on 5999 of 5999 windows | one window for each label, built by hand: 0.96 bits on 1500 rows
a label 0.15 s after the start of a window, an event with a response of 0.3 s | the call: 0.14 bits on 5998 of 6000 windows | one window for each label, built by hand: 0.99 bits on 1499 rows
a label 0.15 s after the start of a window, a state that starts at its label | the call: 0.45 bits on 5998 of 6000 windows | one window for each label, built by hand: 0.99 bits on 1499 rows
a label 0.15 s after the start of a window, a state that is sampled at the stamp | the call: 0.62 bits on 5998 of 6000 windows | one window for each label, built by hand: 0.99 bits on 1499 rows
Part 4 | the three encodings, window_size=0.5: the labels of a row against the labels stamped inside its window
one label every 2 s on a clock, majority_vote | kept 399 of 399 windows | the label of a row is stamped inside its window in 99 rows and outside it in 300 | the call names `reading_method`: no
one label every 2 s on a clock, probability | kept 399 of 399 windows | 99 rows hold exactly the labels stamped inside their window | of 399 held labels, 300 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 2 s on a clock, full_trajectory | kept 399 of 399 windows | 99 rows hold exactly the labels stamped inside their window | of 399 held labels, 300 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 1 to 3 s, majority_vote | kept 394 of 394 windows | the label of a row is stamped inside its window in 50 rows and outside it in 344 | the call names `reading_method`: no
one label every 1 to 3 s, probability | kept 394 of 394 windows | 50 rows hold exactly the labels stamped inside their window | of 394 held labels, 344 are stamped outside their window | 47 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 1 to 3 s, full_trajectory | kept 394 of 394 windows | 50 rows hold exactly the labels stamped inside their window | of 394 held labels, 344 are stamped outside their window | 47 labels are stamped inside a kept window and not held | the call names `reading_method`: no
labels at random times, about one every 0.3 s, majority_vote | kept 348 of 399 windows | the label of a row is stamped inside its window in 240 rows and outside it in 108 | the call names `reading_method`: no
labels at random times, about one every 0.3 s, probability | kept 348 of 399 windows | 158 rows hold exactly the labels stamped inside their window | of 647 held labels, 112 are stamped outside their window | 128 labels are stamped inside a kept window and not held | the call names `reading_method`: no
labels at random times, about one every 0.3 s, full_trajectory | kept 348 of 399 windows | 158 rows hold exactly the labels stamped inside their window | of 647 held labels, 112 are stamped outside their window | 128 labels are stamped inside a kept window and not held | the call names `reading_method`: no
Part 5 | the three encodings with nmi.Categorical(reading_method='timestamps'), window_size=0.5
this version of the library has no setting `reading_method`

On commit 2034380, after F-32 and before F-37, the lines below differed from the output of commit ae32624.

Part 1 | a second signal with one sample every 2 s, beside X at 100 Hz, window_size=0.5
labels, one sample every 2 s on a clock | kept 398 of 399 windows | 99 of the kept windows have a sample stamped inside them | one sample is held by up to 4 windows | a window starts up to 0.99 s from the stamp of the sample that it holds | warning about dropped windows: no | the call says how far a window starts from its sample: no
labels, one sample every 1 to 3 s | kept 385 of 397 windows | 89 of the kept windows have a sample stamped inside them | one sample is held by up to 5 windows | a window starts up to 2.11 s from the stamp of the sample that it holds | warning about dropped windows: no | the call says how far a window starts from its sample: no
Part 2 | nmi.mi(X, labels, window_size=0.5) with one label every 2 s. A row with the right label carries 1 bit
a label on the start of a window, an event with a response of 0.3 s | the call: 0.14 bits on 5998 of 5999 windows | one window for each label, built by hand: 1.00 bits on 1500 rows
a label on the start of a window, a state that starts at its label | the call: 0.18 bits on 5998 of 5999 windows | one window for each label, built by hand: 1.00 bits on 1500 rows
a label on the start of a window, a state that is sampled at the stamp | the call: 0.66 bits on 5998 of 5999 windows | one window for each label, built by hand: 0.96 bits on 1500 rows
Part 3 | labels at random times, one about every 0.3 s, beside X at 100 Hz: the labels of a window against the labels stamped inside it
window_size=0.5, 3 slots of 0.193 s | kept 345 of 399 windows | 163 windows hold exactly the labels stamped inside them | of 598 held labels, 93 are stamped outside their window, by up to 0.17 s | 157 labels are stamped inside a kept window and not held
window_size=1, 6 slots of 0.193 s | kept 171 of 199 windows | 49 windows hold exactly the labels stamped inside them | of 566 held labels, 80 are stamped outside their window, by up to 0.15 s | 152 labels are stamped inside a kept window and not held
Part 4 | the three encodings, window_size=0.5: the labels of a row against the labels stamped inside its window
one label every 1 to 3 s, majority_vote | kept 261 of 394 windows | the label of a row is stamped inside its window in 25 rows and outside it in 236 | the call names `reading_method`: no
one label every 1 to 3 s, probability | kept 261 of 394 windows | 25 rows hold exactly the labels stamped inside their window | of 261 held labels, 236 are stamped outside their window | 39 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 1 to 3 s, full_trajectory | kept 261 of 394 windows | 25 rows hold exactly the labels stamped inside their window | of 261 held labels, 236 are stamped outside their window | 39 labels are stamped inside a kept window and not held | the call names `reading_method`: no
labels at random times, about one every 0.3 s, majority_vote | kept 347 of 399 windows | the label of a row is stamped inside its window in 264 rows and outside it in 83 | the call names `reading_method`: no
labels at random times, about one every 0.3 s, probability | kept 347 of 399 windows | 160 rows hold exactly the labels stamped inside their window | of 601 held labels, 96 are stamped outside their window | 158 labels are stamped inside a kept window and not held | the call names `reading_method`: no
labels at random times, about one every 0.3 s, full_trajectory | kept 347 of 399 windows | 160 rows hold exactly the labels stamped inside their window | of 601 held labels, 96 are stamped outside their window | 158 labels are stamped inside a kept window and not held | the call names `reading_method`: no

On commit da39d55, before the batch `bugs`, the lines below differed from the output of commit ae32624.

Part 1 | a second signal with one sample every 2 s, beside X at 100 Hz, window_size=0.5
labels, one sample every 2 s on a clock | kept 99 of 399 windows | 99 of the kept windows have a sample stamped inside them | one sample is held by up to 1 windows | a window starts up to 0.49 s from the stamp of the sample that it holds | warning about dropped windows: yes | the call says how far a window starts from its sample: no
labels, one sample every 1 to 3 s | kept 94 of 397 windows | 94 of the kept windows have a sample stamped inside them | one sample is held by up to 1 windows | a window starts up to 0.50 s from the stamp of the sample that it holds | warning about dropped windows: yes | the call says how far a window starts from its sample: no
Part 2 | nmi.mi(X, labels, window_size=0.5) with one label every 2 s. A row with the right label carries 1 bit
a label on the start of a window, an event with a response of 0.3 s | the call: 0.00 bits on 1499 of 5999 windows | one window for each label, built by hand: 1.00 bits on 1500 rows
a label on the start of a window, a state that starts at its label | the call: 0.00 bits on 1499 of 5999 windows | one window for each label, built by hand: 1.00 bits on 1500 rows
a label on the start of a window, a state that is sampled at the stamp | the call: 0.92 bits on 1499 of 5999 windows | one window for each label, built by hand: 0.96 bits on 1500 rows
a label 0.15 s after the start of a window, an event with a response of 0.3 s | the call: 0.99 bits on 1499 of 6000 windows | one window for each label, built by hand: 0.99 bits on 1499 rows
a label 0.15 s after the start of a window, a state that starts at its label | the call: 0.99 bits on 1499 of 6000 windows | one window for each label, built by hand: 0.99 bits on 1499 rows
a label 0.15 s after the start of a window, a state that is sampled at the stamp | the call: 0.98 bits on 1499 of 6000 windows | one window for each label, built by hand: 0.99 bits on 1499 rows
Part 3 | labels at random times, one about every 0.3 s, beside X at 100 Hz: the labels of a window against the labels stamped inside it
window_size=0.5, 3 slots of 0.193 s | kept 329 of 399 windows | 208 windows hold exactly the labels stamped inside them | of 502 held labels, 0 are stamped outside their window, by up to 0.00 s | 163 labels are stamped inside a kept window and not held
window_size=1, 6 slots of 0.193 s | kept 166 of 199 windows | 62 windows hold exactly the labels stamped inside them | of 468 held labels, 0 are stamped outside their window, by up to 0.00 s | 172 labels are stamped inside a kept window and not held
Part 4 | the three encodings, window_size=0.5: the labels of a row against the labels stamped inside its window
one label every 2 s on a clock, majority_vote | kept 99 of 399 windows | the label of a row is stamped inside its window in 99 rows and outside it in 0 | the call names `reading_method`: no
one label every 2 s on a clock, probability | kept 99 of 399 windows | 99 rows hold exactly the labels stamped inside their window | of 99 held labels, 0 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 2 s on a clock, full_trajectory | kept 99 of 399 windows | 99 rows hold exactly the labels stamped inside their window | of 99 held labels, 0 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 1 to 3 s, majority_vote | kept 97 of 394 windows | the label of a row is stamped inside its window in 97 rows and outside it in 0 | the call names `reading_method`: no
one label every 1 to 3 s, probability | kept 97 of 394 windows | 97 rows hold exactly the labels stamped inside their window | of 97 held labels, 0 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
one label every 1 to 3 s, full_trajectory | kept 97 of 394 windows | 97 rows hold exactly the labels stamped inside their window | of 97 held labels, 0 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
labels at random times, about one every 0.3 s, majority_vote | kept 323 of 399 windows | the label of a row is stamped inside its window in 323 rows and outside it in 0 | the call names `reading_method`: no
labels at random times, about one every 0.3 s, probability | kept 323 of 399 windows | 323 rows hold exactly the labels stamped inside their window | of 664 held labels, 0 are stamped outside their window | 0 labels are stamped inside a kept window and not held | the call names `reading_method`: no
labels at random times, about one every 0.3 s, full_trajectory | kept 323 of 399 windows | 200 rows hold exactly the labels stamped inside their window | of 506 held labels, 0 are stamped outside their window | 158 labels are stamped inside a kept window and not held | the call names `reading_method`: no
"""
import logging
import sys
import warnings

import numpy as np

import neural_mi as nmi

RATE, WINDOW, EVERY = 100.0, 0.5, 2.0


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def built(first, second, window=WINDOW):
    """The rows of two signals, with the warnings and the lines of the log of the call."""
    handler, logger = _Lines(), logging.getLogger('neural_mi')
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rows = nmi.data.create_dataset(first, second, window_size=window)
    logger.removeHandler(handler)
    logger.setLevel(level)
    return rows, [str(w.message) for w in caught], handler.lines


def part_1():
    print("Part 1 | a second signal with one sample every 2 s, beside X at 100 Hz, window_size=0.5")
    n = 20000
    rng = np.random.default_rng(3)
    t = np.arange(n) / RATE + rng.normal(0, 0.0002, n)
    x = nmi.Continuous(np.arange(n, dtype=float)[:, None], timestamps=t)
    on_a_clock = np.arange(100) * EVERY + 0.3 + rng.normal(0, 0.002, 100)
    irregular = np.cumsum(rng.uniform(1.0, 3.0, 100))
    for name, stamps in (("every 2 s on a clock", on_a_clock), ("every 1 to 3 s", irregular)):
        for kind in ('labels', 'a continuous signal'):
            # Each sample holds its own number. The 100 samples have 100 labels, so a row shows which sample it holds.
            second = (nmi.Categorical(np.arange(100), timestamps=stamps, encoding_method='full_trajectory') if kind == 'labels'
                      else nmi.Continuous(np.arange(100, dtype=float)[:, None], timestamps=stamps))
            rows, said, lines = built(x, second)
            data = np.asarray(rows.signal('y').data)[:, 0, :]
            held = data.argmax(1) if kind == 'labels' else np.rint(data[:, 0]).astype(int)
            starts = np.asarray(rows.window_times)
            inside = int(sum(((stamps >= s) & (stamps < s + WINDOW)).any() for s in starts))
            away = np.abs(stamps[held] - starts)
            dropped = [m for m in said if 'dropped' in m]
            distance = [line for line in lines + said if 'away from the first sample' in line]
            print(f"{kind}, one sample {name} | kept {rows.n_windows_retained} of {rows.n_windows_built} windows | {inside} of the kept windows "
                  f"have a sample stamped inside them | one sample is held by up to {int(np.bincount(held).max())} windows | a window starts up to "
                  f"{away.max():.2f} s from the stamp of the sample that it holds | warning about dropped windows: {'yes' if dropped else 'no'} | "
                  f"the call says how far a window starts from its sample: {'yes' if distance else 'no'}")


def recording(meaning, x_starts, rng):
    """X and one label every 2 s, for one meaning of a label. A row that holds the right label carries 1 bit."""
    n_labels = 1500
    n = int(n_labels * EVERY * RATE)
    clean = x_starts + np.arange(n) / RATE
    t = clean + rng.normal(0, 0.0002, n)
    stamps = np.arange(n_labels) * EVERY + 0.05 + rng.normal(0, 0.002, n_labels)
    labels = rng.integers(0, 2, n_labels)
    x = rng.normal(size=n)
    if meaning == 'an event with a response of 0.3 s':
        for s, label in zip(stamps, labels):
            a, b = np.searchsorted(clean, [s, s + 0.3])
            x[a:b] += 0.5 * (2 * label - 1)
    elif meaning == 'a state that starts at its label':
        at = np.clip(np.searchsorted(stamps, clean, side='right') - 1, 0, n_labels - 1)
        x += 0.5 * (2 * labels[at] - 1)
    else:                                                    # a state that changes at its own times, about every 6 s
        changes = np.cumsum(rng.exponential(6.0, int(n / RATE / 6.0 * 3)))
        state = np.searchsorted(changes, clean) % 2
        labels = state[np.clip(np.searchsorted(clean, stamps), 0, n - 1)]
        x += 0.5 * (2 * state - 1)
    return x, t, labels, stamps


def part_2():
    print("Part 2 | nmi.mi(X, labels, window_size=0.5) with one label every 2 s. A row with the right label carries 1 bit")
    training = nmi.Training(max_epochs=40, patience=10, use_random_window_offset=False)
    for place, x_starts in (("on the start of a window", 0.0), ("0.15 s after the start of a window", 0.4)):
        for meaning in ('an event with a response of 0.3 s', 'a state that starts at its label', 'a state that is sampled at the stamp'):
            x, t, labels, stamps = recording(meaning, x_starts, np.random.default_rng(4))
            signal = nmi.Continuous(x[:, None], timestamps=t)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                result = nmi.mi(signal, nmi.Categorical(labels, timestamps=stamps), window_size=WINDOW, training=training, seed=0,
                                show_progress=False, verbose=False)
                # One window for each label: the window whose start is nearest to the label. The rows are built here
                # and given to the call as rows.
                rows = nmi.data.create_dataset(signal, nmi.Continuous(x[:, None], timestamps=t), window_size=WINDOW)
                starts = np.asarray(rows.window_times)
                nearest = np.argmin(np.abs(starts[None, :] - stamps[:, None]), axis=1)
                keep = np.abs(starts[nearest] - stamps) <= 0.55 * WINDOW
                windows = np.asarray(rows.signal('x').data)[nearest[keep]]
                one_hot = np.eye(2, dtype=np.float32)[labels[keep]]
                own = nmi.mi(windows, one_hot, training=training, seed=0, show_progress=False, verbose=False)
            row = result.repeats.iloc[0]
            print(f"a label {place}, {meaning} | the call: {result.estimate:.2f} bits on {int(row['n_windows_retained'])} of "
                  f"{int(row['n_windows_built'])} windows | one window for each label, built by hand: {own.estimate:.2f} bits on {int(keep.sum())} rows")


def part_3():
    print("Part 3 | labels at random times, one about every 0.3 s, beside X at 100 Hz: the labels of a window against the labels stamped inside it")
    n = 20000
    rng = np.random.default_rng(3)
    t = np.arange(n) / RATE + rng.normal(0, 0.0002, n)
    x = nmi.Continuous(np.arange(n, dtype=float)[:, None], timestamps=t)
    events = np.sort(np.random.default_rng(9).uniform(0, n / RATE, int(n / RATE / 0.3)))
    numbers = np.arange(len(events))
    intervals = np.diff(events)
    median = np.median(intervals)
    period = float(intervals[(intervals > 0.5 * median) & (intervals <= 1.5 * median)].mean())
    for window in (0.5, 1.0):
        # 50 labels in turn. Two events with one label lie about 15 s apart, so a label names one event near a window.
        rows, _, _ = built(x, nmi.Categorical(numbers % 50, timestamps=events, encoding_method='full_trajectory'), window)
        starts = np.asarray(rows.window_times)
        data = np.asarray(rows.signal('y').data)[:, 0, :]
        slots = data.reshape(len(data), -1, 50)
        held = np.where(slots.sum(2) > 0, slots.argmax(2), -1)
        same = outside = missing = n_held = 0
        farthest = 0.0
        for start, row in zip(starts, held):
            want = (numbers[(events >= start) & (events < start + window)] % 50).tolist()
            got = row[row >= 0].tolist()
            n_held += len(got)
            same += sorted(want) == sorted(got)
            missing += len([label for label in want if label not in got])
            for label in got:
                if label not in want:
                    candidates = events[numbers % 50 == label]
                    event = candidates[np.argmin(np.abs(candidates - (start + window / 2)))]
                    outside += 1
                    farthest = max(farthest, start - event if event < start else event - (start + window))
        print(f"window_size={window:g}, {held.shape[1]} slots of {period:.3f} s | kept {rows.n_windows_retained} of {rows.n_windows_built} windows | "
              f"{same} windows hold exactly the labels stamped inside them | of {n_held} held labels, {outside} are stamped outside their window, "
              f"by up to {farthest:.2f} s | {missing} labels are stamped inside a kept window and not held")


def encodings(settings):
    """The three encodings on three kinds of labels, with the given settings of `nmi.Categorical`."""
    n = 20000
    rng = np.random.default_rng(3)
    t = np.arange(n) / RATE + rng.normal(0, 0.0002, n)
    x = nmi.Continuous(np.arange(n, dtype=float)[:, None], timestamps=t)
    draw = np.random.default_rng(9)
    kinds = (("one label every 2 s on a clock", np.arange(100) * EVERY + 0.15 + draw.normal(0, 0.002, 100)),
             ("one label every 1 to 3 s", np.cumsum(draw.uniform(1.0, 3.0, 100))),
             ("labels at random times, about one every 0.3 s", np.sort(draw.uniform(0, n / RATE, int(n / RATE / 0.3)))))
    for name, stamps in kinds:
        numbers = np.arange(len(stamps))
        for encoding in ('majority_vote', 'probability', 'full_trajectory'):
            # 50 labels in turn, as in part 3, so a label names one sample near a window.
            rows, said, lines = built(x, nmi.Categorical(numbers % 50, timestamps=stamps, encoding_method=encoding, **settings))
            starts = np.asarray(rows.window_times)
            data = np.asarray(rows.signal('y').data)[:, 0, :]
            if encoding == 'full_trajectory':
                # every label with an entry in a slot, so a slot that holds two labels shows both
                held = [sorted(np.flatnonzero(slots.sum(0) > 0).tolist()) for slots in data.reshape(len(data), -1, 50)]
            else:
                held = [sorted(np.flatnonzero(row > 0).tolist()) for row in data]
            same = outside = missing = n_held = 0
            for start, got in zip(starts, held):
                want = sorted((numbers[(stamps >= start) & (stamps < start + WINDOW)] % 50).tolist())
                n_held += len(got)
                if encoding == 'majority_vote':            # a row shows one label, the most frequent one and the lowest at a tie
                    same += bool(got) and got[0] in want
                    outside += bool(got) and got[0] not in want
                else:
                    same += got == want
                    outside += len([label for label in got if label not in want])
                    missing += len([label for label in want if label not in got])
            line = f"{name}, {encoding} | kept {rows.n_windows_retained} of {rows.n_windows_built} windows | "
            if encoding == 'majority_vote':
                line += f"the label of a row is stamped inside its window in {same} rows and outside it in {outside}"
            else:
                line += (f"{same} rows hold exactly the labels stamped inside their window | of {n_held} held labels, {outside} are stamped outside "
                         f"their window | {missing} labels are stamped inside a kept window and not held")
            # A call that reads labels off a clock names the setting that reads them at their time stamps (F-40).
            named = any('reading_method' in message for message in said + lines)
            print(line + f" | the call names `reading_method`: {'yes' if named else 'no'}")


def part_4():
    print("Part 4 | the three encodings, window_size=0.5: the labels of a row against the labels stamped inside its window")
    encodings({})


def part_5():
    print("Part 5 | the three encodings with nmi.Categorical(reading_method='timestamps'), window_size=0.5")
    try:
        nmi.Categorical(np.zeros(3, dtype=int), timestamps=np.arange(3.0), reading_method='timestamps')
    except TypeError:
        print("this version of the library has no setting `reading_method`")
        return
    encodings({'reading_method': 'timestamps'})


if __name__ == '__main__':
    parts = {'1': part_1, '2': part_2, '3': part_3, '4': part_4, '5': part_5}
    for number in (sys.argv[1:] or sorted(parts)):
        parts[number]()
