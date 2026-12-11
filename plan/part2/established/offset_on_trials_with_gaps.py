"""What the offset of the windows does to trials that have gaps between them.

The owner said on 11 Dec 2026: unless trials are concatenated without a gap, the recording has gaps between them.
A window then cannot join two trials, and a shift works only where it is allowed. This script checks that
statement on the library as it is.

Part 1 builds the moved rows and trains nothing. A sample holds the number of its trial times 1000 plus its place
in the trial, so a row shows which trial it reads and whether it moved. For 200 drawn offsets the part counts the
rows that moved and the rows that hold samples of two trials.

Part 2 estimates. In its data the class of a trial sets which sample of the trial is raised, as in the trial
test of `offset_with_exact_pairing.py`. Each line gives the default and `Training(use_random_window_offset=False)`
as means over three recordings.

Run it with `python plan/part2/established/offset_on_trials_with_gaps.py 2>/dev/null`. The lines below are its
output of 11 Dec 2026 on commit f2a49a2 (Apple M3 Pro, CPU).

Part 1 | the moved rows of trials with gaps
a  trials of 0.5 s every 1.5 s, window_size=0.5 (a window is one trial) | 200 trials | 199 rows | 0 of 200 offsets move a row | the rows that move at one offset: 0 % on average, 0 % at most | rows that hold samples of two trials: 0
b  trials of 0.1 s every 0.3 s, window_size=0.05 (a trial holds two windows) | 200 trials | 399 rows | 178 of 200 offsets move a row | the rows that move at one offset: 45 % on average, 50 % at most | rows that hold samples of two trials: 0
c  the trials of line a, window_size=0.1 (a trial holds five windows) | 200 trials | 999 rows | 187 of 200 offsets move a row | the rows that move at one offset: 75 % on average, 80 % at most | rows that hold samples of two trials: 0
d  trials of 0.5 s whose starts lie 1.0 to 1.5 s apart, window_size=0.5 | 200 trials | 4 rows | 0 of 200 offsets move a row | the rows that move at one offset: 0 % on average, 0 % at most | rows that hold samples of two trials: 0
e  one spike in each trial of 0.05 s, beside a signal at 100 Hz that is stamped inside the trials, window_size=0.05 | 200 trials | 199 rows | 22 of 200 offsets move a row | the rows that move at one offset: 11 % on average, 99 % at most | rows that hold samples of two trials: 0
f  two spike signals with one spike in each trial of 0.05 s, window_size=0.05 | 200 trials | 199 rows | 88 of 200 offsets move a row | the rows that move at one offset: 44 % on average, 99 % at most | rows that hold samples of two trials: 0
Part 2 | estimates on trials in which the class sets which sample is raised
a  trials of 5 samples without a gap between them, nmi.mi(X, Y, window_size=0.05) | exact 2.00 | the default: 0.42 (0.10 to 0.72), held-out 0.42, 2999 rows | the offset off: 1.81 (1.76 to 1.86), held-out 1.73, 3000 rows
b  the same trials with a gap of 0.1 s after each, time stamps, nmi.mi(X, Y, window_size=0.05) | exact 2.00 | the default: 1.81 (1.74 to 1.86), held-out 1.78, 2999 rows | the offset off: 1.81 (1.76 to 1.86), held-out 1.73, 3000 rows
c  the same trials as rows that are built before the call, nmi.mi(x_rows, y_rows) | exact 2.00 | the default: 1.81 (1.76 to 1.86), held-out 1.73 | the offset off: 1.81 (1.76 to 1.86), held-out 1.73
d  trials of 10 samples with a gap of 0.2 s, the raised sample lies in the first half, nmi.mi(X, Y, window_size=0.05) | exact not known | the default: 0.26 (0.25 to 0.27), held-out 0.25, 5999 rows | the offset off: 0.76 (0.75 to 0.78), held-out 0.72, 6000 rows
e  one spike in each trial of 0.05 s with a gap of 0.1 s, Y at 100 Hz inside the trials is the bin of 5 ms of the spike, window_size=0.05 | exact 3.32 | the default: 3.01 (2.97 to 3.03), held-out 2.98, 2999 rows, coding_precision [0.01, 0.01, 0.01] | the offset off: 3.05 (3.03 to 3.08), held-out 3.02, 3000 rows, coding_precision [0.01, 0.01, 0.01]
"""
import sys
import warnings
from collections import OrderedDict

import numpy as np

import neural_mi as nmi
from neural_mi.data.plan import RowPlan, check_clocks, resolve_streams, signal_entry

P = 0.01                                                   # the period of 100 Hz
FIXED = nmi.Training(use_random_window_offset=False)
QUIET = dict(show_progress=False, device='cpu')


def moving_plan(signals, **window):
    """The row plan of a call that moves its windows, built as `nmi.data.create_dataset` builds its plan."""
    entries = OrderedDict((name, signal_entry(signal, window, where=name)) for name, signal in signals.items())
    check_clocks(entries, repr)
    return RowPlan(resolve_streams(entries, where=lambda name: name), shift=True)


def trial_stamps(onsets, length):
    """The time stamps of trials of `length` samples at 100 Hz that start at `onsets`, and the number that each
    sample holds: its trial times 1000 plus its place in the trial."""
    place = np.arange(length)
    stamps = (np.asarray(onsets)[:, None] + place[None, :] * P).ravel()
    number = (np.arange(len(onsets))[:, None] * 1000 + place[None, :]).ravel().astype(float)
    return stamps, number


def moved_rows(label, signals, n_trials, **window):
    """How many rows a plan has, how many of them move at 200 drawn offsets, and how many hold two trials."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        plan = moving_plan(signals, **window)
        rows = plan.rows()
    shifter = rows['shifter']
    base = shifter.windows_at(0)
    n_rows = len(rows['times'])
    draws = np.random.default_rng(0).uniform(0.0, float(plan.step), 200)
    moved_share, two_trials, offsets_that_move = [], 0, 0
    for offset in draws:
        moved = shifter.windows_at(float(offset))
        changed = np.zeros(n_rows, dtype=bool)
        for name in moved:
            a, b = np.asarray(moved[name], dtype=float), np.asarray(base[name], dtype=float)
            changed |= np.abs(a - b).reshape(n_rows, -1).max(1) > 1e-6
            if not isinstance(signals[name], nmi.Spikes):
                trial = np.floor(a[:, 0, :] / 1000.0)
                two_trials += int((trial.min(1) != trial.max(1)).sum())
        moved_share.append(changed.mean())
        offsets_that_move += int(changed.any())
    said = [str(w.message) for w in caught if 'window' in str(w.message).lower()]
    print(f"{label} | {n_trials} trials | {n_rows} rows | {offsets_that_move} of 200 offsets move a row | the rows that move at one offset: "
          f"{100 * np.mean(moved_share):.0f} % on average, {100 * np.max(moved_share):.0f} % at most | rows that hold samples of two trials: {two_trials}"
          + (f" | the call says: {said[0][:230]}" if said else ""), flush=True)


def part_1():
    print("Part 1 | the moved rows of trials with gaps")
    n = 200
    stamps, number = trial_stamps(np.arange(n) * 1.5, 50)
    X, Y = nmi.Continuous(number[:, None], timestamps=stamps), nmi.Continuous(number[:, None] + 0.5, timestamps=stamps)
    moved_rows("a  trials of 0.5 s every 1.5 s, window_size=0.5 (a window is one trial)", OrderedDict(x=X, y=Y), n, window_size=0.5)
    stamps, number = trial_stamps(np.arange(n) * 0.3, 10)
    X, Y = nmi.Continuous(number[:, None], timestamps=stamps), nmi.Continuous(number[:, None] + 0.5, timestamps=stamps)
    moved_rows("b  trials of 0.1 s every 0.3 s, window_size=0.05 (a trial holds two windows)", OrderedDict(x=X, y=Y), n, window_size=0.05)
    stamps, number = trial_stamps(np.arange(n) * 1.5, 50)
    moved_rows("c  the trials of line a, window_size=0.1 (a trial holds five windows)",
               OrderedDict(x=nmi.Continuous(number[:, None], timestamps=stamps), y=nmi.Continuous(number[:, None] + 0.5, timestamps=stamps)), n, window_size=0.1)
    onsets = np.cumsum(np.random.default_rng(1).uniform(1.0, 1.5, n))
    onsets = np.round(onsets / P) * P                                       # every trial starts on a sample of the 100 Hz clock
    stamps, number = trial_stamps(onsets - onsets[0], 50)
    moved_rows("d  trials of 0.5 s whose starts lie 1.0 to 1.5 s apart, window_size=0.5",
               OrderedDict(x=nmi.Continuous(number[:, None], timestamps=stamps), y=nmi.Continuous(number[:, None] + 0.5, timestamps=stamps)), n, window_size=0.5)
    onsets = np.arange(n) * 0.15
    stamps, number = trial_stamps(onsets, 5)
    spikes = onsets + 0.025                                                 # one spike in the middle of each trial
    spikes[0] = 0.0                                                         # the first spike puts the grid on the first trial
    moved_rows("e  one spike in each trial of 0.05 s, beside a signal at 100 Hz that is stamped inside the trials, window_size=0.05",
               OrderedDict(x=nmi.Spikes([spikes]), y=nmi.Continuous(number[:, None], timestamps=stamps)), n, window_size=0.05)
    second = onsets + 0.035
    second[0] = 0.0
    moved_rows("f  two spike signals with one spike in each trial of 0.05 s, window_size=0.05",
               OrderedDict(x=nmi.Spikes([spikes]), y=nmi.Spikes([second])), n, window_size=0.05)


def over_recordings(label, exact, make, seeds=range(3), precision_levels=None, **call):
    cells = []
    for name, training in (('the default', None), ('the offset off', FIXED)):
        estimates, held, rows, precisions = [], [], [], []
        for seed in seeds:
            X, Y = make(seed)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                r = nmi.mi(X, Y, training=training, seed=seed, **call, **QUIET)
                if precision_levels:
                    precisions.append(nmi.coding_precision(X, Y, corruption_levels=precision_levels, training=training, seed=seed, **call, **QUIET).get('coding_precision'))
            estimates.append(float(r.dataframe['estimate_mean'][0]))
            held.append(float(r.repeats['test_mi'][0]))
            rows.append(r.repeats['n_windows_retained'][0])
        text = f"{name}: {np.mean(estimates):.2f} ({min(estimates):.2f} to {max(estimates):.2f}), held-out {np.mean(held):.2f}"
        if rows[0] is not None:
            text += f", {int(rows[0])} rows"
        if precision_levels:
            text += f", coding_precision {[None if p is None else float(p) for p in precisions]}"
        cells.append(text)
    print(f"{label} | exact {exact} | " + ' | '.join(cells), flush=True)


def raised(rng, n_trials, length):
    """Trials of `length` samples of white noise. The class of a trial raises one of its first four samples by 3."""
    classes = rng.integers(0, 4, n_trials)
    x = rng.normal(size=(n_trials, length))
    x[np.arange(n_trials), classes] += 3.0
    y = np.repeat((classes + 0.05 * rng.normal(size=n_trials))[:, None], length, axis=1)
    return x, y


def part_2():
    print("Part 2 | estimates on trials in which the class sets which sample is raised")
    n = 3000

    def whole_trial(gap):
        def make(seed):
            rng = np.random.default_rng(seed)
            x, y = raised(rng, n, 5)
            if not gap:
                return nmi.Continuous(x.ravel()[:, None], sample_rate=100.0), nmi.Continuous(y.ravel()[:, None], sample_rate=100.0)
            stamps, _ = trial_stamps(np.arange(n) * 0.15, 5)
            return nmi.Continuous(x.ravel()[:, None], timestamps=stamps), nmi.Continuous(y.ravel()[:, None], timestamps=stamps)
        return make

    over_recordings("a  trials of 5 samples without a gap between them, nmi.mi(X, Y, window_size=0.05)", "2.00", whole_trial(False), window_size=0.05)
    over_recordings("b  the same trials with a gap of 0.1 s after each, time stamps, nmi.mi(X, Y, window_size=0.05)", "2.00", whole_trial(True), window_size=0.05)

    def rows_before(seed):
        x, y = raised(np.random.default_rng(seed), n, 5)
        return x[:, None, :], y[:, None, :]
    over_recordings("c  the same trials as rows that are built before the call, nmi.mi(x_rows, y_rows)", "2.00", rows_before)

    def two_windows(seed):
        rng = np.random.default_rng(seed)
        x, y = raised(rng, n, 10)
        stamps, _ = trial_stamps(np.arange(n) * 0.3, 10)
        return nmi.Continuous(x.ravel()[:, None], timestamps=stamps), nmi.Continuous(y.ravel()[:, None], timestamps=stamps)
    over_recordings("d  trials of 10 samples with a gap of 0.2 s, the raised sample lies in the first half, nmi.mi(X, Y, window_size=0.05)", "not known", two_windows, window_size=0.05)

    def spike_trials(seed):
        rng = np.random.default_rng(seed)
        onsets = np.arange(n) * 0.15
        inside = rng.uniform(0.002, 0.048, n)                               # the time of the one spike of each trial of 0.05 s
        inside[0] = 0.0                                                     # the first spike puts the grid on the first trial
        label = np.floor(inside / 0.005) + 0.05 * rng.normal(size=n)        # the bin of 5 ms of that spike: 3.32 bits
        stamps, _ = trial_stamps(onsets, 5)
        return nmi.Spikes([onsets + inside]), nmi.Continuous(np.repeat(label, 5)[:, None], timestamps=stamps)
    over_recordings("e  one spike in each trial of 0.05 s with a gap of 0.1 s, Y at 100 Hz inside the trials is the bin of 5 ms of the spike, window_size=0.05",
                    "3.32", spike_trials, precision_levels=[0.00125, 0.0025, 0.005, 0.01, 0.02], window_size=0.05)


if __name__ == '__main__':
    wanted = sys.argv[1:] or ['1', '2']
    if '1' in wanted:
        part_1()
    if '2' in wanted:
        part_2()
