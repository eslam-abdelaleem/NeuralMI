"""What each kind of call gives when the time stamps of a recording drift away from a straight line (step F-64 of
plan/part2/6_audit_fixes.md).

The script calls the library that it imports, so it measures the library before a change and after it. The two
outputs below come from the commit ffe2ac9 and from a copy of it in which the time stamps decide wherever a sample
lies a quarter of a period or more off the clock of its stretch. The copy has this rule in three places of
neural_mi/data/grid.py. The first is the sample that a window starts with (nearest_samples, reader b of the step).
The second is the reach of a window that is shorter than the period of its labels (slotted_samples). The third is the
row that a sample belongs to on the grid of a function over time (owned_samples).

Part 1 has a recording X of 20000 samples of white noise at about 100 Hz on five kinds of time stamps. A noise is
given in shares of a period. "two clocks" means that the second signal lies on a regular clock of its own. It then
follows the sample of X that lies nearest to its time by the time stamps, with the earlier sample up to 0.55 of the
way, as the library does. "one clock" means that both signals have the time stamps of X. The exact values are 2.044
bits for a window of one sample, 10.219 bits for a window of 5 samples, 1 bit for the labels and 1.161 bits for the
transfer entropy.

Part 2 has 3000 trials of two classes. Each label starts a state of X that stays until the next label. The part
compares the default reading of the labels with reading_method='timestamps'. Each number is the mean of three seeds.
"warned" counts the seeds in which the default call says that labels are stamped far from the time of their slot. No
exact value is given, because it depends on how the labels fall into the windows.

Part 3 looks at the lag on one clock. It counts the rows that do not pair a sample of X with the sample of Y that
follows it ("another pair"). It also gives the estimate for a signal that changes slowly.

Run it with

    python plan/part2/established/calls_on_stamps_that_drift.py

It takes about 5 seconds.

Output at ffe2ac9 (28 Dec 2026):

Part 1 | a recording of 200 s on five kinds of time stamps, bits
                                 | two clocks                                          | one clock
                                 | window of 1 | window of 5 |   labels | transfer | window of 1 | lag of 1 | transfer
a regular clock                  |        2.05 |       10.23 |     0.97 |     1.16 |        2.05 |     2.05 |     1.16
each stamp off by about 10 %     |        2.05 |       10.23 |     0.97 |     1.16 |        2.05 |     2.05 |     1.16
each interval has a noise of 1 % |        0.35 |        2.76 |     0.32 |     0.35 |        2.05 |     2.05 |     1.15
each interval has a noise of 2 % |        0.52 |        3.39 |     0.44 |     0.44 |        2.05 |     2.00 |     1.16
a rate that falls by 0.2 %       |        0.31 |        2.51 |     0.28 |     0.34 |        2.05 |     2.01 |     1.16
Part 2 | the labels of 3000 trials, bits
one label every 1 to 3 s, a window of 0.5 s | default 0.24, warned 3 of 3 | 'timestamps' 0.26
one label every 1 to 3 s, a window of 3.0 s | default 0.29, warned 3 of 3 | 'timestamps' 0.31
one label every 1.5 to 2.5 s, a window of 0.5 s | default 0.23, warned 3 of 3 | 'timestamps' 0.24
Part 3 | two signals that share their time stamps, with a lag of one sample
a regular clock                  | 0 of 19999 rows hold another pair | a slow signal 3.06 bits
each stamp off by about 10 %     | 0 of 19999 rows hold another pair | a slow signal 3.03 bits
each interval has a noise of 1 % | 0 of 19999 rows hold another pair | a slow signal 3.06 bits
each interval has a noise of 2 % | 52 of 19999 rows hold another pair | a slow signal 3.06 bits
a rate that falls by 0.2 %       | 20 of 20018 rows hold another pair | a slow signal 3.06 bits

Output with the time stamps in the three places:

Part 1 | a recording of 200 s on five kinds of time stamps, bits
                                 | two clocks                                          | one clock
                                 | window of 1 | window of 5 |   labels | transfer | window of 1 | lag of 1 | transfer
a regular clock                  |        2.05 |       10.23 |     0.97 |     1.16 |        2.05 |     2.05 |     1.16
each stamp off by about 10 %     |        2.05 |       10.23 |     0.97 |     1.16 |        2.05 |     2.05 |     1.16
each interval has a noise of 1 % |        1.62 |        7.74 |     0.89 |     1.04 |        2.05 |     1.84 |     1.15
each interval has a noise of 2 % |        2.02 |        8.86 |     0.97 |     0.94 |        2.05 |     1.86 |     1.15
a rate that falls by 0.2 %       |        2.04 |       10.07 |     0.97 |     1.16 |        2.05 |     2.02 |     1.16
Part 2 | the labels of 3000 trials, bits
one label every 1 to 3 s, a window of 0.5 s | default 0.77, warned 3 of 3 | 'timestamps' 0.26
one label every 1 to 3 s, a window of 3.0 s | default 0.37, warned 3 of 3 | 'timestamps' 0.31
one label every 1.5 to 2.5 s, a window of 0.5 s | default 0.87, warned 3 of 3 | 'timestamps' 0.24
Part 3 | two signals that share their time stamps, with a lag of one sample
a regular clock                  | 0 of 19999 rows hold another pair | a slow signal 3.06 bits
each stamp off by about 10 %     | 0 of 19999 rows hold another pair | a slow signal 3.03 bits
each interval has a noise of 1 % | 191 of 19999 rows hold another pair | a slow signal 3.05 bits
each interval has a noise of 2 % | 182 of 19999 rows hold another pair | a slow signal 3.05 bits
a rate that falls by 0.2 %       | 20 of 20018 rows hold another pair | a slow signal 3.06 bits
"""
import warnings
from dataclasses import replace

import numpy as np

import neural_mi as nmi
from neural_mi.data.plan import RowPlan

GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), seed=0, show_progress=False)
KSG = dict(estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)
N, PERIOD = 20000, 0.01
REGULAR = np.arange(N) * PERIOD


def kinds_of_stamps():
    """The five kinds of time stamps by name."""
    rng, k = np.random.default_rng(5), np.arange(N)
    return {
        'a regular clock': REGULAR,
        'each stamp off by about 10 %': REGULAR + rng.normal(0, 0.1 * PERIOD, N),
        'each interval has a noise of 1 %': np.r_[0.0, np.cumsum(PERIOD * (1 + rng.normal(0, 0.01, N - 1)))],
        'each interval has a noise of 2 %': np.r_[0.0, np.cumsum(PERIOD * (1 + rng.normal(0, 0.02, N - 1)))],
        'a rate that falls by 0.2 %': PERIOD * k * (1 + 1e-3 * k / N),
    }


def nearest(stamps, times):
    """The sample of ``stamps`` that is nearest to each time, the earlier one up to 0.55 of the way."""
    left = np.clip(np.searchsorted(stamps, times, side='right') - 1, 0, len(stamps) - 2)
    share = (times - stamps[left]) / (stamps[left + 1] - stamps[left])
    return np.where(share <= 0.55, left, left + 1)


def part_1():
    print('Part 1 | a recording of 200 s on five kinds of time stamps, bits')
    heads = ('window of 1', 'window of 5', 'labels', 'transfer', 'window of 1', 'lag of 1', 'transfer')
    print(f"{'':32} | {'two clocks':51} | one clock")
    print(f"{'':32} | " + ' | '.join(f'{head:>11}' if 'window' in head else f'{head:>8}' for head in heads))
    for name, stamps in kinds_of_stamps().items():
        r = np.random.default_rng(1)
        x, noise = r.standard_normal(N), r.standard_normal(N)
        now, before = x[nearest(stamps, REGULAR)], x[nearest(stamps, REGULAR - PERIOD)]
        past = np.r_[0.0, x[:-1]]
        X = nmi.Continuous(x, timestamps=stamps)

        def beside(values):
            return nmi.Continuous(values, sample_rate=1 / PERIOD)

        def with_x(values):
            return nmi.Continuous(values, timestamps=stamps)

        labels = nmi.Categorical((x > 0).astype(int), timestamps=stamps)
        results = (
            nmi.mi(X, beside(now + 0.25 * noise), window_size=PERIOD, **GAUSSIAN),
            nmi.mi(X, beside(now + 0.25 * noise), window_size=5 * PERIOD, **GAUSSIAN),
            nmi.mi(beside(now), labels, window_size=PERIOD, **KSG),
            nmi.transfer_entropy(source=X, target=beside(before + 0.5 * noise), history_window=2, **GAUSSIAN),
            nmi.mi(X, with_x(x + 0.25 * noise), window_size=PERIOD, **GAUSSIAN),
            nmi.mi(X, with_x(past + 0.25 * noise), window_size=PERIOD, lag=PERIOD, **GAUSSIAN),
            nmi.transfer_entropy(source=X, target=with_x(past + 0.5 * noise), history_window=2, **GAUSSIAN),
        )
        print(f'{name:32} | ' + ' | '.join(f'{result.estimate:11.2f}' if 'window' in head else f'{result.estimate:8.2f}'
                                           for head, result in zip(heads, results)))


def trials(shortest, longest, window, rate, seed, reading):
    """The estimate of one call on the labels of trials, the labels that it warns about and whether it warns."""
    r = np.random.default_rng(seed)
    stamps, labels = np.cumsum(r.uniform(shortest, longest, 3000)), r.integers(0, 2, 3000)
    times = np.arange(0, stamps[-1], 1 / rate)
    state = labels[np.clip(np.searchsorted(stamps, times, side='right') - 1, 0, None)] * 2.0 - 1.0
    x = state + 0.3 * r.standard_normal(len(times))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.mi(nmi.Continuous(x, sample_rate=rate), nmi.Categorical(labels, timestamps=stamps,
                                                                             reading_method=reading),
                        window_size=window, **KSG)
    return result.estimate, any('far from the time of their slot' in str(w.message) for w in caught)


def part_2():
    print('Part 2 | the labels of 3000 trials, bits')
    for shortest, longest, window, rate in ((1, 3, 0.5, 4.0), (1, 3, 3.0, 1.0), (1.5, 2.5, 0.5, 4.0)):
        clock = [trials(shortest, longest, window, rate, seed, 'clock') for seed in range(3)]
        stamped = [trials(shortest, longest, window, rate, seed, 'timestamps') for seed in range(3)]
        print(f'one label every {shortest} to {longest} s, a window of {window} s',
              f'default {np.mean([c[0] for c in clock]):.2f}, warned {sum(c[1] for c in clock)} of 3',
              f"'timestamps' {np.mean([s[0] for s in stamped]):.2f}", sep=' | ')


def part_3():
    print('Part 3 | two signals that share their time stamps, with a lag of one sample')
    for name, stamps in kinds_of_stamps().items():
        r = np.random.default_rng(1)
        numbers = nmi.Continuous(np.arange(N, dtype=float), timestamps=stamps)
        streams = nmi.data.create_dataset(numbers, numbers, window_size=PERIOD).plan.streams
        plan = RowPlan({'x': streams['x'], 'y': replace(streams['y'], lag=PERIOD)}, shift=True)
        windows = plan.rows()['windows']
        apart = np.asarray(windows['y']).ravel() - np.asarray(windows['x']).ravel()
        # A signal of sixty sines between 0.2 and 5 Hz. Y repeats it one period later with noise.
        speed, height, phase = r.uniform(0.2, 5, 60), r.standard_normal(60) / 30 ** 0.5, r.uniform(0, 2 * np.pi, 60)

        def slow(times):
            return (height * np.sin(2 * np.pi * speed * times[:, None] + phase)).sum(1)

        y = slow(stamps - PERIOD) + 0.1 * r.standard_normal(N)
        result = nmi.mi(nmi.Continuous(slow(stamps), timestamps=stamps), nmi.Continuous(y, timestamps=stamps),
                        window_size=PERIOD, lag=PERIOD, **GAUSSIAN)
        print(f'{name:32} | {int((apart != 1).sum())} of {len(apart)} rows hold another pair '
              f'| a slow signal {result.estimate:.2f} bits')


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    part_1()
    part_2()
    part_3()
