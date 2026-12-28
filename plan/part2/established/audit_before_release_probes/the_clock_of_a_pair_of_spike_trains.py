"""The clock and the kept windows of a pair of spike trains in a recording of three neurons.

The clock is the start of the first window. A pair that is read on its own starts at the later of its two first spikes
(the clock of the pair). The windows of a whole recording start at the first spike of any neuron (the clock of the
recording). Neuron a fires once per second for 600 s. Neuron b repeats 80% of the spikes of a 10 ms later and adds
0.3 spikes per second. Neuron c fires 6 times per second and shares nothing with them. A row is the number of spikes
in a window of 0.5 s. The estimates are those of the Gaussian estimator.

Part 1 compares the two clocks and three rules for the kept windows in one recording. It also gives the estimates of 25
other clocks. Part 2 compares the two clocks over 200 recordings. Part 3 gives the pair (a, b) to nmi.mi. There a and b
fire during 100 of the 600 s.

Run it from the root of the repository:
    python plan/part2/established/audit_before_release_probes/the_clock_of_a_pair_of_spike_trains.py

OUTPUT
1. One recording. The first spikes are at 0.180 s, 0.190 s, 0.149 s
   both neurons of the pair fired: clock of the pair 0.428 bits (400 windows), clock of the recording 0.463 bits (399 windows), 25 other clocks 0.305 to 0.480 bits
   any neuron fired: clock of the pair 0.577 bits (1173 windows), clock of the recording 0.591 bits (1172 windows), 25 other clocks 0.534 to 0.618 bits
   every window: clock of the pair 0.583 bits (1197 windows), clock of the recording 0.598 bits (1197 windows), 25 other clocks 0.542 to 0.625 bits
2. The mean over 200 recordings
   both neurons of the pair fired: clock of the pair 0.3559 bits, clock of the recording 0.3532 bits, difference 0.0027 +- 0.0042 bits
   every window: clock of the pair 0.5910 bits, clock of the recording 0.5919 bits, difference -0.0008 +- 0.0022 bits
3. Neurons a and b fire between 200 s and 300 s, nmi.mi with window_size=0.5
   use_random_window_offset=True: the pair in the recording 0.344 bits (60 of 196 windows), the call on the two trains 0.344 bits (60 of 196 windows)
   use_random_window_offset=False: the pair in the recording 0.703 bits (1152 of 1198 windows), the call on the two trains 0.325 bits (61 of 197 windows)
"""
import warnings

import numpy as np

import neural_mi as nmi

warnings.simplefilter('ignore')
nmi.set_verbosity('error')
WINDOW = 0.5
KEPT = {'both neurons of the pair fired': lambda x, y, z: (x > 0) & (y > 0),
        'any neuron fired': lambda x, y, z: (x > 0) | (y > 0) | (z > 0),
        'every window': lambda x, y, z: np.ones(len(x), bool)}


def trains(seed, seconds=600.0):
    rng = np.random.default_rng(seed)
    a = np.sort(rng.uniform(0, seconds - 1, rng.poisson(1.0 * seconds)))
    b = np.sort(np.concatenate([a[rng.random(len(a)) < 0.8] + 0.01,
                                rng.uniform(0, seconds - 1, rng.poisson(0.3 * seconds))]))
    c = np.sort(rng.uniform(0, seconds - 1, rng.poisson(6.0 * seconds)))
    return a, b, c


def counts(train, starts):
    return np.searchsorted(train, starts + WINDOW - 1e-9) - np.searchsorted(train, starts - 1e-9)


def rows(a, b, c, start, end, kept):
    """The counts of a and b in the windows between start and end that the rule keeps."""
    starts = start + WINDOW * np.arange(int(np.floor((end - start) / WINDOW)))
    x, y, z = (counts(train, starts) for train in (a, b, c))
    keep = KEPT[kept](x, y, z)
    return x[keep].astype(float), y[keep].astype(float)


def bits(x, y):
    """The estimate of the Gaussian estimator for two columns."""
    return -0.5 * np.log2(1 - np.corrcoef(x, y)[0, 1] ** 2)


def clocks(a, b, c):
    return ((max(a[0], b[0]), min(a[-1], b[-1])), (min(a[0], b[0], c[0]), max(a[-1], b[-1], c[-1])))


if __name__ == '__main__':
    a, b, c = trains(0)
    of_the_pair, of_the_recording = clocks(a, b, c)
    print('1. One recording. The first spikes are at ' + ', '.join(f'{train[0]:.3f} s' for train in (a, b, c)))
    for kept in KEPT:
        own, whole = rows(a, b, c, *of_the_pair, kept), rows(a, b, c, *of_the_recording, kept)
        others = [bits(*rows(a, b, c, of_the_recording[0] + s, of_the_recording[1], kept))
                  for s in np.linspace(0, WINDOW, 26)[:-1]]
        print(f'   {kept}: clock of the pair {bits(*own):.3f} bits ({len(own[0])} windows), clock of the recording '
              f'{bits(*whole):.3f} bits ({len(whole[0])} windows), 25 other clocks {min(others):.3f} to '
              f'{max(others):.3f} bits')
    print('2. The mean over 200 recordings')
    for kept in ('both neurons of the pair fired', 'every window'):
        pairs = np.array([[bits(*rows(*trio, *clock, kept)) for clock in clocks(*trio)]
                          for trio in map(trains, range(200))])
        difference = pairs[:, 0] - pairs[:, 1]
        print(f'   {kept}: clock of the pair {pairs[:, 0].mean():.4f} bits, clock of the recording '
              f'{pairs[:, 1].mean():.4f} bits, difference {difference.mean():.4f} +- '
              f'{difference.std() / np.sqrt(len(difference)):.4f} bits')
    print('3. Neurons a and b fire between 200 s and 300 s, nmi.mi with window_size=0.5')
    a, b = (train[(train > 200) & (train < 300)] for train in (a, b))
    for moves in (True, False):
        call = dict(window_size=WINDOW, training=nmi.Training(use_random_window_offset=moves),
                    estimator=nmi.Estimator('gaussian'), seed=0, show_progress=False)
        pair = nmi.mi(nmi.Spikes([a, b, c], bin_size=WINDOW), pairwise=[(0, 1)], **call)
        alone = nmi.mi(nmi.Spikes([a], bin_size=WINDOW), nmi.Spikes([b], bin_size=WINDOW), **call)
        print(f'   use_random_window_offset={moves}: ' + ', '.join(
            f'{name} {r.estimate:.3f} bits ({r.repeats.n_windows_retained[0]} of {r.repeats.n_windows_built[0]} windows)'
            for name, r in (('the pair in the recording', pair), ('the call on the two trains', alone))))
