"""What the step F-102 changes: spike times below 0, a cap that drops no spike, KSG on rows that never vary, the offsets
of the windows and the chunks of the rigorous correction that have too few rows.

The numbers of the parts are the numbers of the items of the step. Part 1 moves a recording of 60 s by some time. Part 4
reads the rows of a plan at each of its offsets. Each value of a signal is the time of its sample, so the rows show how
far each signal moves.

The output before the step F-102 (commit 61eb1ed, 27 Dec 2026):

1. A recording of 60 s and the same recording moved by some time
   two populations      moved by     0.0 s   0.1007 bits
   two populations      moved by   128.0 s   0.1007 bits
   two populations      moved by   -20.5 s   ValueError: The spike times of neuron 0 of `x` contain negative values.
   two populations      moved by  -128.0 s   ValueError: The spike times of neuron 0 of `x` contain negative values.
   counts and samples   moved by     0.0 s   0.4773 bits
   counts and samples   moved by   128.0 s   0.4773 bits
   counts and samples   moved by   -20.5 s   ValueError: The spike times of neuron 0 of `x` contain negative values.
   counts and samples   moved by  -128.0 s   ValueError: The spike times of neuron 0 of `x` contain negative values.
   transfer entropy     moved by     0.0 s   0.1696 bits
   transfer entropy     moved by   128.0 s   0.1696 bits
   transfer entropy     moved by   -20.5 s   ValueError: The spike times of neuron 0 of `source` contain negative values.
   transfer entropy     moved by  -128.0 s   ValueError: The spike times of neuron 0 of `source` contain negative values.
   a population from 20 s to 60 s beside one without a spike, moved by    0.0 s, windows: 39
   a population from 20 s to 60 s beside one without a spike, moved by  -20.0 s, windows: 39
   a population from 20 s to 60 s beside one without a spike, moved by -100.0 s, windows: ValueError: nmi.Spikes(duration=...) of `y` must be a number above 0.0. It is -40.0.
2. A cap of one spike on a train with one spike in every second
   The fullest window of the signal `x` needs 2 slots, more than the 1 that nmi.Spikes(max_spikes_per_window=1) keeps. The cap drops 0 of the 18 spikes in the windows of the signal (0.0%).
3. KSG on two signals of 300 ones
   exclusion_window='auto' ValueError: KSG takes its exclusion window from the autocorrelation time of the rows (nmi.Estimator('ksg', exclusion_windo
   exclusion_window=0      0.0089 bits
4. The offsets of the windows
   windows of 5 at a step of 1 on 1000 stamps with jitter, one jitter for both signals: [995, 996, 996, 996, 995, 995, 996, 995, 996, 995, 995, 996]
   windows of 5 at a step of 1 on 1000 stamps with jitter, a jitter for each signal: [996, 995, 995, 995, 995, 994, 995, 994, 995, 994, 996, 995]
   periods of 1 and 1.9925, a step of 5.9775, x and y are fast, slow: x and y move by [(0.0, 0.0), (2.0, 1.992), (4.0, 3.985), (5.0, 3.985)]
   periods of 1 and 1.9925, a step of 5.9775, x and y are slow, fast: x and y move by [(0.0, 0.0), (1.992, 2.0), (3.985, 4.0)]
5. The rigorous correction on few rows
   KSG, 40 rows of two channels: InsufficientDataError: The estimate of n_chunks=9, chunk_id=4 cannot be made. KSG needs 4 neighbours for each row (nmi.Estimator('ksg
   Gaussian, 60 rows of six channels: InsufficientDataError: The estimate of n_chunks=5, chunk_id=0 cannot be made. The Gaussian estimator needs more rows than the dimensi
   a network, 12 rows of two channels: InsufficientDataError: The estimate of n_chunks=7, chunk_id=5 cannot be made. Split(train_fraction=0.9) of 1 row is less than one row

The output after the step F-102:

1. A recording of 60 s and the same recording moved by some time
   two populations      moved by     0.0 s   0.1007 bits
   two populations      moved by   128.0 s   0.1007 bits
   two populations      moved by   -20.5 s   0.1007 bits
   two populations      moved by  -128.0 s   0.1007 bits
   counts and samples   moved by     0.0 s   0.4773 bits
   counts and samples   moved by   128.0 s   0.4773 bits
   counts and samples   moved by   -20.5 s   0.4773 bits
   counts and samples   moved by  -128.0 s   0.4773 bits
   transfer entropy     moved by     0.0 s   0.1696 bits
   transfer entropy     moved by   128.0 s   0.1696 bits
   transfer entropy     moved by   -20.5 s   0.1696 bits
   transfer entropy     moved by  -128.0 s   0.1696 bits
   a population from 20 s to 60 s beside one without a spike, moved by    0.0 s, windows: 39
   a population from 20 s to 60 s beside one without a spike, moved by  -20.0 s, windows: 39
   a population from 20 s to 60 s beside one without a spike, moved by -100.0 s, windows: 39
2. A cap of one spike on a train with one spike in every second
   no warning
3. KSG on two signals of 300 ones
   exclusion_window='auto' 0.0089 bits
   exclusion_window=0      0.0089 bits
4. The offsets of the windows
   windows of 5 at a step of 1 on 1000 stamps with jitter, one jitter for both signals: [996, 996, 996, 996, 996, 996, 996, 996, 996, 996, 996, 996]
   windows of 5 at a step of 1 on 1000 stamps with jitter, a jitter for each signal: [996, 995, 995, 995, 996, 995, 995, 995, 995, 995, 996, 995]
   periods of 1 and 1.9925, a step of 5.9775, x and y are fast, slow: x and y move by [(0.0, 0.0), (2.0, 1.992), (4.0, 3.985)]
   periods of 1 and 1.9925, a step of 5.9775, x and y are slow, fast: x and y move by [(0.0, 0.0), (1.992, 2.0), (3.985, 4.0)]
5. The rigorous correction on few rows
   KSG, 40 rows of two channels: 0.6875 bits, is_reliable=False, n_zero_chunks=15 of 55, n_chunks_used=[1, 2, 3, 4, 5, 6]
      1 warning: Fit for this call: 15 of 55 rungs of the gamma ladder produced nothing and are left out of the fit (gamma 9: 5 of 9, gamma 10: 10 of 10).
   Gaussian, 60 rows of six channels: 2.2209 bits, is_reliable=False, n_zero_chunks=45 of 55, n_chunks_used=[1, 2, 3, 4]
      1 warning: Fit for this call: 45 of 55 rungs of the gamma ladder produced nothing and are left out of the fit (gamma 5: 5 of 5, gamma 6: 6 of 6, gamma 7: 7 of 7, gamma 8: 8 of 8, gamma 9: 9 of 9, gamma 10: 10 of 10).
   a network, 12 rows of two channels: no value, is_reliable=False, n_zero_chunks=54 of 55, n_chunks_used=[]
      1 warning: Fit for this call: 54 of 55 rungs of the gamma ladder produced nothing and are left out of the fit (gamma 2: 2 of 2, gamma 3: 3 of 3, gamma 4: 4 of 4, gamma 5: 5 of 5, gamma 6: 6 of 6, gamma 7: 7 of 7, gamma 8: 8 of 8, gamma 9: 9 of 9, gamma 10: 10 of 10).
"""
import re
import warnings
from collections import OrderedDict

import numpy as np

import neural_mi as nmi
from neural_mi.data import create_dataset
from neural_mi.data.plan import RowPlan, resolve_stream

KSG, GAUSSIAN = nmi.Estimator('ksg'), nmi.Estimator('gaussian')
QUIET = dict(seed=0, show_progress=False)


def outcome(call):
    """The value of ``call`` with the texts of its warnings, or the class and the start of its error."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            value = call()
        except (ValueError, TypeError) as error:
            value = f"{type(error).__name__}: {' '.join(str(error).split())[:110]}"
    return value, [' '.join(str(w.message).split()) for w in caught]


def spike_times_below_0():
    print('1. A recording of 60 s and the same recording moved by some time')
    rng = np.random.default_rng(3)
    x = [np.sort(rng.integers(0, 60 * 1024, 200)) / 1024 for _ in range(2)]
    y = [np.sort(np.r_[train[::2] + 1 / 16, rng.integers(0, 60 * 1024, 50) / 1024]) for train in x]
    # 16 samples per second: the number of spikes of each train in the last quarter of a second, with noise.
    clock = np.arange(60 * 16) / 16
    counts = np.stack([np.searchsorted(t, clock) - np.searchsorted(t, clock - 0.25) for t in x], axis=1)
    samples = counts + 0.5 * rng.normal(size=counts.shape)

    def moved(trains, move, **settings):
        return nmi.Spikes([train + move for train in trains], **settings)

    calls = {
        'two populations': lambda t: nmi.mi(moved(x, t), moved(y, t), window_size=1.0, estimator=KSG, **QUIET),
        'counts and samples': lambda t: nmi.mi(moved(x, t, bin_size=0.125),
                                               nmi.Continuous(samples, timestamps=clock + t),
                                               window_size=0.5, estimator=KSG, **QUIET),
        'transfer entropy': lambda t: nmi.transfer_entropy(
            source=moved(x, t, bin_size=0.125), target=moved(y, t, bin_size=0.125), history_window=2,
            estimator=GAUSSIAN, **QUIET)}
    for name, call in calls.items():
        for move in (0.0, 128.0, -20.5, -128.0):
            value, _ = outcome(lambda: f'{call(move).estimate:.4f} bits')
            print(f'   {name:20s} moved by {move:7.1f} s   {value}')
    trains = [np.arange(20.0, 60.0, 0.5), np.array([])]
    for move in (0.0, -20.0, -100.0):
        value, _ = outcome(lambda: create_dataset(
            moved(trains[:1], move, drop_empty_windows=False),
            moved(trains[1:], move, drop_empty_windows=False, duration=60.0 + move), window_size=1.0).n_windows_built)
        print(f'   a population from 20 s to 60 s beside one without a spike, moved by {move:6.1f} s, windows: {value}')


def a_cap_that_drops_nothing():
    print('2. A cap of one spike on a train with one spike in every second')
    _, said = outcome(lambda: create_dataset(nmi.Spikes([np.arange(20.0)], max_spikes_per_window=1), window_size=1.0))
    print('  ', next((text for text in said if 'fullest window' in text), 'no warning'))


def rows_that_never_vary():
    print('3. KSG on two signals of 300 ones')
    for window in ('auto', 0):
        estimator = nmi.Estimator('ksg', exclusion_window=window)
        value, _ = outcome(
            lambda: f"{nmi.mi(np.ones((300, 1)), np.ones((300, 1)), estimator=estimator, **QUIET).estimate:.4f} bits")
        print(f'   exclusion_window={window!r:6} {value}')


def the_offsets_of_the_windows():
    print('4. The offsets of the windows')
    values = np.random.default_rng(0).normal(size=(2, 1000, 1))
    counts = {}
    for shared in (True, False):
        for seed in range(12):
            stamps = np.arange(1000.0) + np.random.default_rng(seed).uniform(-0.2, 0.2, (2, 1000))
            x, y = (nmi.Continuous(data, timestamps=stamps[0 if shared else i]) for i, data in enumerate(values))
            result, _ = outcome(lambda: nmi.mi(x, y, window_size=5, step_size=1, estimator=GAUSSIAN, **QUIET))
            counts.setdefault(shared, []).append(int(result.repeats['n_windows_built'][0]))
        print(f"   windows of 5 at a step of 1 on 1000 stamps with jitter, "
              f"{'one jitter for both signals' if shared else 'a jitter for each signal'}: {counts[shared]}")
    period = 1.9925
    settings = {'window_size': 2 * period, 'step_size': 3 * period}
    fast = resolve_stream(np.arange(60.0)[:, None], None, 'continuous', {**settings, 'sample_rate': 1.0})
    slow = resolve_stream(period * np.arange(30.0)[:, None], None, 'continuous',
                          {**settings, 'sample_rate': 1.0 / period})
    for name, streams in (('fast, slow', (fast, slow)), ('slow, fast', (slow, fast))):
        plan = RowPlan(OrderedDict(zip('xy', streams)), shift=True)
        shifter = outcome(plan.rows)[0]['shifter']
        base = shifter.windows_at(0)
        moves = []
        for shift in shifter.offsets:
            moved = shifter.windows_at(shift)
            moves.append(tuple(round(float((moved[s] - base[s])[:, 0, 0].mean()), 3) for s in 'xy'))
        print(f'   periods of 1 and {period}, a step of {3 * period}, x and y are {name}: x and y move by {moves}')


def chunks_with_too_few_rows():
    print('5. The rigorous correction on few rows')
    rng = np.random.default_rng(0)
    x = rng.standard_normal((60, 6))
    y = x + rng.standard_normal((60, 6))
    network = dict(model=nmi.Model(embedding_dim=2, hidden_dim=8, n_layers=1), training=nmi.Training(max_epochs=2),
                   device='cpu')
    calls = {'KSG, 40 rows of two channels': (40, 2, dict(estimator=KSG)),
             'Gaussian, 60 rows of six channels': (60, 6, dict(estimator=GAUSSIAN)),
             'a network, 12 rows of two channels': (12, 2, network)}
    for name, (n, d, settings) in calls.items():
        result, said = outcome(lambda: nmi.mi(x[:n, :d], y[:n, :d], rigorous=True, **settings, **QUIET))
        if isinstance(result, str):
            print(f'   {name}: {result}')
            continue
        row = result.repeats.iloc[0]
        value = 'no value' if result.estimate is None else f'{result.estimate:.4f} bits'
        print(f"   {name}: {value}, is_reliable={bool(row['is_reliable'])}, "
              f"n_zero_chunks={row['n_zero_chunks']} of 55, n_chunks_used={list(row['n_chunks_used'])}")
        about = [text for text in said if 'produced nothing and are left out' in text]
        print(f"      {len(about)} warning: {re.sub(r'. A rung.*', '.', about[0])}")


if __name__ == '__main__':
    nmi.set_verbosity('error')
    for part in (spike_times_below_0, a_cap_that_drops_nothing, rows_that_never_vary, the_offsets_of_the_windows,
                 chunks_with_too_few_rows):
        part()
