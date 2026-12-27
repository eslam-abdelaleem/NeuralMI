"""Which windows a pair of channels reads (pairwise=True), beside the call on the two channels.

The script runs the calls behind the point 39 of the points that wait for the owner. A line names the setting of the
offset: windows that move start one offset later at each epoch (the default), and windows that stay have
nmi.Training(use_random_window_offset=False). "n of N" gives the windows that an estimate reads of the windows of its
grid. A number after it is the estimate in bits.

The output after the step F-105 (27 Dec 2026). The step changes no estimate of it. Before the step the pairs whose windows
stay had None in place of the two counts:

1. nmi.mi on the pair (a, b) in windows of 0.5 s
   one count per window, Gaussian, windows that move: the pair in the recording of a and b 400 of 1197 0.428 | in the recording of a, b and c 400 of 1197 0.428 | the call on a and b 400 of 1197 0.428
   one count per window, Gaussian, windows that stay: the pair in the recording of a and b 585 of 1198 0.166 | in the recording of a, b and c 1173 of 1198 0.591 | the call on a and b 401 of 1198 0.429
   spike times, KSG, windows that move: the pair in the recording of a and b 400 of 1197 0.698 | in the recording of a, b and c 400 of 1197 0.698 | the call on a and b 400 of 1197 0.698
   spike times, KSG, windows that stay: the pair in the recording of a and b 585 of 1198 0.239 | in the recording of a, b and c 1173 of 1198 0.158 | the call on a and b 401 of 1198 0.767
2. nmi.transfer_entropy from a to b in bins of 0.1 s, history_window=3. b repeats the spikes of a 0.1 s later,
   and the first spikes of a and b come 20 s after the first spike of c.
   Gaussian: the pair in the recording of a and b 5784 rows 0.6224 | in the recording of a, b and c 5984 rows 0.6266 | the call on a and b 5782 rows 0.6215
   KSG: the pair in the recording of a and b 5784 rows 0.1234 | in the recording of a, b and c 5984 rows 0.1411 | the call on a and b 5782 rows 0.1376
3. nmi.mi on every pair (0, 1), (0, 2) and (1, 2) of the other kinds of signals, KSG. The channels of the
   labels have 2, 3 and 5 categories.
   silent windows kept, windows that move: the pairs 1199 of 1199 0.315, 1199 of 1199 0.000, 1199 of 1199 0.000 | the calls 1199 of 1199 0.315, 1199 of 1199 0.000, 1199 of 1199 0.000
   silent windows kept, windows that stay: the pairs 1200 of 1200 0.111, 1200 of 1200 0.006, 1200 of 1200 0.008 | the calls 1200 of 1200 0.264, 1200 of 1200 0.000, 1200 of 1200 0.000
   labels, windows that move: the pairs 249 of 249 0.009, 249 of 249 0.000, 249 of 249 0.000 | the calls 249 of 249 0.009, 249 of 249 0.000, 249 of 249 0.000
   labels, windows that stay: the pairs 250 of 250 0.000, 250 of 250 0.000, 250 of 250 0.107 | the calls 250 of 250 0.014, 250 of 250 0.023, 250 of 250 0.012
   samples with a pause, windows that move: the pairs 249 of 274 0.969, 249 of 274 0.025, 249 of 274 0.000 | the calls 249 of 274 0.969, 249 of 274 0.025, 249 of 274 0.000
   samples with a pause, windows that stay: the pairs 250 of 275 0.966, 250 of 275 0.013, 250 of 275 0.000 | the calls 250 of 275 0.966, 250 of 275 0.013, 250 of 275 0.000
4. The estimate and the first five trials of the permutation test of the pair (a, b), one count per window, Gaussian
   windows that move: the pair 0.4284 and 0.0044 0.0021 0.0030 0.0013 0.0047 | the call on a and b 0.4284 and 0.0032 0.0050 0.0008 0.0001 0.0001
   windows that stay: the pair 0.6057 and 0.0030 0.0000 0.0001 0.0008 0.0012 | the call on a and b 0.4288 and 0.0024 0.0036 0.0008 0.0024 0.0043
5. The rows of the pairs (a, b), (a, c) and (b, c) at the windows 0.5 and 1.0 under equalize_rows=True
   windows that move: [192, 219, 237, 352, 385, 409]
   windows that stay: [599, 599, 599, 599, 599, 599]
6. The pairs of four neurons. nmi.Spikes(drop_bursty_neurons=True) leaves out the neuron 1.
   windows that move: (0, 1) (0, 2) (0, 3) (1, 2) (1, 3) (2, 3)
   windows that stay: (0, 1) (0, 2) (1, 2)
7. Three neurons. The neurons 0 and 1 never fire in one window.
   windows that move: InsufficientDataError: The estimate of channel_x=0, channel_y=1 cannot be made. The signals share no stretch of time. The latest of their starts is 150.081. The earliest of their ends is 139.436.
   windows that stay: 542 of 579 0.161, 542 of 579 0.055, 542 of 579 0.029
8. The line of the log about the dropped windows of the pair (a, b) in the recording of a, b and c
   windows that move: ['25 of 1197 windows were dropped (2%).']
   windows that stay: ['25 of 1198 windows were dropped (2%).']
"""
import logging
import warnings

import numpy as np

import neural_mi as nmi

LENGTH = 600.0
QUIET = dict(seed=0, show_progress=False)
GAUSSIAN, KSG = nmi.Estimator('gaussian'), nmi.Estimator('ksg')
SETTINGS = {'windows that move': True, 'windows that stay': False}


def three_trains():
    """Three trains of 600 s. a fires 1 spike per second. b repeats 80% of the spikes of a 0.01 s later and has 0.3
    spikes per second of its own. c fires 6 spikes per second and shares nothing with a and b."""
    rng = np.random.default_rng(0)
    a = np.sort(rng.uniform(0, LENGTH - 1, rng.poisson(1.0 * LENGTH)))
    b = np.sort(np.concatenate([a[rng.random(len(a)) < 0.8] + 0.01,
                                rng.uniform(0, LENGTH - 1, rng.poisson(0.3 * LENGTH))]))
    return a, b, np.sort(rng.uniform(0, LENGTH - 1, rng.poisson(6.0 * LENGTH)))


def quietly(call):
    """The result of ``call``, or the reason of its stop."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return call()
    except Exception as error:
        return f"{type(error).__name__}: {' '.join(str(error).split())[:200]}"


def training(moves):
    return nmi.Training(use_random_window_offset=moves)


def of(result):
    """The windows and the estimate of every row of the result."""
    if isinstance(result, str):
        return result
    return ', '.join(f"{row['n_windows_retained']} of {row['n_windows_built']} {row['estimate']:.3f}"
                     for row in result.repeats.to_dict('records'))


def part_1():
    print('1. nmi.mi on the pair (a, b) in windows of 0.5 s')
    a, b, c = three_trains()
    for name, record, estimator in (('one count per window, Gaussian', dict(bin_size=0.5), GAUSSIAN),
                                    ('spike times, KSG', {}, KSG)):
        for words, moves in SETTINGS.items():
            own = dict(window_size=0.5, estimator=estimator, training=training(moves), **QUIET)
            pair = [quietly(lambda: nmi.mi(nmi.Spikes(trains, **record), pairwise=[(0, 1)], **own))
                    for trains in ([a, b], [a, b, c])]
            by_hand = quietly(lambda: nmi.mi(nmi.Spikes([a], **record), nmi.Spikes([b], **record), **own))
            print(f"   {name}, {words}: the pair in the recording of a and b {of(pair[0])} | in the recording of a, b and c "
                  f"{of(pair[1])} | the call on a and b {of(by_hand)}")


def part_2():
    print('2. nmi.transfer_entropy from a to b in bins of 0.1 s, history_window=3. b repeats the spikes of a 0.1 s later,')
    print('   and the first spikes of a and b come 20 s after the first spike of c.')
    a, b, c = (train[train > 20.0] if k < 2 else train for k, train in enumerate(three_trains()))
    b = b + 0.09

    def rows(result):
        if isinstance(result, str):
            return result
        return f"{result.details[0]['trainings']['train_eval_rows'].iloc[0]} rows {result.dataframe['estimate_mean'].iloc[0]:.4f}"
    for name, estimator in (('Gaussian', GAUSSIAN), ('KSG', KSG)):
        own = dict(history_window=3, estimator=estimator, **QUIET)
        pair = [quietly(lambda: nmi.transfer_entropy(nmi.Spikes(trains, bin_size=0.1), pairwise=[(0, 1)], **own))
                for trains in ([a, b], [a, b, c])]
        by_hand = quietly(lambda: nmi.transfer_entropy(source=nmi.Spikes([a], bin_size=0.1),
                                                       target=nmi.Spikes([b], bin_size=0.1), n_repeats=1, **own))
        print(f"   {name}: the pair in the recording of a and b {rows(pair[0])} | in the recording of a, b and c "
              f"{rows(pair[1])} | the call on a and b {rows(by_hand)}")


def signals(kind):
    """The channels 0, 1 and 2 of one recording as a function of the channels ``c`` of a record, and the window of the
    call."""
    trains = three_trains()
    if kind == 'silent windows kept':
        return (lambda c: nmi.Spikes([trains[i] for i in c], drop_empty_windows=False, duration=LENGTH)), 0.5
    values = np.random.default_rng(4).normal(size=(1000, 3))
    values[:, 1] += values[:, 0]
    if kind == 'samples with a pause':
        stamps = np.concatenate([np.arange(600.0), np.arange(700.0, 1100.0)])
        return (lambda c: nmi.Continuous(values[:, c], timestamps=stamps)), 4
    labels = np.stack([np.digitize(values[:, k], np.linspace(-1, 1, n - 1)) for k, n in enumerate((2, 3, 5))], axis=1)
    return (lambda c: nmi.Categorical(labels[:, c])), 4


def part_3():
    print('3. nmi.mi on every pair (0, 1), (0, 2) and (1, 2) of the other kinds of signals, KSG. The channels of the')
    print('   labels have 2, 3 and 5 categories.')
    for kind in ('silent windows kept', 'labels', 'samples with a pause'):
        x, window = signals(kind)
        for words, moves in SETTINGS.items():
            own = dict(window_size=window, estimator=KSG, training=training(moves), **QUIET)
            print(f"   {kind}, {words}: the pairs", of(quietly(lambda: nmi.mi(x([0, 1, 2]), pairwise=True, **own))),
                  '| the calls', ', '.join(of(quietly(lambda: nmi.mi(x([i]), x([j]), **own)))
                                           for i, j in ((0, 1), (0, 2), (1, 2))))


def part_4():
    print('4. The estimate and the first five trials of the permutation test of the pair (a, b), one count per window, Gaussian')
    a, b, c = three_trains()

    def null(result, pair=None):
        if isinstance(result, str):
            return result
        trials = result.details[0]['null_distribution']
        return (f"{result.dataframe['estimate_mean'].iloc[0]:.4f} and "
                + ' '.join(f"{value:.4f}" for value in list(trials[pair] if pair else trials)[:5]))
    for words, moves in SETTINGS.items():
        own = dict(window_size=0.5, estimator=GAUSSIAN, training=training(moves),
                   permutation=nmi.Permutation(n_permutations=50), **QUIET)
        count = dict(bin_size=0.5)
        pairs = quietly(lambda: nmi.mi(nmi.Spikes([a, c], **count), nmi.Spikes([b, c], **count), pairwise=[(0, 0)], **own))
        by_hand = quietly(lambda: nmi.mi(nmi.Spikes([a], **count), nmi.Spikes([b], **count), **own))
        print(f"   {words}: the pair {null(pairs, (0, 0))} | the call on a and b {null(by_hand)}")


def part_5():
    print('5. The rows of the pairs (a, b), (a, c) and (b, c) at the windows 0.5 and 1.0 under equalize_rows=True')
    for words, moves in SETTINGS.items():
        result = quietly(lambda: nmi.mi(nmi.Spikes(list(three_trains())), pairwise=True, window_size=[0.5, 1.0],
                                        equalize_rows=True, estimator=KSG, training=training(moves), **QUIET))
        print(f"   {words}:", result if isinstance(result, str) else result.repeats['train_eval_rows'].tolist())


def part_6():
    print('6. The pairs of four neurons. nmi.Spikes(drop_bursty_neurons=True) leaves out the neuron 1.')
    rng = np.random.default_rng(5)
    quiet = [np.sort(rng.uniform(0, 300, rng.poisson(rate * 300))) for rate in (3.0, 5.0, 4.0)]
    burst = np.sort(np.concatenate([rng.uniform(0, 300, 200), 50.0 + 0.2 * rng.random(200)]))
    x = nmi.Spikes([quiet[0], burst, *quiet[1:]], drop_bursty_neurons=True)
    for words, moves in SETTINGS.items():
        result = quietly(lambda: nmi.mi(x, pairwise=True, window_size=0.5, estimator=KSG, training=training(moves), **QUIET))
        print(f"   {words}:", result if isinstance(result, str) else ' '.join(
            f"({i}, {j})" for i, j in result.dataframe[['channel_x', 'channel_y']].to_numpy().tolist()))


def part_7():
    print('7. Three neurons. The neurons 0 and 1 never fire in one window.')
    rng = np.random.default_rng(6)
    x = nmi.Spikes([np.sort(rng.uniform(0, 140, 400)), np.sort(rng.uniform(150, 290, 400)), np.sort(rng.uniform(0, 290, 900))])
    for words, moves in SETTINGS.items():
        print(f"   {words}:", of(quietly(lambda: nmi.mi(x, pairwise=True, window_size=0.5, estimator=KSG,
                                                        training=training(moves), **QUIET))))


def part_8():
    print('8. The line of the log about the dropped windows of the pair (a, b) in the recording of a, b and c')
    lines, handler = [], logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    nmi.logger.addHandler(handler)
    # The handler of the library writes to the terminal. Its output is no part of this script.
    streams = [h for h in nmi.logger.handlers if h is not handler]
    for stream in streams:
        nmi.logger.removeHandler(stream)
    for words, moves in SETTINGS.items():
        lines.clear()
        quietly(lambda: nmi.mi(nmi.Spikes(list(three_trains())), pairwise=[(0, 1)], window_size=0.5, estimator=KSG,
                               training=training(moves), verbose=True, **QUIET))
        print(f"   {words}:", [' '.join(line.split()[:7]) for line in lines if 'windows were dropped' in line])
    nmi.logger.removeHandler(handler)
    for stream in streams:
        nmi.logger.addHandler(stream)


if __name__ == '__main__':
    nmi.logger.setLevel('ERROR')
    for part in (part_1, part_2, part_3, part_4, part_5, part_6, part_7, part_8):
        part()
