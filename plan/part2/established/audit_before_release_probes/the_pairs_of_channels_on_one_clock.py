"""What a pair of channels reads (pairwise=True).

Every part but the parts 3 and 4 reads spike trains of 600 s in windows of 0.5 s. Train a fires once per second. Train b
repeats 80% of the spikes of a 10 ms later and has 0.3 spikes per second of its own. Train c fires 6 times per second
and shares nothing with a and b. Windows that move start one offset later at each epoch (the default). Windows that stay
have nmi.Training(use_random_window_offset=False).

Part 1 compares the pair (a, b) in the recording of a, b and c with windows that numpy cuts from the first spike of the
recording on. Numpy keeps the windows in which both a and b fired. The Gaussian estimator reads one count per window.
In part 2 the three trains have one common first spike and one common last spike. The windows of the recording are then
those of a and b alone. The part compares the pair (a, b) in the recording of a, b and c with the call on a and b, with
three trials of the permutation test. Part 3 has two neurons whose spike times share information and a third neuron that
fires 8 times per second. KSG reads the spike times in windows of 1 s. Part 4 has three channels of labels with 2, 3 and
5 categories that share nothing, under encoding_method='probability' and KSG. Part 5 gives the rows of the three pairs
at two window sizes under equalize_rows=True. Part 6 lists the pairs of a recording of four neurons, of which
nmi.Spikes(drop_bursty_neurons=True) leaves out neuron 1. In part 7 the neurons 0 and 1 never fire in the same window.
Part 8 prints what the call of part 1 says about its windows.

Run it from the root of the repository:
    python plan/part2/established/audit_before_release_probes/the_pairs_of_channels_on_one_clock.py

OUTPUT BEFORE THE STEP F-111
1. The pair (a, b) and the windows that numpy cuts
  windows that move: the pair 400 of 1197 windows 0.4284 bits | numpy 399 of 1197 windows 0.4627 bits
  windows that stay: the pair 1173 of 1198 windows 0.5911 bits | numpy 400 of 1198 windows 0.4632 bits
2. Trains with one common first and last spike
  one count per window, windows that move: the pair 411 of 1199 windows 0.3365 bits, trials 0.0004 0.0051 0.0032 | the call on a and b 411 of 1199 windows 0.3365 bits, trials 0.0017 0.0006 0.0001
  one count per window, windows that stay: the pair 1175 of 1200 windows 0.5951 bits, trials 0.0011 0.0006 0.0014 | the call on a and b 411 of 1200 windows 0.3365 bits, trials 0.0027 0.0015 0.0009
  spike times, windows that move: the pair 411 of 1199 windows 0.5163 bits, trials 0.0000 0.1023 0.0559 | the call on a and b 411 of 1199 windows 0.5163 bits, trials 0.0000 0.0000 0.0000
  spike times, windows that stay: the pair 1175 of 1200 windows 0.0847 bits, trials 0.0000 0.0000 0.0000 | the call on a and b 411 of 1200 windows 0.5163 bits, trials 0.0000 0.0000 0.0000
3. A third neuron that fires often
  windows that move, the mean of 5 recordings: the pair in the recording of the two neurons 0.208 bits | in the recording with the third neuron 0.208 bits
  windows that stay, the mean of 5 recordings: the pair in the recording of the two neurons 0.190 bits | in the recording with the third neuron 0.135 bits
4. Labels with 2, 3 and 5 categories
  windows that move: the pairs -0.0232, 0.0456, -0.0401 | the calls on two channels -0.0232, 0.0456, -0.0401
  windows that stay: the pairs -0.0898, -0.0720, 0.0138 | the calls on two channels 0.0531, -0.0234, -0.0958
5. The rows under equalize_rows=True
  windows that move: [192, 219, 237, 352, 385, 409]
  windows that stay: [599, 599, 599, 599, 599, 599]
6. The pairs beside a bursty neuron
  windows that move: (0, 1) (0, 2) (0, 3) (1, 2) (1, 3) (2, 3)
  windows that stay: (0, 1) (0, 2) (1, 2)
7. Two neurons that never fire in one window
  windows that move: InsufficientDataError: The estimate of channel_x=0, channel_y=1 cannot be made. The signals share no stretch of time. The latest of their starts is 300.072. The earliest of their ends is 197.608.
  windows that stay: 1163 of 1198 windows 0.0209 bits, 1163 of 1198 windows 0.0002 bits, 1163 of 1198 windows 0.0001 bits
8. What the call says
  windows that move: log: 25 of 1197 windows were dropped (2%). The signal `x` has no spike in 25 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  windows that stay: log: 25 of 1198 windows were dropped (2%). The signal `x` has no spike in 25 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
OUTPUT AFTER THE STEP F-111
1. The pair (a, b) and the windows that numpy cuts
  windows that move: the pair 399 of 1197 windows 0.4627 bits | numpy 399 of 1197 windows 0.4627 bits
  windows that stay: the pair 400 of 1198 windows 0.4632 bits | numpy 400 of 1198 windows 0.4632 bits
2. Trains with one common first and last spike
  one count per window, windows that move: the pair 411 of 1199 windows 0.3365 bits, trials 0.0017 0.0006 0.0001 | the call on a and b 411 of 1199 windows 0.3365 bits, trials 0.0017 0.0006 0.0001
  one count per window, windows that stay: the pair 411 of 1200 windows 0.3365 bits, trials 0.0027 0.0015 0.0009 | the call on a and b 411 of 1200 windows 0.3365 bits, trials 0.0027 0.0015 0.0009
  spike times, windows that move: the pair 411 of 1199 windows 0.5163 bits, trials 0.0000 0.0000 0.0000 | the call on a and b 411 of 1199 windows 0.5163 bits, trials 0.0000 0.0000 0.0000
  spike times, windows that stay: the pair 411 of 1200 windows 0.5163 bits, trials 0.0000 0.0000 0.0000 | the call on a and b 411 of 1200 windows 0.5163 bits, trials 0.0000 0.0000 0.0000
3. A third neuron that fires often
  windows that move, the mean of 5 recordings: the pair in the recording of the two neurons 0.208 bits | in the recording with the third neuron 0.208 bits
  windows that stay, the mean of 5 recordings: the pair in the recording of the two neurons 0.190 bits | in the recording with the third neuron 0.190 bits
4. Labels with 2, 3 and 5 categories
  windows that move: the pairs -0.0232, 0.0456, -0.0401 | the calls on two channels -0.0232, 0.0456, -0.0401
  windows that stay: the pairs 0.0531, -0.0234, -0.0958 | the calls on two channels 0.0531, -0.0234, -0.0958
5. The rows under equalize_rows=True
  windows that move: [356, 356, 356, 356, 356, 356]
  windows that stay: [357, 357, 357, 357, 357, 357]
6. The pairs beside a bursty neuron
  windows that move: (0, 2) (0, 3) (2, 3)
  windows that stay: (0, 2) (0, 3) (2, 3)
7. Two neurons that never fire in one window
  windows that move: InsufficientDataError: No window is left for the pair (0, 1). A pair of channels needs a window in which each of its spike trains has a spike. Neuron 0 of the signal `x` has no spike in 1055 of the 1197 windows. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Neuron 1 of the signal `x` has no spike in 923 of the 1197 windows. A list of pairs leaves out a pair without a window, as in pairwise=[(0, 2), (1, 2)].
  windows that stay: InsufficientDataError: No window is left for the pair (0, 1). A pair of channels needs a window in which each of its spike trains has a spike. Neuron 0 of the signal `x` has no spike in 1056 of the 1198 windows. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Neuron 1 of the signal `x` has no spike in 923 of the 1198 windows. A list of pairs leaves out a pair without a window, as in pairwise=[(0, 2), (1, 2)].
8. What the call says
  windows that move: warning: Each pair of channels keeps the windows in which each of its spike trains has a spike. The pair (0, 1) keeps the fewest, 399 of 1197 windows (33%). Neuron 0 of the signal `x` has no spike in 731 of the 1197 windows. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Neuron 1 of the signal `x` has no spike in 681 of the 1197 windows. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
  windows that stay: warning: Each pair of channels keeps the windows in which each of its spike trains has a spike. The pair (0, 1) keeps the fewest, 400 of 1198 windows (33%). Neuron 0 of the signal `x` has no spike in 731 of the 1198 windows. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Neuron 1 of the signal `x` has no spike in 681 of the 1198 windows. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
"""
import logging
import warnings

import numpy as np

import neural_mi as nmi

LENGTH, WINDOW = 600.0, 0.5
QUIET = dict(seed=0, show_progress=False)
GAUSSIAN, KSG = nmi.Estimator('gaussian'), nmi.Estimator('ksg')
SETTINGS = {'windows that move': True, 'windows that stay': False}


def three_trains():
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
        return f"{type(error).__name__}: {error}"


def training(moves):
    return nmi.Training(use_random_window_offset=moves)


def of(result):
    """The windows and the estimate of every row of the result."""
    if isinstance(result, str):
        return result
    return ', '.join(f"{row['n_windows_retained']} of {row['n_windows_built']} windows {row['estimate']:.4f} bits"
                     for row in result.repeats.to_dict('records'))


def counts(train, starts):
    return (np.searchsorted(train, starts + WINDOW) - np.searchsorted(train, starts)).astype(float)


def part_1():
    trains = three_trains()
    first, last = min(train[0] for train in trains), max(train[-1] for train in trains)
    record = nmi.Spikes(list(trains), bin_size=WINDOW)
    for name, moves in SETTINGS.items():
        pair = quietly(lambda: nmi.mi(record, pairwise=[(0, 1)], window_size=WINDOW, estimator=GAUSSIAN,
                                      training=training(moves), **QUIET))
        # A window that moves keeps one step free at the end of the recording.
        end = last - (WINDOW if moves else 0.0)
        starts = first + WINDOW * np.arange(int(np.ceil((end - first) / WINDOW)))
        x, y = counts(trains[0], starts), counts(trains[1], starts)
        both = (x > 0) & (y > 0)
        alone = quietly(lambda: nmi.mi(x[both, None], y[both, None], estimator=GAUSSIAN, **QUIET))
        print(f"  {name}: the pair {of(pair)} | numpy {both.sum()} of {len(starts)} windows {alone.estimate:.4f} bits")


def part_2():
    a, b, c = ([*np.r_[0.0, train[train > 0], LENGTH]] for train in three_trains())
    test = nmi.Permutation(n_permutations=3, warn_permutations_below=1)
    for reads, estimator in (({'bin_size': WINDOW}, GAUSSIAN), ({}, KSG)):
        for name, moves in SETTINGS.items():
            settings = dict(window_size=WINDOW, estimator=estimator, training=training(moves), permutation=test,
                            **QUIET)
            pair = quietly(lambda: nmi.mi(nmi.Spikes([a, b, c], **reads), pairwise=[(0, 1)], **settings))
            alone = quietly(lambda: nmi.mi(nmi.Spikes([a], **reads), nmi.Spikes([b], **reads), **settings))
            trials = [' '.join(f'{value:.4f}' for value in values) for values in (
                pair.details[0]['null_distribution'][(0, 1)], alone.details[0]['null_distribution'])]
            print(f"  {'one count per window' if reads else 'spike times'}, {name}: the pair {of(pair)}, trials "
                  f"{trials[0]} | the call on a and b {of(alone)}, trials {trials[1]}")


def part_3():
    for name, moves in SETTINGS.items():
        values = {'the pair in the recording of the two neurons': [], 'in the recording with the third neuron': []}
        for seed in range(5):
            x, y, _ = nmi.generators.generate_spike_pair(n_windows=1500, window_size=1.0, coding='timing', seed=seed)
            third = np.sort(np.random.default_rng(100 + seed).uniform(0, 1500, 12000))
            for key, trains in zip(values, ([x[0], y[0]], [x[0], y[0], third])):
                result = quietly(lambda: nmi.mi(nmi.Spikes(trains, duration=1500.0), pairwise=[(0, 1)],
                                                window_size=1.0, estimator=KSG, training=training(moves), **QUIET))
                values[key].append(result.dataframe['estimate_mean'][0])
        print(f"  {name}, the mean of 5 recordings: "
              + ' | '.join(f'{key} {np.mean(each):.3f} bits' for key, each in values.items()))


def part_4():
    labels = np.stack([np.random.default_rng(k).integers(0, n, 1000) for k, n in enumerate((2, 3, 5))], axis=1)
    signal = lambda *channels: nmi.Categorical(labels[:, channels], encoding_method='probability')
    for name, moves in SETTINGS.items():
        settings = dict(window_size=4.0, estimator=KSG, training=training(moves), **QUIET)
        pairs = quietly(lambda: nmi.mi(signal(0, 1, 2), pairwise=True, **settings))
        alone = [quietly(lambda: nmi.mi(signal(i), signal(j), **settings)) for i, j in ((0, 1), (0, 2), (1, 2))]
        print(f"  {name}: the pairs {', '.join(f'{value:.4f}' for value in pairs.dataframe.estimate_raw_mean)} | the "
              f"calls on two channels {', '.join(f'{one.dataframe.estimate_raw_mean[0]:.4f}' for one in alone)}")


def part_5():
    for name, moves in SETTINGS.items():
        result = quietly(lambda: nmi.mi(nmi.Spikes(list(three_trains()), bin_size=WINDOW), pairwise=True,
                                        window_size=[0.5, 1.0], equalize_rows=True, estimator=GAUSSIAN,
                                        training=training(moves), **QUIET))
        print(f"  {name}: {result.repeats['test_eval_rows'].tolist()}")


def part_6():
    a, b, c = three_trains()
    burst = np.sort(np.concatenate([a[:200], 300 + 0.2 * np.random.default_rng(1).random(300)]))
    for name, moves in SETTINGS.items():
        result = quietly(lambda: nmi.mi(nmi.Spikes([a, burst, b, c], drop_bursty_neurons=True), pairwise=True,
                                        window_size=WINDOW, estimator=KSG, training=training(moves), **QUIET))
        print(f"  {name}: " + (result if isinstance(result, str) else ' '.join(
            f"({row.channel_x}, {row.channel_y})" for row in result.dataframe.itertuples())))


def part_7():
    a, b, c = three_trains()
    record = nmi.Spikes([a[a < 200], b[b > 300], c], bin_size=WINDOW)
    for name, moves in SETTINGS.items():
        print(f"  {name}: " + of(quietly(lambda: nmi.mi(record, pairwise=True, window_size=WINDOW, estimator=GAUSSIAN,
                                                        training=training(moves), **QUIET))))


def part_8():
    lines, handler, logger = [], logging.Handler(), logging.getLogger('neural_mi')
    handler.emit = lambda record: lines.append(record.getMessage())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    for name, moves in SETTINGS.items():
        lines.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.mi(nmi.Spikes(list(three_trains()), bin_size=WINDOW), pairwise=True, window_size=WINDOW,
                   estimator=GAUSSIAN, training=training(moves), **QUIET)
        said = [f'log: {line}' for line in lines] + [f'warning: {warning.message}' for warning in caught]
        for text in said:
            if any(part in text for part in ('were dropped', 'Each pair of channels keeps', 'the estimator, of which')):
                print(f"  {name}: {text}")


if __name__ == '__main__':
    logging.getLogger('neural_mi').handlers = [logging.NullHandler()]
    for number, title in enumerate(('The pair (a, b) and the windows that numpy cuts',
                                    'Trains with one common first and last spike', 'A third neuron that fires often',
                                    'Labels with 2, 3 and 5 categories', 'The rows under equalize_rows=True',
                                    'The pairs beside a bursty neuron', 'Two neurons that never fire in one window',
                                    'What the call says'), 1):
        print(f'{number}. {title}')
        globals()[f'part_{number}']()
