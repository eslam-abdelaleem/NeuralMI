"""What a call says about its signals and its settings when its estimator trains no network (the step F-95).

The script has four parts. The first part measures the three estimates that no network gives (KSG with its default, KSG
with ``gaussianize=False`` and the Gaussian estimator) on one pair of signals whose first signal gets one property after
another. The estimate shows which property a call has to warn about. The second part prints what a call with each of
them says about the same signals and how many of its sentences describe an encoder or a network. The third part sets one
threshold at a time in calls that do not read it. The fourth part runs three grids whose message or refusal the step
changes. It runs for about 10 seconds on 12 cores.

    python plan/part2/established/audit_before_release_probes/what_a_call_without_a_network_says.py

OUTPUT_BEFORE (commit d60ccb1, before the step F-95)
1. The estimate in bits, the mean over five seeds of 2000 rows
   property of X                                           KSG   KSG, gaussianize=False                 Gaussian
   as it is                                             0.9221                   0.9255                   0.9104
   one channel times 1e5                                0.9221                   0.9255                   0.9104
   every channel times 1e4                              0.9221                   0.9255                   0.9104
   a mean of 100                                        0.9221                   0.9256                   0.9104
   an offset of 1e7                                     0.8312                   0.8623                   0.8524
   heavy tails                                          0.9222                   0.7456                   0.1844
   92% zeros                                            0.1082                   0.1000                   0.0797
   three channels of noise at 1e-3                      0.8177                   0.8175                   0.9116
2. What a call says. The number counts the sentences that describe an encoder or a network
   as it is, KSG: 3
   as it is, KSG, gaussianize=False: 3
   as it is, Gaussian: 3
   one channel times 1e5, KSG: 5
      The standard deviations of the channels of the signal `x` span a factor of 1.01e+05, more than Preprocessing(warn_scale_spread_above=10).
   one channel times 1e5, KSG, gaussianize=False: 5
      The standard deviations of the channels of the signal `x` span a factor of 1.01e+05, more than Preprocessing(warn_scale_spread_above=10).
   one channel times 1e5, Gaussian: 5
      The standard deviations of the channels of the signal `x` span a factor of 1.01e+05, more than Preprocessing(warn_scale_spread_above=10).
   every channel times 1e4, KSG: 3
   every channel times 1e4, KSG, gaussianize=False: 3
   every channel times 1e4, Gaussian: 3
   a mean of 100, KSG: 3
   a mean of 100, KSG, gaussianize=False: 3
   a mean of 100, Gaussian: 3
   an offset of 1e7, KSG: 3
      Channels [0, 1] of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero.
      KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's.
   an offset of 1e7, KSG, gaussianize=False: 3
      Channels [0, 1] of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero.
      KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's.
   an offset of 1e7, Gaussian: 3
      Channels [0, 1] of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero.
   heavy tails, KSG: 3
      Channels [0, 1] of the signal `x` have heavy tails.
   heavy tails, KSG, gaussianize=False: 3
      Channels [0, 1] of the signal `x` have heavy tails.
   heavy tails, Gaussian: 3
      Channels [0, 1] of the signal `x` have heavy tails.
   92% zeros, KSG: 4
      In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeated value, as in padded or sparse
      KSG assumes continuous values, and 92% of X's values in column 0 tie with another row's.
   92% zeros, KSG, gaussianize=False: 4
      In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeated value, as in padded or sparse
      KSG assumes continuous values, and 92% of X's values in column 0 tie with another row's.
   92% zeros, Gaussian: 4
      In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeated value, as in padded or sparse
   three channels of noise at 1e-3, KSG: 5
      The standard deviations of the channels of the signal `x` span a factor of 1.13e+03, more than Preprocessing(warn_scale_spread_above=10).
   three channels of noise at 1e-3, KSG, gaussianize=False: 5
      The standard deviations of the channels of the signal `x` span a factor of 1.13e+03, more than Preprocessing(warn_scale_spread_above=10).
   three channels of noise at 1e-3, Gaussian: 5
      The standard deviations of the channels of the signal `x` span a factor of 1.13e+03, more than Preprocessing(warn_scale_spread_above=10).
3. One setting that the call does not read
   warn_heavy_tail_above, KSG: not named
   warn_scale_spread_above, Gaussian: not named
   warn_scale_factor_above, Gaussian: not named
   warn_predictable_fraction_above, mi: not named
   warn_offset_above, spikes: not named
   warn_error_amplification_above, mi: not named
   warn_first_layer_parameters_above, concat: not named
4. Three grids
   transfer_entropy(stride=3) over use_random_window_offset: ValueError: sweep_grid varies 'use_random_window_offset', but nothing in this call reads Training(use_random_window_offset=...) (Estimator('gaussian') trains no network and estimates on every row). Every configuration would give the same result. Remove 'use_random_window_offset' from the grid.
   padded spike times over ['gaussian', 'ksg']: no warning
   padded spike times over ['ksg', 'gaussian']: no warning
   padded spike times over ['ksg'] beside the Gaussian estimator: a warning
   the gamma ladder of KSG: MI: the gamma ladder trains 55 networks.
   the gamma ladder of Gaussian: MI: the gamma ladder trains 55 networks.

OUTPUT_AFTER (after the step F-95)
1. The estimate in bits, the mean over five seeds of 2000 rows
   property of X                                           KSG   KSG, gaussianize=False                 Gaussian
   as it is                                             0.9221                   0.9255                   0.9104
   one channel times 1e5                                0.9221                   0.9255                   0.9104
   every channel times 1e4                              0.9221                   0.9255                   0.9104
   a mean of 100                                        0.9221                   0.9256                   0.9104
   an offset of 1e7                                     0.8312                   0.8623                   0.8524
   heavy tails                                          0.9222                   0.7456                   0.1844
   92% zeros                                            0.1082                   0.1000                   0.0797
   three channels of noise at 1e-3                      0.8177                   0.8175                   0.9116
2. What a call says. The number counts the sentences that describe an encoder or a network
   as it is, KSG: 0
   as it is, KSG, gaussianize=False: 0
   as it is, Gaussian: 0
   one channel times 1e5, KSG: 0
      The standard deviations of the channels of the signal `x` span a factor of 1.01e+05, more than Preprocessing(warn_scale_spread_above=10).
   one channel times 1e5, KSG, gaussianize=False: 0
      The standard deviations of the channels of the signal `x` span a factor of 1.01e+05, more than Preprocessing(warn_scale_spread_above=10).
   one channel times 1e5, Gaussian: 0
   every channel times 1e4, KSG: 0
   every channel times 1e4, KSG, gaussianize=False: 0
   every channel times 1e4, Gaussian: 0
   a mean of 100, KSG: 0
   a mean of 100, KSG, gaussianize=False: 0
   a mean of 100, Gaussian: 0
   an offset of 1e7, KSG: 0
      Channels [0, 1] of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero.
      KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's.
   an offset of 1e7, KSG, gaussianize=False: 0
      Channels [0, 1] of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero.
      KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's.
   an offset of 1e7, Gaussian: 0
      Channels [0, 1] of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero.
   heavy tails, KSG: 0
   heavy tails, KSG, gaussianize=False: 0
      Channels [0, 1] of the signal `x` have heavy tails.
   heavy tails, Gaussian: 0
      Channels [0, 1] of the signal `x` have heavy tails.
   92% zeros, KSG: 0
      KSG assumes continuous values, and 92% of X's values in column 0 tie with another row's.
   92% zeros, KSG, gaussianize=False: 0
      KSG assumes continuous values, and 92% of X's values in column 0 tie with another row's.
   92% zeros, Gaussian: 0
   three channels of noise at 1e-3, KSG: 0
      The standard deviations of the channels of the signal `x` span a factor of 1.13e+03, more than Preprocessing(warn_scale_spread_above=10).
   three channels of noise at 1e-3, KSG, gaussianize=False: 0
      The standard deviations of the channels of the signal `x` span a factor of 1.13e+03, more than Preprocessing(warn_scale_spread_above=10).
   three channels of noise at 1e-3, Gaussian: 0
3. One setting that the call does not read
   warn_heavy_tail_above, KSG: named
      These settings have no effect in this call and are ignored: Preprocessing(warn_heavy_tail_above=...) (Estimator('ksg') reads each column through its ranks).
   warn_scale_spread_above, Gaussian: named
      These settings have no effect in this call and are ignored: Preprocessing(warn_scale_spread_above=...) (the value of Estimator('gaussian') does not depend on the scale of a channel).
   warn_scale_factor_above, Gaussian: named
      These settings have no effect in this call and are ignored: Preprocessing(warn_scale_factor_above=...) (a call that trains a network only).
   warn_predictable_fraction_above, mi: named
      These settings have no effect in this call and are ignored: Preprocessing(warn_predictable_fraction_above=...) (a rate quantity of a continuous signal only).
   warn_offset_above, spikes: named
      These settings have no effect in this call and are ignored: Preprocessing(warn_offset_above=...) (a continuous signal only).
   warn_error_amplification_above, mi: named
      These settings have no effect in this call and are ignored: Evaluation(warn_error_amplification_above=...) (a quantity of several terms only).
   warn_first_layer_parameters_above, concat: named
      These settings have no effect in this call and are ignored: Model(warn_first_layer_parameters_above=...) (Model(critic='concat') scores the raw pair with one MLP and builds no encoder).
4. Three grids
   transfer_entropy(stride=3) over use_random_window_offset: {True: 0.033, False: 0.0326} ['Only 132 rows reach the estimator, which is ', "'Only 132 rows reach the estimator, which is", 'Data check: 132 rows reach the estimator, an', 'Data check: 133 rows reach the estimator, an']
   padded spike times over ['gaussian', 'ksg']: a warning
   padded spike times over ['ksg', 'gaussian']: a warning
   padded spike times over ['ksg'] beside the Gaussian estimator: no warning
   the gamma ladder of KSG: MI: the gamma ladder makes 55 estimates without a network.
   the gamma ladder of Gaussian: MI: the gamma ladder makes 55 estimates without a network.
"""
import contextlib
import io
import logging
import re
import warnings

import numpy as np

import neural_mi as nmi

QUIET = dict(show_progress=False, seed=0)
READERS = {'KSG': nmi.Estimator('ksg'), 'KSG, gaussianize=False': nmi.Estimator('ksg', gaussianize=False),
           'Gaussian': nmi.Estimator('gaussian')}
SMALL = dict(model=nmi.Model(embedding_dim=2, hidden_dim=8, n_layers=1), training=nmi.Training(max_epochs=1))


def said(call):
    """The outcome of ``call()`` and its texts: ('W', text) for a warning and ('L', text) for a line of the log."""
    out, logger = io.StringIO(), logging.getLogger('neural_mi')
    handler, level = logging.StreamHandler(out), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter('always')
            try:
                outcome = call()
            except Exception as error:
                outcome = error
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return outcome, [('W', ' '.join(str(w.message).split())) for w in caught] + [('L', line) for line in out.getvalue().splitlines()]


def pair(n, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 1))
    return z + 0.5 * rng.normal(size=(n, 2)), z + 0.5 * rng.normal(size=(n, 1)), rng


PROPERTIES = {
    'as it is': lambda x, rng: x,
    'one channel times 1e5': lambda x, rng: x * [1.0, 1e5],
    'every channel times 1e4': lambda x, rng: x * 1e4,
    'a mean of 100': lambda x, rng: x + 100,
    'an offset of 1e7': lambda x, rng: x + 1e7,
    'heavy tails': lambda x, rng: np.sign(x) * np.abs(x) ** 5,
    '92% zeros': lambda x, rng: np.where(rng.random(x.shape) < 0.92, 0.0, x),
    'three channels of noise at 1e-3': lambda x, rng: np.c_[x, 1e-3 * rng.normal(size=(len(x), 3))],
}


def estimates():
    print('1. The estimate in bits, the mean over five seeds of 2000 rows')
    print(f"   {'property of X':34}" + ''.join(f'{name:>25}' for name in READERS))
    for name, change in PROPERTIES.items():
        values = []
        for estimator in READERS.values():
            total = 0.0
            for seed in range(5):
                x, y, rng = pair(2000, seed)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    total += nmi.mi(change(x, rng), y, estimator=estimator, **QUIET).estimate / 5
            values.append(total)
        print(f'   {name:34}' + ''.join(f'{value:25.4f}' for value in values))


DESCRIBES = re.compile(r'encoder|the networks?\b|inside the network|networks start')


def first(text):
    return re.split(r'(?<=[.;]) ', text)[0][:150]


def messages():
    print('2. What a call says. The number counts the sentences that describe an encoder or a network')
    x, y, rng = pair(600, 0)
    for name, change in PROPERTIES.items():
        for reader, estimator in READERS.items():
            _, texts = said(lambda: nmi.mi(change(x, np.random.default_rng(1)), y, estimator=estimator, **QUIET))
            count = sum(bool(DESCRIBES.search(s)) for _, t in texts for s in re.split(r'(?<=[.;]) ', t))
            warned = [first(t) for kind, t in texts if kind == 'W' and 'covariance is singular' not in t]
            print(f'   {name}, {reader}: {count}' + ''.join(f'\n      {t}' for t in warned))


def thresholds():
    print('3. One setting that the call does not read')
    x, y, _ = pair(600, 0)
    trains = [np.sort(np.random.default_rng(k).uniform(0, 100, 900)) for k in range(2)]
    spikes = nmi.Spikes(trains, bin_size=0.1), nmi.Spikes(trains[:1], bin_size=0.1)
    ksg, gaussian = READERS['KSG'], READERS['Gaussian']
    P, E, M = nmi.Preprocessing, nmi.Evaluation, nmi.Model
    calls = {
        'warn_heavy_tail_above, KSG': lambda: nmi.mi(x, y, estimator=ksg, preprocessing=P(warn_heavy_tail_above=3.0), **QUIET),
        'warn_scale_spread_above, Gaussian': lambda: nmi.mi(x, y, estimator=gaussian, preprocessing=P(warn_scale_spread_above=3.0), **QUIET),
        'warn_scale_factor_above, Gaussian': lambda: nmi.mi(x, y, estimator=gaussian, preprocessing=P(warn_scale_factor_above=3.0), **QUIET),
        'warn_predictable_fraction_above, mi': lambda: nmi.mi(x, y, preprocessing=P(warn_predictable_fraction_above=0.2), **SMALL, **QUIET),
        'warn_offset_above, spikes': lambda: nmi.mi(*spikes, window_size=0.5, preprocessing=P(warn_offset_above=10), **SMALL, **QUIET),
        'warn_error_amplification_above, mi': lambda: nmi.mi(x, y, evaluation=E(warn_error_amplification_above=3.0), **SMALL, **QUIET),
        'warn_first_layer_parameters_above, concat': lambda: nmi.mi(
            x, y, model=M(critic='concat', hidden_dim=8, n_layers=1, warn_first_layer_parameters_above=10),
            training=nmi.Training(max_epochs=1), **QUIET),
    }
    for name, call in calls.items():
        _, texts = said(call)
        named = [t for kind, t in texts if kind == 'W' and name.split(',')[0] in t]
        print(f"   {name}: {'named' if named else 'not named'}" + ''.join(f'\n      {t}' for t in named))


def grids():
    print('4. Three grids')
    x, y, _ = pair(400, 0)
    gaussian = READERS['Gaussian']
    outcome, texts = said(lambda: nmi.transfer_entropy(source=x, target=y, history_window=2, stride=3, estimator=gaussian,
                                                       sweep_grid={'use_random_window_offset': [True, False]}, **QUIET))
    print('   transfer_entropy(stride=3) over use_random_window_offset:', end=' ')
    if isinstance(outcome, Exception):
        print(f'{type(outcome).__name__}: {outcome}')
    else:
        print({bool(k): round(float(v), 4) for k, v in zip(outcome.dataframe['use_random_window_offset'], outcome.dataframe['estimate_mean'])},
              [t[:44] for _, t in texts if 'reach the estimator' in t])
    trains = [np.sort(np.random.default_rng(k).uniform(0, 100, 900)) for k in range(2)]
    for fixed, names in ((None, ['gaussian', 'ksg']), (None, ['ksg', 'gaussian']), (gaussian, ['ksg'])):
        settings = {} if fixed is None else {'estimator': fixed}
        _, texts = said(lambda: nmi.mi(nmi.Spikes(trains), nmi.Spikes(trains[:1]), window_size=0.5,
                                       sweep_grid={'estimator': names}, **settings, **QUIET))
        print(f"   padded spike times over {names}{'' if fixed is None else ' beside the Gaussian estimator'}:",
              'a warning' if any('padded to a common length' in t for _, t in texts) else 'no warning')
    for name in ('KSG', 'Gaussian'):
        _, texts = said(lambda: nmi.mi(x, y, estimator=READERS[name], rigorous=True, **QUIET))
        print(f'   the gamma ladder of {name}:', *[t for kind, t in texts if kind == 'L' and 'amma ladder' in t][:1])


if __name__ == '__main__':
    estimates()
    messages()
    thresholds()
    grids()
