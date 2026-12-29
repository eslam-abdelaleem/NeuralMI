"""The points that the review of 14 Dec 2026 found, each as a call (plan/part2/6_audit_fixes.md, the part "After the
review of 14 Dec 2026").

The implementing session made 53 commits on 14 Dec 2026, from the steps F-51 to F-53 to the batch `rules`. The audit
checked them on the same day. Each line of this script starts with the step that has the point and prints what the
call returns today. Most calls use create_dataset, the Gaussian estimator or KSG, so nothing is trained. The two lines
of F-56 read the log of a call with one epoch. Thirteen lines of F-57, four of F-59, three of F-62 and two of F-63 train
a small network for a few epochs or stop before they do. F-58 writes six small scripts into a temporary folder and runs each with two
workers. F-60 runs one call in a process of its own and stops it after 30 seconds. F-64 has a script of its own,
a_window_on_stamps_that_drift.py.

Run it with

    python plan/part2/established/review_of_14_dec_reproductions.py 2>/dev/null

It takes about 80 seconds. A step runs alone with its number, as in `... 54 57`.

Output on 12369ec (15 Dec 2026):

F-54 | mi(x as an array, y, permutation=Permutation(n_permutations=19, shuffle_method='circular')) | estimate 2.4872, mean of the 19 null values 0.0109
F-54 | mi(the same rows as a list, x.tolist(), y, permutation=Permutation(n_permutations=19, shuffle_method='circular')) | estimate 2.4872, mean of the 19 null values 0.3699
F-54 | mi(x as an array, y, permutation=Permutation(n_permutations=19, shuffle_method='block')) | estimate 2.4872, mean of the 19 null values 0.0109
F-54 | mi(the same rows as a list, x.tolist(), y, permutation=Permutation(n_permutations=19, shuffle_method='block')) | estimate 2.4872, mean of the 19 null values 0.1295
F-55 | mi(X, Y, window_size=0.01, lag=[0, 0.03]) | repeats['row_lags'] = [{'x': 0.0, 'y': 0.0}, {'x': 0.0, 'y': 0.03}], settings['row_lags'] = {'x': 0.0, 'y': 0.0}
F-55 | conditional_mi(X, Y, given=W, window_size=0.01, lag=0.03) | repeats['row_lags'] = no column, settings['row_lags'] = {'x': 0.0, 'given': 0.03, 'y': 0.03}
F-55 | conditional_mi(X, Y, given=W, window_size=0.01, lag=[0, 0.03]) | repeats['row_lags'] = no column, settings['row_lags'] = {'x': 0.0, 'given': 0.0, 'y': 0.0}
F-55 | transfer_entropy(source=X, target=Y, history_window=1, lag=2) | repeats['row_lags'] = no column, settings['row_lags'] = no key
F-55 | transfer_entropy(source=X, target=Y, history_window=1, lag=[1, 2]) | repeats['row_lags'] = no column, settings['row_lags'] = no key
F-55 | mi(a, b, window_size=[4, 2]) | settings: row_span = 4.0, row_step = 4.0, repeats: row_span = [4.0, 2.0], row_step = [4.0, 2.0]
F-55 | mi(a, b, window_size=4, step_size=[4, 1, 2]) | settings: row_span = 4.0, row_step = 4.0, repeats: row_span = [4.0, 4.0, 4.0], row_step = [4.0, 1.0, 2.0]
F-55 | mi(a, b, warn_networks_above=50) | settings['warn_networks_above'] = 100
F-56 | mi(X at 100 Hz, Y at 20 Hz, window_size=0.05) | The windows of the training rows move at each epoch by one of 5 offsets, the whole multiples of 0.01 inside one step of 0.05. Every signal moves by a whole number of its periods, so the rows stay paired. Training(us
F-56 | mi(Y at 20 Hz, X at 100 Hz, window_size=0.05) | No time inside one step of 0.05 but 0 is a whole number of the periods of every signal that the call reads by its samples, so the rows do not move. An interpolation reads a signal at any time, as in nmi.Continuous(d
F-57 | the 11 thresholds without an upper bound at float('inf'), as in mi(x, y, preprocessing=Preprocessing(warn_scale_factor_above=float('inf'))) | 11 stop, 0 run | ValueError: nmi.Continuous(warn_period_deviation_above=...) of `x` must be a finite number of at least 0.0. It is inf.
F-57 | the 11 thresholds without an upper bound at 1e300, as in mi(x, y, preprocessing=Preprocessing(warn_scale_factor_above=1e300)) | 0 stop, 11 run
F-57 | mi(x, y, estimator=Estimator('smile', clip=float('inf')), training=Training(max_epochs=1)) | ValueError: nmi.Estimator('smile', clip=...) must be a finite number of at least 0.0 or 'none'. It is inf.
F-57 | mi(x, y, estimator=Estimator('smile', clip='none'), training=Training(max_epochs=1)) | runs
F-57 | mi(x, y, n_workers=None) | TypeError: '>' not supported between instances of 'NoneType' and 'int'
F-57 | mi(x, y, n_repeats=None) | TypeError: '>' not supported between instances of 'NoneType' and 'int'
F-57 | mi(x, y, warn_networks_above=None) | runs
F-57 | extract_embeddings(path, x, y, model=Model(critic='Separable')) | KeyError: 'Separable'
F-57 | mi(x, y, model=Model(critic='Separable')) | ValueError: nmi.Model(critic=...) must be one of 'separable', 'hybrid' or 'concat'. It is 'Separable'. Did you mean 'sep
F-57 | extract_embeddings(path, x, y, model=Model(encoder='MLP')) | ValueError: nmi.Model(encoder=...) must be an encoder of the library ('mlp', 'cnn', 'cnn2d', 'gru', 'lstm', 'tcn', 'tran
F-57 | mi(x, y, model=Model(encoder='MLP')) | ValueError: nmi.Model(encoder=...) must be an encoder of the library ('mlp', 'cnn', 'cnn2d', 'gru', 'lstm', 'tcn', 'tran
F-57 | extract_embeddings(path, x, y, model=Model(embedding_dim=-3)) | RuntimeError: Trying to create tensor with negative dimension -3: [-3, 8]
F-57 | mi(x, y, model=Model(embedding_dim=-3)) | ValueError: nmi.Model(embedding_dim=...) must be a whole number of at least 1. It is -3.
F-57 | extract_embeddings(path, x, y, model=Model(n_layers=0.5)) | TypeError: can't multiply sequence by non-int of type 'float'
F-57 | mi(x, y, model=Model(n_layers=0.5)) | TypeError: nmi.Model(n_layers=...) must be a whole number of at least 0. It is 0.5.
F-57 | mi(x with one value of 1e300, y), the default estimator and one epoch | runs, estimate nan, warnings about constant channels: 1
F-57 | mi(x with one value of 1e300, y), Estimator('gaussian') | runs, estimate nan, warnings about constant channels: 1
F-57 | mi(x, y, training=Training(max_epochs=1, augmentation_params={'gaussian_noise': {'std': 'a'}})) | TypeError: only integer tensors of a single element can be converted to an index
F-58 | a script with if __name__ == '__main__': and n_workers=2 | runs, 2 repeats
F-58 | a script with the guard calls main() and n_workers=2 | runs, 2 repeats
F-58 | a script with if __name__ == '__main__' and not sys.flags.interactive: and n_workers=2 | RuntimeError: n_workers=2 starts workers that import the script script_2.py again. Line 11 of the script calls the libra
F-58 | a script with the guard inside try: and n_workers=2 | RuntimeError: n_workers=2 starts workers that import the script script_3.py again. Line 12 of the script calls the libra
F-58 | a script with if __name__ != '__main__': pass, else: the call and n_workers=2 | RuntimeError: n_workers=2 starts workers that import the script script_4.py again. Line 13 of the script calls the libra
F-58 | a script with no guard and n_workers=2 | RuntimeError: n_workers=2 starts workers that import the script script_5.py again. Line 10 of the script calls the libra
F-59 | mi(a, b, estimator=Estimator('ksg', n_neighbors=3), sweep_grid={'n_neighbors': [5, 7]}) | runs, the rows have n_neighbors = [5, 7], warnings and lines of the log that name n_neighbors: 0
F-59 | mi(a, b, model=Model(hidden_dim=8), sweep_grid={'hidden_dim': [16, 32]}, training=Training(max_epochs=1)) | runs, the rows have hidden_dim = [16, 32], warnings and lines of the log that name hidden_dim: 0
F-59 | mi(a, b, window_size=2, sweep_grid={'window_size': [2, 4]}) | ValueError: window_size is written twice: as an argument and in sweep_grid. Write it once.
F-59 | mi(a, b, lag=1, sweep_grid={'lag': [0, 1]}) | ValueError: lag=[...] and sweep_grid={'lag': [...]} ask for the same thing. Give the lags once.
F-59 | mi(z, pairwise=[(0, 1), (1, 0), (0, 1)]) | 2 rows with n_repeats = [2, 1], warnings about a value that is written twice: 0
F-59 | mi(a, b, lag=[0, 0]) | 2 rows with n_repeats = [1, 1], warnings about a value that is written twice: 1
F-59 | mi(x, y, split=Split(split_gap_fraction=0.5)) on 600 rows, 60 of them held out | The gaps of the blocked split leave out 60 of the 600 rows, 6 on each side of every held-out block. The network trains on 480 rows. | warnings that name the gap: 0
F-59 | mi(x, y, split=Split(split_gap_fraction=2.5)) on 600 rows, 60 of them held out | The gaps of the blocked split leave out 255 of the 600 rows, 30 on each side of every held-out block. The network trains on 285 rows. | warnings that name the gap: 0
F-59 | mi(x, y, split=Split(split_gap_fraction=5)) on 600 rows, 60 of them held out | The gaps of the blocked split leave out 458 of the 600 rows, 60 on each side of every held-out block. The network trains on 82 rows. | warnings that name the gap: 0
F-60 | mi(x, x, window_size=5200, step_size=5000, model=Model(encoder='transformer', hidden_dim=16, embedding_dim=8), training=Training(max_epochs=1), device='cpu') | returns in 4 s, 4 windows and Training(batch_size=128)
F-60 | mi(x, x, window_size=5200, step_size=5000, model=Model(encoder='transformer', hidden_dim=16, embedding_dim=8), training=Training(max_epochs=1)) | does not return in 30 s
F-61 | the table of the analyses | neural_mi/analysis/modes.py holds ['Mode', 'MODES']
F-61 | conditional_transfer_entropy(source=x, target=y, given=w, history_window=0) | ValueError: transfer_entropy(history_window=...) must be a whole number of at least 1. It is 0. transfer_entropy
F-61 | transfer_entropy(source=x, target=y, history_window=0) | ValueError: transfer_entropy(history_window=...) must be a whole number of at least 1. It is 0. transfer_entropy
F-61 | the size argument of the generators | T: ['generate_shared_latent_gaussian'], n_samples: 5 generators
F-62 | the example of reference/USING.md, LatentGaussian.shared(dims={'x': 8, 'y': 8, 'w': 8}, d=2, phi=0.9) | TypeError: LatentGaussian.shared() got an unexpected keyword argument 'd'
F-62 | mi(x, y, estimator='smile'), the form that a warning of the library names | TypeError: mi() takes `estimator` as nmi.Estimator(...). Write estimator=nmi.Estimator('smile').
F-62 | mi(x, y, sweep_grid={'band_within_se': [1.0, 2.0]}), a setting of nmi.Evaluation | runs, 2 rows
F-62 | mi(x, y, sweep_grid={'encoder': ['foo']}) | the refusal names sweep_grid: False | ValueError: nmi.Model(encoder=...) must be an encoder of the l
F-62 | mi(x, y, sweep_grid={'critic': ['foo']}) | the refusal names sweep_grid: True | ValueError: nmi.Model(critic=...) in sweep_grid must be one of
F-62 | mi(x, y, estimator=Estimator('ksg')) on independent signals | estimate 0.0000, estimate_raw -0.0155, n_zero_repeats 0
F-62 | the default split of 250 rows, Split(split_gap_fraction=0.5) | 5 blocks of 5 rows, a gap of 2 rows, 40% of a block
F-62 | the default split of 350 rows, Split(split_gap_fraction=0.5) | 5 blocks of 7 rows, a gap of 4 rows, 57% of a block
F-62 | the default split of 450 rows, Split(split_gap_fraction=0.5) | 5 blocks of 9 rows, a gap of 4 rows, 44% of a block
F-62 | the default split of 800 rows, Split(split_gap_fraction=0.5) | 5 blocks of 16 rows, a gap of 8 rows, 50% of a block
F-62 | the names that a module of neural_mi imports and that no line of the package uses | 9: ['estimate.py: spike_population_extent', 'estimate.py: resolve_stream', 'estimate.py: samples_in', 'estimate.py: resolve_step_size', 'estimate.py: safe_n_windows', 'plan.py: setting_place', 'engine.py: estimate', 'engine.py: BASE_PARAMS_SCHEMA', 'plot.py: Line2D']
F-63 | plot_sweep_curve(table, 'embedding_dim', show=False) | draws the figure
F-63 | plot_sweep_curve(table, 'embedding_dim', true_value=2, show=False) | AttributeError: Line2D.set() got an unexpected keyword argument 'true_value'
F-63 | plot_sweep_curve(table, 'embedding_dim', estimated_values=2, show=False) | AttributeError: Line2D.set() got an unexpected keyword argument 'estimated_values'
F-63 | Results().keys() | returns []
F-63 | Results().plot() | KeyError: None
F-63 | mi(x, y, evaluation=Evaluation(custom_smoothing_fn=a lambda)).save(path) | save: AttributeError: Can't get local object 'f63.<locals>.<lambda>' | the file has 0 bytes | load in a new process: EOFError: Ran out of input
F-63 | mi(x, y, evaluation=Evaluation(custom_smoothing_fn=the function smooth of the script)).save(path) | save: writes the file | the file has 6047 bytes | load in a new process: AttributeError: Can't get attribute 'smooth' on <module '__main__' (<class '_frozen_importlib.B
F-65 | mi(Continuous(x, timestamps=t at 100 Hz), Continuous(y, the same), window_size=0.1, lag=...) | a window of 0.1 holds 10 samples | lag=0.03 gives 18.03 bits with 0 warning(s), 0 of the messages name sample_rate | lag=0.06 gives 12.56 bits with 0 warning(s), 0 of the messages name sample_rate
F-65 | mi(Continuous(x, timestamps=t at 100 Hz, sample_rate=100), Continuous(y, the same), window_size=0.1, lag=...) | the period of the rate differs from the period of the time stamps by 0.0% | a window of 0.1 holds 10 samples | lag=0.03 gives 18.03 bits with 0 warning(s), 0 of the messages name sample_rate | lag=0.06 gives 12.56 bits with 0 warning(s), 0 of the messages name sample_rate
F-65 | mi(Continuous(x, timestamps=t at 100 Hz, sample_rate=100.5), Continuous(y, the same), window_size=0.1, lag=...) | the period of the rate differs from the period of the time stamps by 0.5% | a window of 0.1 holds 11 samples | lag=0.03 gives 19.88 bits with 2 warning(s), 0 of the messages name sample_rate | lag=0.06 gives 14.45 bits with 2 warning(s), 0 of the messages name sample_rate
F-65 | mi(Continuous(x, timestamps=t at 100 Hz, sample_rate=101), Continuous(y, the same), window_size=0.1, lag=...) | the period of the rate differs from the period of the time stamps by 1.0% | a window of 0.1 holds 11 samples | lag=0.03 gives 19.88 bits with 2 warning(s), 0 of the messages name sample_rate | lag=0.06 gives 14.45 bits with 2 warning(s), 0 of the messages name sample_rate
F-65 | mi(Continuous(x, timestamps=t at 100 Hz, sample_rate=105), Continuous(y, the same), window_size=0.1, lag=...) | the period of the rate differs from the period of the time stamps by 4.8% | a window of 0.1 holds 11 samples | lag=0.03 gives 19.88 bits with 2 warning(s), 0 of the messages name sample_rate | lag=0.06 gives 14.45 bits with 2 warning(s), 0 of the messages name sample_rate
F-65 | mi(Continuous(x, timestamps=t at 100 Hz, sample_rate=50), Continuous(y, the same), window_size=0.1, lag=...) | the period of the rate differs from the period of the time stamps by 100.0% | a window of 0.1 holds 5 samples | lag=0.03 gives 5.36 bits with 1 warning(s), 0 of the messages name sample_rate | lag=0.06 gives 8.96 bits with 0 warning(s), 0 of the messages name sample_rate
F-65 | mi(Continuous(x, timestamps=t at 100 Hz, sample_rate=200), Continuous(y, the same), window_size=0.1, lag=...) | the period of the rate differs from the period of the time stamps by 50.0% | ValueError: No window is left. 398 of 398 windows were dropped (100%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 398 of them. The sample period of the signal `x` comes from nmi.Continuous(sample_rate=200) and is 0.005. Most such pauses are 2 periods long. The long
F-65 | time stamps at 100 Hz, each stamp off by about 2 % of a period, beside sample_rate=100 | the period of the rate differs from the period of the time stamps by 0.000%
F-65 | time stamps at 100 Hz, each stamp off by about 10 % of a period, beside sample_rate=100 | the period of the rate differs from the period of the time stamps by 0.040%
F-65 | time stamps at 100 Hz, each interval 10 ms with a noise of 2 %, beside sample_rate=100 | the period of the rate differs from the period of the time stamps by 0.007%
F-65 | time stamps at 100 Hz, a rate that falls by 0.2 % over the recording, beside sample_rate=100 | the period of the rate differs from the period of the time stamps by 0.100%
F-65 | time stamps at 100 Hz, every 50th sample missing, beside sample_rate=100 | the period of the rate differs from the period of the time stamps by 0.000%
F-65 | labels at random times, Categorical(labels, timestamps=events, reading_method='timestamps'), window_size=0.5 | runs, a window has 3 slots for its labels
F-65 | labels at random times, Categorical(labels, timestamps=events, reading_method='timestamps', sample_rate=10), window_size=0.5 | runs, a window has 5 slots for its labels
F-65 | labels at random times, Categorical(labels, timestamps=events, reading_method='timestamps', sample_rate=3), window_size=0.5 | runs, a window has 2 slots for its labels
"""
import inspect
import logging
import os
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

import neural_mi as nmi

QUIET = dict(show_progress=False, verbose=False, seed=0)
GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), **QUIET)


def show(step, call, outcome):
    print(f"F-{step} | {call} | {outcome}", flush=True)


def said(call, level=logging.INFO):
    """The result of a call, or the text of its refusal, with the lines of its log and its warnings."""
    lines = []

    class Lines(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler, logger = Lines(level=level), logging.getLogger('neural_mi')
    before = logger.level
    logger.addHandler(handler)
    logger.setLevel(level)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            out = call()
        except Exception as error:                                            # a refusal is an outcome
            out = f"{type(error).__name__}: {' '.join(str(error).split())}"
    logger.removeHandler(handler)
    logger.setLevel(before)
    return out, lines, [' '.join(str(w.message).split()) for w in caught]


def pair():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2))
    return x, x + 0.5 * rng.standard_normal((300, 2))


def f54():
    """A permutation test on rows that are given as a list."""
    x, y = pair()
    for method in ('circular', 'block'):
        for name, data in (("x as an array", x), ("the same rows as a list, x.tolist()", x.tolist())):
            out, _, _ = said(lambda: nmi.mi(data, y, permutation=nmi.Permutation(n_permutations=19, shuffle_method=method), **GAUSSIAN))
            null = np.asarray(out.details[int(out.dataframe['config_id'].iloc[0])]['null_distribution'], dtype=float)
            show(54, f"mi({name}, y, permutation=Permutation(n_permutations=19, shuffle_method='{method}'))",
                 f"estimate {float(out.dataframe['estimate_mean'].iloc[0]):.4f}, mean of the {len(null)} null values {np.nanmean(null):.4f}")


def f55():
    """The record of a result: the lag that each signal read, the step and the span of a row, and a threshold."""
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.standard_normal((n, 1))
    X, Y, W = (nmi.Continuous(v, sample_rate=100) for v in (x, np.roll(x, 3, axis=0), rng.standard_normal((n, 1))))
    calls = (("mi(X, Y, window_size=0.01, lag=[0, 0.03])", lambda: nmi.mi(X, Y, window_size=0.01, lag=[0, 0.03], **GAUSSIAN)),
             ("conditional_mi(X, Y, given=W, window_size=0.01, lag=0.03)", lambda: nmi.conditional_mi(X, Y, given=W, window_size=0.01, lag=0.03, **GAUSSIAN)),
             ("conditional_mi(X, Y, given=W, window_size=0.01, lag=[0, 0.03])", lambda: nmi.conditional_mi(X, Y, given=W, window_size=0.01, lag=[0, 0.03], **GAUSSIAN)),
             ("transfer_entropy(source=X, target=Y, history_window=1, lag=2)", lambda: nmi.transfer_entropy(source=X, target=Y, history_window=1, lag=2, **GAUSSIAN)),
             ("transfer_entropy(source=X, target=Y, history_window=1, lag=[1, 2])", lambda: nmi.transfer_entropy(source=X, target=Y, history_window=1, lag=[1, 2], **GAUSSIAN)))
    for name, call in calls:
        out, _, _ = said(call)
        in_repeats = out.repeats['row_lags'].tolist() if 'row_lags' in out.repeats.columns else 'no column'
        show(55, name, f"repeats['row_lags'] = {in_repeats}, settings['row_lags'] = {out.settings.get('row_lags', 'no key')}")
    a, b = x[:600], x[:600] + rng.standard_normal((600, 1))
    for name, more in (("mi(a, b, window_size=[4, 2])", dict(window_size=[4, 2])), ("mi(a, b, window_size=4, step_size=[4, 1, 2])", dict(window_size=4, step_size=[4, 1, 2]))):
        out, _, _ = said(lambda: nmi.mi(a, b, **more, **GAUSSIAN))
        show(55, name, f"settings: row_span = {out.settings.get('row_span')}, row_step = {out.settings.get('row_step')}, repeats: row_span = "
                       f"{out.repeats['row_span'].tolist()}, row_step = {out.repeats['row_step'].tolist()}")
    out, _, _ = said(lambda: nmi.mi(a, b, warn_networks_above=50, **GAUSSIAN))
    show(55, "mi(a, b, warn_networks_above=50)", f"settings['warn_networks_above'] = {out.settings.get('warn_networks_above')}")


def f56():
    """What a call says about the offset of its windows when no offset of whole periods lies inside one step."""
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((4000, 1)), rng.standard_normal((800, 1))
    fast, slow = (lambda: nmi.Continuous(x, sample_rate=100)), (lambda: nmi.Continuous(y, sample_rate=20))
    one_epoch = dict(training=nmi.Training(max_epochs=1), show_progress=False, verbose=True, seed=0)
    for name, first, second in (("mi(X at 100 Hz, Y at 20 Hz, window_size=0.05)", fast, slow), ("mi(Y at 20 Hz, X at 100 Hz, window_size=0.05)", slow, fast)):
        _, lines, warned = said(lambda: nmi.mi(first(), second(), window_size=0.05, **one_epoch))
        about = [text for text in lines + warned if 'offset' in text or 'do not move' in text]
        show(56, name, about[0][:215] if about else 'no line about the offset')


UNBOUNDED = (('Evaluation', 'resolved_above_noise'), ('Evaluation', 'warn_ceiling_fraction_above'), ('Evaluation', 'warn_held_out_shortfall_above'),
             ('Evaluation', 'warn_error_amplification_above'), ('Rigorous', 'warn_residual_above'), ('Rigorous', 'warn_leverage_above'),
             ('Preprocessing', 'warn_scale_factor_above'), ('Preprocessing', 'warn_scale_spread_above'), ('Preprocessing', 'warn_offset_above'),
             ('Preprocessing', 'warn_heavy_tail_above'), ('Continuous', 'warn_period_deviation_above'))


def f57():
    """Values that the one check of the values refuses although the call can use them, and values that it does not reach."""
    x, y = pair()
    inf = float('inf')

    def with_threshold(group, name, value):
        if group == 'Continuous':
            return nmi.mi(nmi.Continuous(x, sample_rate=100, **{name: value}), nmi.Continuous(y, sample_rate=100), window_size=0.02, **GAUSSIAN)
        key = 'rigorous' if group == 'Rigorous' else group.lower()
        return nmi.mi(x, y, **{key: getattr(nmi, group)(**{name: value})}, **GAUSSIAN)

    for value, written in ((inf, "float('inf')"), (1e300, '1e300')):
        outs = [said(lambda: with_threshold(group, name, value))[0] for group, name in UNBOUNDED]
        refused = [out for out in outs if isinstance(out, str)]
        show(57, f"the {len(UNBOUNDED)} thresholds without an upper bound at {written}, as in mi(x, y, preprocessing=Preprocessing(warn_scale_factor_above={written}))",
             f"{len(refused)} stop, {len(outs) - len(refused)} run" + (f" | {refused[-1][:125]}" if refused else ''))
    calls = (("mi(x, y, estimator=Estimator('smile', clip=float('inf')), training=Training(max_epochs=1))",
              lambda: nmi.mi(x, y, estimator=nmi.Estimator('smile', clip=inf), training=nmi.Training(max_epochs=1), device='cpu', **QUIET)),
             ("mi(x, y, estimator=Estimator('smile', clip='none'), training=Training(max_epochs=1))",
              lambda: nmi.mi(x, y, estimator=nmi.Estimator('smile', clip='none'), training=nmi.Training(max_epochs=1), device='cpu', **QUIET)),
             ("mi(x, y, n_workers=None)", lambda: nmi.mi(x, y, n_workers=None, **GAUSSIAN)),
             ("mi(x, y, n_repeats=None)", lambda: nmi.mi(x, y, n_repeats=None, **GAUSSIAN)),
             ("mi(x, y, warn_networks_above=None)", lambda: nmi.mi(x, y, warn_networks_above=None, **GAUSSIAN)))
    for name, call in calls:
        out, _, _ = said(call)
        show(57, name, out[:140] if isinstance(out, str) else 'runs')
    small = dict(embedding_dim=4, hidden_dim=8, n_layers=1)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'network')
        said(lambda: nmi.mi(x, y, model=nmi.Model(**small), training=nmi.Training(max_epochs=1), output=nmi.Output(save_best_model_path=path), device='cpu', **QUIET))
        saved = path + '.pt'
        for written, model in (("Model(critic='Separable')", nmi.Model(critic='Separable')), ("Model(encoder='MLP')", nmi.Model(encoder='MLP')),
                               ("Model(embedding_dim=-3)", nmi.Model(embedding_dim=-3)), ("Model(n_layers=0.5)", nmi.Model(n_layers=0.5))):
            out, _, _ = said(lambda: nmi.extract_embeddings(saved, x, y, model=model))
            show(57, f"extract_embeddings(path, x, y, model={written})", out[:120] if isinstance(out, str) else 'runs')
            out, _, _ = said(lambda: nmi.mi(x, y, model=model, training=nmi.Training(max_epochs=1), device='cpu', **QUIET))
            show(57, f"mi(x, y, model={written})", out[:120] if isinstance(out, str) else 'runs')
    big = x.copy()
    big[5, 0] = 1e300
    for written, more in (("the default estimator and one epoch", dict(training=nmi.Training(max_epochs=1), device='cpu', **QUIET)), ("Estimator('gaussian')", GAUSSIAN)):
        out, _, warned = said(lambda: nmi.mi(big, y, **more))
        text = out[:120] if isinstance(out, str) else f"runs, estimate {float(out.dataframe['estimate_mean'].iloc[0])}"
        show(57, f"mi(x with one value of 1e300, y), {written}", f"{text}, warnings about constant channels: {sum('constant channel' in w for w in warned)}")
    noisy = nmi.Training(max_epochs=1, augmentation_params={'gaussian_noise': {'std': 'a'}})
    out, _, _ = said(lambda: nmi.mi(x, y, training=noisy, model=nmi.Model(**small), device='cpu', **QUIET))
    show(57, "mi(x, y, training=Training(max_epochs=1, augmentation_params={'gaussian_noise': {'std': 'a'}}))", out[:120] if isinstance(out, str) else 'runs')


GUARDS = (("if __name__ == '__main__':", "if __name__ == '__main__':\n    work()\n"),
          ("the guard calls main()", "def main():\n    work()\nif __name__ == '__main__':\n    main()\n"),
          ("if __name__ == '__main__' and not sys.flags.interactive:", "if __name__ == '__main__' and not sys.flags.interactive:\n    work()\n"),
          ("the guard inside try:", "try:\n    if __name__ == '__main__':\n        work()\nfinally:\n    pass\n"),
          ("if __name__ != '__main__': pass, else: the call", "if __name__ != '__main__':\n    pass\nelse:\n    work()\n"),
          ("no guard", "work()\n"))
SCRIPT = '''import sys, warnings
warnings.simplefilter("ignore")
import numpy as np
import neural_mi as nmi
def work():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 2)); y = x + rng.standard_normal((200, 2))
    out = nmi.mi(x, y, n_repeats=2, n_workers=2, training=nmi.Training(max_epochs=1), device="cpu", show_progress=False, verbose=False, seed=0)
    print("RAN", len(out.repeats))
'''


def f58():
    """Scripts that call the library with two workers, with six forms of the guard of the main module."""
    with tempfile.TemporaryDirectory() as folder:
        for number, (name, guard) in enumerate(GUARDS):
            path = os.path.join(folder, f"script_{number}.py")
            with open(path, 'w') as handle:
                handle.write(SCRIPT + guard)
            try:
                done = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=180)
                lines = [text for text in (done.stdout + done.stderr).split('\n') if text.strip()]
                ran = [text for text in lines if text.startswith('RAN')]
                errors = [text for text in lines if 'Error' in text]
                outcome = f"runs, {ran[0].split()[1]} repeats" if ran else ' '.join(errors[-1].split())[:120] if errors else 'no output'
            except subprocess.TimeoutExpired:
                outcome = 'does not return in 180 s'
            show(58, f"a script with {name} and n_workers=2", outcome)


TIMED = '''import sys, time, warnings
warnings.simplefilter("ignore")
import numpy as np
import neural_mi as nmi
big = np.random.default_rng(0).normal(size=(30000, 2))
more = {"device": sys.argv[1]} if len(sys.argv) > 1 else {}
start = time.time()
out = nmi.mi(big, big, window_size=5200, step_size=5000, model=nmi.Model(encoder="transformer", hidden_dim=16, embedding_dim=8),
             training=nmi.Training(max_epochs=1), show_progress=False, verbose=False, seed=0, **more)
print("RAN", f"{time.time() - start:.0f}", int(out.repeats["n_windows_retained"].iloc[0]))
'''


def f60():
    """A call of 4 windows of 5200 samples with a transformer encoder, with a named device and without one."""
    call = "mi(x, x, window_size=5200, step_size=5000, model=Model(encoder='transformer', hidden_dim=16, embedding_dim=8), training=Training(max_epochs=1)"
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'timed.py')
        with open(path, 'w') as handle:
            handle.write(TIMED)
        for name, arguments in ((", device='cpu')", ['cpu']), (")", [])):
            started = time.time()
            try:
                done = subprocess.run([sys.executable, path, *arguments], capture_output=True, text=True, timeout=30)
                ran = [text for text in done.stdout.split('\n') if text.startswith('RAN')]
                outcome = f"returns in {time.time() - started:.0f} s, {ran[0].split()[2]} windows and Training(batch_size=128)" if ran else 'stops with an error'
            except subprocess.TimeoutExpired:
                outcome = 'does not return in 30 s'
            show(60, call + name, outcome)


def f59():
    """A setting that stands in a group and in the grid. A window and a lag that are written twice stop today."""
    a, b = pair()
    small = dict(embedding_dim=4, n_layers=1)
    calls = (("mi(a, b, estimator=Estimator('ksg', n_neighbors=3), sweep_grid={'n_neighbors': [5, 7]})",
              lambda: nmi.mi(a, b, estimator=nmi.Estimator('ksg', n_neighbors=3), sweep_grid={'n_neighbors': [5, 7]}, **QUIET), 'n_neighbors'),
             ("mi(a, b, model=Model(hidden_dim=8), sweep_grid={'hidden_dim': [16, 32]}, training=Training(max_epochs=1))",
              lambda: nmi.mi(a, b, model=nmi.Model(hidden_dim=8, **small), sweep_grid={'hidden_dim': [16, 32]}, training=nmi.Training(max_epochs=1), device='cpu', **QUIET),
              'hidden_dim'),
             ("mi(a, b, window_size=2, sweep_grid={'window_size': [2, 4]})", lambda: nmi.mi(a, b, window_size=2, sweep_grid={'window_size': [2, 4]}, **GAUSSIAN), 'window_size'),
             ("mi(a, b, lag=1, sweep_grid={'lag': [0, 1]})", lambda: nmi.mi(a, b, lag=1, sweep_grid={'lag': [0, 1]}, **GAUSSIAN), 'lag'))
    for name, call, key in calls:
        out, lines, warned = said(call)
        if isinstance(out, str):
            show(59, name, out[:150])
        else:
            show(59, name, f"runs, the rows have {key} = {out.dataframe[key].tolist()}, warnings and lines of the log that name {key}: "
                           f"{sum(key in text for text in warned + lines)}")
    z = np.hstack([a, b])
    for name, args, more in (("mi(z, pairwise=[(0, 1), (1, 0), (0, 1)])", (z,), dict(pairwise=[(0, 1), (1, 0), (0, 1)])), ("mi(a, b, lag=[0, 0])", (a, b), dict(lag=[0, 0]))):
        out, _, warned = said(lambda: nmi.mi(*args, **more, **GAUSSIAN))
        twice = [text for text in warned if 'twice' in text]
        show(59, name, f"{len(out.dataframe)} rows with n_repeats = {out.dataframe['n_repeats'].tolist()}, warnings about a value that is written twice: {len(twice)}")
    rng = np.random.default_rng(0)
    x6 = rng.standard_normal((600, 2))
    y6 = x6 + 0.5 * rng.standard_normal((600, 2))
    for gap in (0.5, 2.5, 5.0):
        out, lines, warned = said(lambda: nmi.mi(x6, y6, split=nmi.Split(split_gap_fraction=gap), model=nmi.Model(hidden_dim=8, **small), training=nmi.Training(max_epochs=1),
                                                 device='cpu', show_progress=False, verbose=True, seed=0))
        line = [text for text in lines if 'gaps of the blocked split' in text]
        show(59, f"mi(x, y, split=Split(split_gap_fraction={gap:g})) on 600 rows, 60 of them held out", f"{line[0] if line else 'no line'} | warnings that name the gap: {sum('gap' in text for text in warned)}")


def f61():
    """Names that keep the word "mode" for an analysis, and a refusal that names another function than the call."""
    import importlib
    import importlib.util
    name = next(n for n in ('neural_mi.analysis.analyses', 'neural_mi.analysis.modes') if importlib.util.find_spec(n) is not None)
    table = importlib.import_module(name)
    rng = np.random.default_rng(0)
    x, y, w = (rng.standard_normal((200, 1)) for _ in range(3))
    show(61, "the table of the analyses", f"neural_mi/analysis/{name.split('.')[-1]}.py holds {[n for n in ('Mode', 'MODES', 'Analysis', 'ANALYSES') if hasattr(table, n)]}")
    out, _, _ = said(lambda: nmi.conditional_transfer_entropy(source=x, target=y, given=w, history_window=0, **GAUSSIAN))
    show(61, "conditional_transfer_entropy(source=x, target=y, given=w, history_window=0)", str(out)[:112])
    out, _, _ = said(lambda: nmi.transfer_entropy(source=x, target=y, history_window=0, **GAUSSIAN))
    show(61, "transfer_entropy(source=x, target=y, history_window=0)", str(out)[:112])
    import neural_mi.generators.oracle as oracle
    sizes = {name: [argument for argument in inspect.signature(function).parameters if argument in ('T', 'n_samples')]
             for name, function in inspect.getmembers(oracle, inspect.isfunction) if name.startswith('generate_')}
    show(61, "the size argument of the generators", f"T: {[name for name, found in sizes.items() if 'T' in found]}, n_samples: {sum('n_samples' in found for found in sizes.values())} generators")


def f62():
    """Texts and pages that say something else than the library does."""
    from neural_mi.generators.oracle import LatentGaussian
    from neural_mi.training.split import block_layout
    x, y = pair()
    out, _, _ = said(lambda: LatentGaussian.shared(dims={'x': 8, 'y': 8, 'w': 8}, d=2, phi=0.9))
    show(62, "the example of reference/USING.md, LatentGaussian.shared(dims={'x': 8, 'y': 8, 'w': 8}, d=2, phi=0.9)", out[:110] if isinstance(out, str) else 'runs')
    out, _, _ = said(lambda: nmi.mi(x, y, estimator='smile', **QUIET))
    show(62, "mi(x, y, estimator='smile'), the form that a warning of the library names", out[:110] if isinstance(out, str) else 'runs')
    out, _, _ = said(lambda: nmi.mi(x, y, sweep_grid={'band_within_se': [1.0, 2.0]}, training=nmi.Training(max_epochs=1), device='cpu', **QUIET))
    show(62, "mi(x, y, sweep_grid={'band_within_se': [1.0, 2.0]}), a setting of nmi.Evaluation", out[:110] if isinstance(out, str) else f"runs, {len(out.dataframe)} rows")
    for grid in ({'encoder': ['foo']}, {'critic': ['foo']}):
        out, _, _ = said(lambda: nmi.mi(x, y, sweep_grid=grid, training=nmi.Training(max_epochs=1), device='cpu', **QUIET))
        show(62, f"mi(x, y, sweep_grid={grid})", f"the refusal names sweep_grid: {'sweep_grid' in str(out)} | {str(out)[:62]}")
    independent = np.random.default_rng(72).standard_normal((400, 2))
    out, _, _ = said(lambda: nmi.mi(independent[:, :1], independent[:, 1:], estimator=nmi.Estimator('ksg'), **QUIET))
    row = out.dataframe.iloc[0]
    show(62, "mi(x, y, estimator=Estimator('ksg')) on independent signals", f"estimate {float(row['estimate_mean']):.4f}, estimate_raw {float(row['estimate_raw_mean']):.4f}, "
                                                                          f"n_zero_repeats {int(row['n_zero_repeats'])}")
    for n_rows in (250, 350, 450, 800):
        n_test, k, block, gap_rows = block_layout(n_rows, 0.9, 5, 0.5)
        show(62, f"the default split of {n_rows} rows, Split(split_gap_fraction=0.5)", f"{k} blocks of {block} rows, a gap of {gap_rows} rows, {gap_rows / block:.0%} of a block")
    import ast
    import pathlib
    folder = pathlib.Path(nmi.__file__).parent
    trees = {path: ast.parse(path.read_text()) for path in sorted(folder.rglob('*.py'))}
    taken = set()                                                        # (module, name) that some module imports
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                taken.update((node.module, alias.name) for alias in node.names)
    unused = []
    for path, tree in trees.items():
        if path.name == '__init__.py':
            continue
        module = 'neural_mi.' + '.'.join(path.relative_to(folder).with_suffix('').parts)
        names = [alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module != '__future__' for alias in node.names]
        used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        listed = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and any(getattr(target, 'id', '') == '__all__' for target in node.targets)]
        unused += [f"{path.name}: {name}" for name in names if name not in used and name not in (listed[0] if listed else ()) and (module, name) not in taken]
    show(62, "the names that a module of neural_mi imports and that no line of the package uses", f"{len(unused)}: {unused}")


def smooth(curve):
    """A smoothing function of a user: it leaves the curve as it is."""
    return np.asarray(curve, dtype=float)


def f63():
    """Two arguments of a figure that a step deleted, the figure of a result that holds nothing, and a result whose
    settings hold a function of the user."""
    import matplotlib
    matplotlib.use('Agg')
    import pandas as pd
    from neural_mi.visualize import plot_sweep_curve
    table = pd.DataFrame({'embedding_dim': [1, 2, 4], 'estimate_mean': [0.4, 0.9, 1.0], 'estimate_std': [0.05, 0.05, 0.05]})
    for written, more in (("plot_sweep_curve(table, 'embedding_dim', show=False)", {}), ("plot_sweep_curve(table, 'embedding_dim', true_value=2, show=False)", {'true_value': 2}),
                          ("plot_sweep_curve(table, 'embedding_dim', estimated_values=2, show=False)", {'estimated_values': 2})):
        out, _, _ = said(lambda: plot_sweep_curve(table, 'embedding_dim', show=False, **more))
        show(63, written, out[:120] if isinstance(out, str) else 'draws the figure')
    for written, call in (("Results().keys()", lambda: nmi.Results().keys()), ("Results().plot()", lambda: nmi.Results().plot())):
        out, _, _ = said(call)
        show(63, written, out[:120] if isinstance(out, str) else f"returns {out}")
    x, y = pair()
    small = dict(model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1), training=nmi.Training(max_epochs=3), device='cpu', **QUIET)
    with tempfile.TemporaryDirectory() as folder:
        for written, function in (("a lambda", lambda curve: np.asarray(curve, dtype=float)), ("the function smooth of the script", smooth)):
            result, _, _ = said(lambda: nmi.mi(x, y, evaluation=nmi.Evaluation(custom_smoothing_fn=function), **small))
            path = os.path.join(folder, written.split()[-1] + '.pkl')
            saved, _, _ = said(lambda: result.save(path))
            outcome = f"save: {saved[:95]}" if not str(saved).endswith('.pkl') else "save: writes the file"
            if os.path.exists(path):
                done = subprocess.run([sys.executable, '-c', f"import neural_mi as nmi; nmi.Results.load({path!r}); print('LOADED')"], capture_output=True, text=True, timeout=120)
                lines = [text for text in (done.stdout + done.stderr).split('\n') if text.strip()]
                outcome += f" | the file has {os.path.getsize(path)} bytes | load in a new process: " + ('loads' if 'LOADED' in done.stdout else ' '.join(lines[-1].split())[:95])
            show(63, f"mi(x, y, evaluation=Evaluation(custom_smoothing_fn={written})).save(path)", outcome)


def f65():
    """A sample rate that stands beside time stamps of another rate. Y follows X by 0.03 s on the time stamps."""
    from neural_mi.data.grid import sample_clock
    rng = np.random.default_rng(0)
    n = 4000
    k = np.arange(n)
    t = k / 100.0
    x = rng.standard_normal((n, 1))
    y = np.roll(x, 3, axis=0) + 0.3 * rng.standard_normal((n, 1))
    for rate in (None, 100.0, 100.5, 101.0, 105.0, 50.0, 200.0):
        more = {} if rate is None else {'sample_rate': rate}
        name = "timestamps=t at 100 Hz" + ('' if rate is None else f", sample_rate={rate:g}")
        differ = '' if rate is None else f"the period of the rate differs from the period of the time stamps by {abs(1 / rate - 0.01) / 0.01:.1%} | "

        def call():
            rows = nmi.data.create_dataset(nmi.Continuous(x, timestamps=t, **more), nmi.Continuous(y, timestamps=t, **more), window_size=0.1)
            width = np.asarray(rows.signal('x').data).shape[-1]
            parts = [f"a window of 0.1 holds {width} samples"]
            for lag in (0.03, 0.06):
                out, lines, warned = said(lambda: nmi.mi(nmi.Continuous(x, timestamps=t, **more), nmi.Continuous(y, timestamps=t, **more), window_size=0.1, lag=lag, **GAUSSIAN))
                parts.append(f"lag={lag} gives {float(out.dataframe['estimate_mean'].iloc[0]):.2f} bits with {len(warned)} warning(s), "
                             f"{sum('sample_rate' in text for text in warned + lines)} of the messages name sample_rate")
            return ' | '.join(parts)
        out, _, _ = said(call)
        show(65, f"mi(Continuous(x, {name}), Continuous(y, the same), window_size=0.1, lag=...)", differ + out[:300])
    kinds = (("each stamp off by about 2 % of a period", k * 0.01 + rng.normal(0, 0.0002, n)), ("each stamp off by about 10 % of a period", k * 0.01 + rng.normal(0, 0.001, n)),
             ("each interval 10 ms with a noise of 2 %", np.concatenate([[0.0], np.cumsum(0.01 * (1 + rng.normal(0, 0.02, n - 1)))])),
             ("a rate that falls by 0.2 % over the recording", 0.01 * k * (1 + 1e-3 * k / n)), ("every 50th sample missing", np.delete(t, np.arange(49, n, 50))))
    for name, stamps in kinds:
        measured = sample_clock(len(stamps), stamps)[1]
        show(65, f"time stamps at 100 Hz, {name}, beside sample_rate=100", f"the period of the rate differs from the period of the time stamps by {abs(0.01 - measured) / measured:.3%}")
    events = np.sort(rng.uniform(0, 40, 130))
    labels = rng.integers(0, 3, len(events))
    for more in ({}, {'sample_rate': 10.0}, {'sample_rate': 3.0}):
        out, _, _ = said(lambda: nmi.data.create_dataset(nmi.Continuous(x, timestamps=t), nmi.Categorical(labels, timestamps=events, reading_method='timestamps',
                                                                                                         encoding_method='full_trajectory', **more), window_size=0.5))
        written = ''.join(f", {key}={value:g}" for key, value in more.items())
        call = "labels at random times, Categorical(labels, timestamps=events, reading_method='timestamps'" + written + "), window_size=0.5"
        show(65, call, out[:150] if isinstance(out, str) else f"runs, a window has {out.y_window_width // 3} slots for its labels")


if __name__ == '__main__':
    steps = {'54': f54, '55': f55, '56': f56, '57': f57, '58': f58, '59': f59, '60': f60, '61': f61, '62': f62, '63': f63, '65': f65}
    for number in (sys.argv[1:] or list(steps)):
        steps[number]()
