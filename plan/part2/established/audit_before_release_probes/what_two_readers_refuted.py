"""Step F-70: the three faults that the two readers of the steps F-66 and F-67 found and that a written rule settles.

Part 1 runs calls with a function of the caller that smooths the held-out curve beside the two filters that it
replaces. Part 2 gives a call values of objects: numbers, text that spells numbers and a mix of both. Part 3 gives a
call the same spike trains in three orders and prints the permutation test and the stretch of time of the log.

The output on the code after the step. A long line is cut.

Part 1. A function that smooths the held-out curve beside the two filters
sigma beside the function, grid: no grid       runs 1 row
                                               warns: These settings have no effect in this call and are ignored: Evaluation(curve_smoothing_sigma=...) (Evaluation(custom_smoothing_fn=...) smooths ...
sigma beside the function, grid: batch_size    runs 2 rows
                                               warns: These settings have no effect in this call and are ignored: Evaluation(curve_smoothing_sigma=...) (Evaluation(custom_smoothing_fn=...) smooths ...
sigma beside the function, grid: estimator     runs 2 rows
                                               warns: These settings have no effect in this call and are ignored: Evaluation(curve_smoothing_sigma=...) (Evaluation(custom_smoothing_fn=...) smooths ...
median beside the function, grid: no grid      runs 1 row
                                               warns: These settings have no effect in this call and are ignored: Evaluation(curve_median_window=...) (Evaluation(custom_smoothing_fn=...) smooths t ...
median beside the function, grid: batch_size   runs 2 rows
                                               warns: These settings have no effect in this call and are ignored: Evaluation(curve_median_window=...) (Evaluation(custom_smoothing_fn=...) smooths t ...
median beside the function, grid: estimator    runs 2 rows
                                               warns: These settings have no effect in this call and are ignored: Evaluation(curve_median_window=...) (Evaluation(custom_smoothing_fn=...) smooths t ...
sigma alone, grid: no grid                     runs 1 row
sigma alone, grid: batch_size                  runs 2 rows
sigma alone, grid: estimator                   runs 2 rows
sigma alone, grid: function or none            runs 2 rows
sigma alone, grid: two functions               runs 2 rows
                                               warns: These settings have no effect in this call and are ignored: Evaluation(curve_smoothing_sigma=...) (Evaluation(custom_smoothing_fn=...) smooths ...
grid over sigma, function fixed                ValueError: sweep_grid varies 'curve_smoothing_sigma', but nothing in this call reads Evaluation(curve_smoothing_sigma=...) (Evaluation(custom_smooth ...
grid over median, function fixed               ValueError: sweep_grid varies 'curve_median_window', but nothing in this call reads Evaluation(curve_median_window=...) (Evaluation(custom_smoothing_ ...
grid over sigma, no function                   runs 2 rows
grid over sigma and over function or none      runs 4 rows
grid over sigma and over two functions         ValueError: sweep_grid varies 'curve_smoothing_sigma', but nothing in this call reads Evaluation(curve_smoothing_sigma=...) (Evaluation(custom_smooth ...

Part 2. Values of objects
floats: categorical record, window             runs [0.7756]
floats: continuous record, window              runs [0.4623]
floats: plain array, window                    runs [0.4623]
floats: rows built already                     runs [0.4623]
floats: third signal, categorical              runs [0.0444]
ints: categorical record, window               runs [0.7756]
ints: continuous record, window                runs [0.4623]
ints: plain array, window                      runs [0.4623]
ints: rows built already                       runs [0.4623]
ints: third signal, categorical                runs [0.0444]
Decimal: categorical record, window            runs [0.7756]
Decimal: continuous record, window             runs [0.4623]
Decimal: plain array, window                   runs [0.4623]
Decimal: rows built already                    runs [0.4623]
Decimal: third signal, categorical             runs [0.0444]
Fraction: categorical record, window           runs [0.7756]
Fraction: continuous record, window            runs [0.4623]
Fraction: plain array, window                  runs [0.4623]
Fraction: rows built already                   runs [0.4623]
Fraction: third signal, categorical            runs [0.0444]
numpy float32: categorical record, window      runs [0.7756]
numpy float32: continuous record, window       runs [0.4623]
numpy float32: plain array, window             runs [0.4623]
numpy float32: rows built already              runs [0.4623]
numpy float32: third signal, categorical       runs [0.0444]
bools: categorical record, window              runs [0.3943]
bools: continuous record, window               runs [0.2944]
bools: plain array, window                     runs [0.2944]
bools: rows built already                      runs [0.2944]
bools: third signal, categorical               runs [0.0639]
text of digits: categorical record, window     TypeError: `x` must contain numeric data and holds type object.
text of digits: continuous record, window      TypeError: `x` must contain numeric data and holds type object.
text of digits: plain array, window            TypeError: `x` must contain numeric data and holds type object.
text of digits: rows built already             TypeError: `x` must contain numeric data and holds type object.
text of digits: third signal, categorical      TypeError: `given` must contain numeric data and holds type object.
bytes of digits: categorical record, window    TypeError: `x` must contain numeric data and holds type object.
bytes of digits: continuous record, window     TypeError: `x` must contain numeric data and holds type object.
bytes of digits: plain array, window           TypeError: `x` must contain numeric data and holds type object.
bytes of digits: rows built already            TypeError: `x` must contain numeric data and holds type object.
bytes of digits: third signal, categorical     TypeError: `given` must contain numeric data and holds type object.
one number in three texts: categorical record, window TypeError: `x` must contain numeric data and holds type object.
one number in three texts: continuous record, window TypeError: `x` must contain numeric data and holds type object.
one number in three texts: plain array, window TypeError: `x` must contain numeric data and holds type object.
one number in three texts: rows built already  TypeError: `x` must contain numeric data and holds type object.
one number in three texts: third signal, categorical TypeError: `given` must contain numeric data and holds type object.
numbers and text: categorical record, window   TypeError: `x` must contain numeric data and holds type object.
numbers and text: continuous record, window    TypeError: `x` must contain numeric data and holds type object.
numbers and text: plain array, window          TypeError: `x` must contain numeric data and holds type object.
numbers and text: rows built already           TypeError: `x` must contain numeric data and holds type object.
numbers and text: third signal, categorical    TypeError: `given` must contain numeric data and holds type object.
None among floats: categorical record, window  ValueError: `x` holds 99 values that are NaN or infinite, in channel 0. Remove or fill each such value before the call.
None among floats: continuous record, window   ValueError: `x` holds 99 values that are NaN or infinite, in channel 0. Remove or fill each such value before the call.
None among floats: plain array, window         ValueError: `x` holds 99 values that are NaN or infinite, in channel 0. Remove or fill each such value before the call.
None among floats: rows built already          ValueError: `x` holds 99 values that are NaN or infinite, in channel 0. Remove or fill each such value before the call.
None among floats: third signal, categorical   ValueError: `given` holds 99 values that are NaN or infinite, in channel 0. Remove or fill each such value before the call.
array of text: categorical record, window      TypeError: `x` must contain numeric data and holds type <U2.
array of text: continuous record, window       TypeError: `x` must contain numeric data and holds type <U2.
array of text: plain array, window             TypeError: `x` must contain numeric data and holds type <U2.
array of text: rows built already              TypeError: `x` must contain numeric data and holds type <U2.
array of text: third signal, categorical       TypeError: `given` must contain numeric data and holds type <U2.
array of floats: categorical record, window    runs [0.7756]
array of floats: continuous record, window     runs [0.4623]
array of floats: plain array, window           runs [0.4623]
array of floats: rows built already            runs [0.4623]
array of floats: third signal, categorical     runs [0.0444]

Part 3. The same spike trains in three orders
sorted                                         extent of x (0.2442, 99.8275)
sorted: spike times, circular                  runs estimate 0.4110 p_value 0.0476 null [0.0385, 0.0727, 0.0, 0.0071] mean of the null 0.0278
sorted: spike times, block                     runs estimate 0.4110 p_value 0.0476 null [0.0433, 0.0976, 0.1928, 0.0] mean of the null 0.0636
sorted: binned spikes, circular                runs estimate 0.7030 p_value 0.0476 null [0.0, 0.1166, 0.1877, 0.0] mean of the null 0.0430
sorted: lag 0.5 s, circular                    runs estimate 0.0294 p_value 0.1667 null [0.0, 0.0, 0.0, 0.0] mean of the null 0.0000
                                               log: The signals cover different stretches of time. The windows read the stretch from 0.244211 to 59.5723 that every signal covers, so they leave out ...
sorted: y ends at 60 s                         runs [0.5714]
random order                                   extent of x (0.2442, 99.8275)
random order: spike times, circular            runs estimate 0.4110 p_value 0.0476 null [0.0385, 0.0727, 0.0, 0.0071] mean of the null 0.0278
random order: spike times, block               runs estimate 0.4110 p_value 0.0476 null [0.0433, 0.0976, 0.1928, 0.0] mean of the null 0.0636
random order: binned spikes, circular          runs estimate 0.7030 p_value 0.0476 null [0.0, 0.1166, 0.1877, 0.0] mean of the null 0.0430
random order: lag 0.5 s, circular              runs estimate 0.0294 p_value 0.1667 null [0.0, 0.0, 0.0, 0.0] mean of the null 0.0000
                                               log: The signals cover different stretches of time. The windows read the stretch from 0.244211 to 59.5723 that every signal covers, so they leave out ...
random order: y ends at 60 s                   runs [0.5714]
descending                                     extent of x (0.2442, 99.8275)
descending: spike times, circular              runs estimate 0.4110 p_value 0.0476 null [0.0385, 0.0727, 0.0, 0.0071] mean of the null 0.0278
descending: spike times, block                 runs estimate 0.4110 p_value 0.0476 null [0.0433, 0.0976, 0.1928, 0.0] mean of the null 0.0636
descending: binned spikes, circular            runs estimate 0.7030 p_value 0.0476 null [0.0, 0.1166, 0.1877, 0.0] mean of the null 0.0430
descending: lag 0.5 s, circular                runs estimate 0.0294 p_value 0.1667 null [0.0, 0.0, 0.0, 0.0] mean of the null 0.0000
                                               log: The signals cover different stretches of time. The windows read the stretch from 0.244211 to 59.5723 that every signal covers, so they leave out ...
descending: y ends at 60 s                     runs [0.5714]

The lines that the code before the step (commit 3313962) printed in another way:

grid over sigma, function fixed                runs 2 rows
grid over median, function fixed               runs 2 rows
grid over sigma and over function or none      ValueError: sweep_grid varies 'curve_smoothing_sigma', but nothing in this call reads Evaluation(curve_smoothing_sigma=...) (Evaluation(custom_smooth ...
text of digits: categorical record, window     runs [0.7756]
text of digits: continuous record, window      runs [0.3848]
text of digits: plain array, window            runs [0.3848]
text of digits: rows built already             runs [0.3848]
text of digits: third signal, categorical      runs [0.0444]
bytes of digits: categorical record, window    runs [0.7756]
bytes of digits: continuous record, window     runs [0.4623]
bytes of digits: plain array, window           runs [0.4623]
bytes of digits: rows built already            runs [0.4623]
bytes of digits: third signal, categorical     runs [0.0444]
one number in three texts: categorical record, window runs [0.7756]
one number in three texts: continuous record, window runs [0.0]
one number in three texts: plain array, window runs [0.0]
one number in three texts: rows built already  runs [0.0]
one number in three texts: third signal, categorical runs [0.0444]
numbers and text: categorical record, window   TypeError: '<' not supported between instances of 'float' and 'str'
numbers and text: continuous record, window    runs [0.4623]
numbers and text: plain array, window          runs [0.4623]
numbers and text: rows built already           runs [0.4623]
numbers and text: third signal, categorical    TypeError: '<' not supported between instances of 'float' and 'str'
random order                                   extent of x (19.9428, 81.5256)
random order: spike times, circular            runs estimate 0.4110 p_value 0.0476 null [0.0572, 0.0812, 0.0, 0.0] mean of the null 0.0419
random order: spike times, block               runs estimate 0.4110 p_value 0.0476 null [0.0832, 0.139, 0.0589, 0.0221] mean of the null 0.0763
random order: binned spikes, circular          runs estimate 0.7030 p_value 0.0476 null [0.0097, 0.0139, 0.0, 0.0286] mean of the null 0.0297
random order: lag 0.5 s, circular              runs estimate 0.0294 p_value 1.0000 null [0.1746, 0.0739, 0.1574, 0.1186] mean of the null 0.1379
                                               log: The signals cover different stretches of time. The windows read the stretch from 25.9377 to 54.1465 that every signal covers, so they leave out ...
descending                                     extent of x (99.642, 0.3195)
descending: spike times, circular              runs estimate 0.4110 p_value 1.0000 null [0.411, 0.411, 0.411, 0.411] mean of the null 0.4110
descending: spike times, block                 runs estimate 0.4110 p_value 1.0000 null [0.411, 0.411, 0.411, 0.411] mean of the null 0.4110
descending: binned spikes, circular            runs estimate 0.7030 p_value 1.0000 null [0.703, 0.703, 0.703, 0.703] mean of the null 0.7030
descending: lag 0.5 s, circular                runs estimate 0.0294 p_value 1.0000 null [0.0294, 0.0294, 0.0294, 0.0294] mean of the null 0.0294
                                               log: The signals cover different stretches of time. The windows read the stretch from 99.642 to 0.319495 that every signal covers, so they leave out ...
"""
import decimal
import fractions
import logging
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi.data.processors.spikes import spike_population_extent


def run(label, call, numbers=lambda result: result.dataframe['estimate_mean'].round(4).tolist()):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            out = f"runs {numbers(call())}"
        except Exception as error:
            out = f"{type(error).__name__}: {str(error)[:215]}"
    print(f"{label:<46} {out}")
    for warning in caught:
        if 'no effect' in str(warning.message):
            print(f"{'':<46} warns: {str(warning.message)[:230]}")


print('Part 1. A function that smooths the held-out curve beside the two filters')
rng = np.random.default_rng(0)
a = rng.normal(size=(300, 2))
b = a + rng.normal(size=(300, 2))
quick = dict(show_progress=False, seed=0, training=nmi.Training(max_epochs=1))


def rows(result):
    return f"{len(result.dataframe)} row{'s' if len(result.dataframe) > 1 else ''}"


def same(curve):
    return list(curve)


def halved(curve):
    return [value / 2 for value in curve]


fixed = {'sigma beside the function': nmi.Evaluation(custom_smoothing_fn=same, curve_smoothing_sigma=2.0),
         'median beside the function': nmi.Evaluation(custom_smoothing_fn=same, curve_median_window=3),
         'sigma alone': nmi.Evaluation(curve_smoothing_sigma=2.0)}
grids = {'no grid': None, 'batch_size': {'batch_size': [32, 64]}, 'estimator': {'estimator': ['infonce', 'smile']},
         'function or none': {'custom_smoothing_fn': [None, same]}, 'two functions': {'custom_smoothing_fn': [same, halved]}}
for name, evaluation in fixed.items():
    for grid_name, grid in grids.items():
        if name != 'sigma alone' and 'function' in grid_name:
            continue
        run(f"{name}, grid: {grid_name}", lambda: nmi.mi(a, b, evaluation=evaluation, sweep_grid=grid, **quick), rows)
run('grid over sigma, function fixed',
    lambda: nmi.mi(a, b, evaluation=nmi.Evaluation(custom_smoothing_fn=same), sweep_grid={'curve_smoothing_sigma': [1.0, 2.0]}, **quick), rows)
run('grid over median, function fixed',
    lambda: nmi.mi(a, b, evaluation=nmi.Evaluation(custom_smoothing_fn=same), sweep_grid={'curve_median_window': [1, 3]}, **quick), rows)
run('grid over sigma, no function',
    lambda: nmi.mi(a, b, sweep_grid={'curve_smoothing_sigma': [1.0, 2.0]}, **quick), rows)
run('grid over sigma and over function or none',
    lambda: nmi.mi(a, b, sweep_grid={'curve_smoothing_sigma': [0.5, 2.0], 'custom_smoothing_fn': [None, same]}, **quick), rows)
run('grid over sigma and over two functions',
    lambda: nmi.mi(a, b, sweep_grid={'curve_smoothing_sigma': [0.5, 2.0], 'custom_smoothing_fn': [same, halved]}, **quick), rows)

print()
print('Part 2. Values of objects')
labels = rng.integers(0, 3, size=(300, 1))
other = np.where(rng.random((300, 1)) < 0.7, labels, rng.integers(0, 3, size=(300, 1)))


def objects(convert):
    out = np.empty(labels.shape, dtype=object)
    for place in np.ndindex(labels.shape):
        out[place] = convert(int(labels[place]))
    return out


values = {'floats': objects(float), 'ints': objects(int), 'Decimal': objects(decimal.Decimal),
          'Fraction': objects(fractions.Fraction), 'numpy float32': objects(np.float32), 'bools': objects(lambda v: v > 0),
          'text of digits': objects(lambda v: ['1', '2', '10'][v]), 'bytes of digits': objects(lambda v: [b'1', b'2', b'3'][v]),
          'one number in three texts': objects(lambda v: ['1', '1.0', '01'][v]),
          'numbers and text': objects(lambda v: [0, '1', 2.0][v]), 'None among floats': objects(lambda v: [0.0, None, 2.0][v]),
          'array of text': np.array(['1', '2', '10'])[labels], 'array of floats': labels.astype(float)}
gaussian = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
for name, x in values.items():
    run(f"{name}: categorical record, window", lambda: nmi.mi(nmi.Categorical(x), nmi.Categorical(other), window_size=1, **gaussian))
    run(f"{name}: continuous record, window", lambda: nmi.mi(nmi.Continuous(x), nmi.Continuous(other.astype(float)), window_size=1, **gaussian))
    run(f"{name}: plain array, window", lambda: nmi.mi(x, other.astype(float), window_size=1, **gaussian))
    run(f"{name}: rows built already", lambda: nmi.mi(x, other.astype(float), **gaussian))
    run(f"{name}: third signal, categorical", lambda: nmi.conditional_mi(
        other.astype(float), other.astype(float) + np.arange(300)[:, None] % 7, given=nmi.Categorical(x), window_size=1, **gaussian))

print()
print('Part 3. The same spike trains in three orders')
base = np.sort(np.random.default_rng(0).uniform(0, 100, 150))


def trains(seed):
    noise = np.random.default_rng(seed)
    return [np.sort(base + noise.normal(0, 0.05, 150)) for _ in range(4)]


x_sorted, y_sorted = trains(1), trains(2)
mixer = np.random.default_rng(5)
orders = {'sorted': (x_sorted, y_sorted),
          'random order': ([mixer.permutation(t) for t in x_sorted], [mixer.permutation(t) for t in y_sorted]),
          'descending': ([t[::-1].copy() for t in x_sorted], [t[::-1].copy() for t in y_sorted])}
ksg = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)


def tested(result):
    null = np.asarray(result.get('null_distribution'), dtype=float).ravel()
    return (f"estimate {float(result.estimate):.4f} p_value {float(result.dataframe['p_value'].iloc[0]):.4f} "
            f"null {np.round(null[:4], 4).tolist()} mean of the null {null.mean():.4f}")


class Stretch(logging.Handler):
    def emit(self, record):
        text = record.getMessage()
        if 'stretch' in text:
            print(f"{'':<46} log: {text[:150]}")


for name, (x, y) in orders.items():
    print(f"{name:<46} extent of x {tuple(round(float(v), 4) for v in spike_population_extent(x))}")
    for method in ('circular', 'block'):
        run(f"{name}: spike times, {method}", lambda: nmi.mi(
            nmi.Spikes(x), nmi.Spikes(y), window_size=1.0,
            permutation=nmi.Permutation(n_permutations=20, shuffle_method=method), **ksg), tested)
    run(f"{name}: binned spikes, circular", lambda: nmi.mi(
        nmi.Spikes(x, bin_size=0.25), nmi.Spikes(y, bin_size=0.25), window_size=1.0,
        permutation=nmi.Permutation(n_permutations=20), **ksg), tested)
    run(f"{name}: lag 0.5 s, circular", lambda: nmi.mi(
        nmi.Spikes(x), nmi.Spikes(y), window_size=1.0, lag=[0.5],
        permutation=nmi.Permutation(n_permutations=5), **ksg), tested)
    nmi.set_verbosity('info')
    handler = Stretch()
    logging.getLogger('neural_mi').addHandler(handler)
    short = [t[np.sort(t) < 60] if name == 'sorted' else t[t < 60] for t in y]
    run(f"{name}: y ends at 60 s", lambda: nmi.mi(nmi.Spikes(x), nmi.Spikes(short), window_size=1.0, **ksg))
    logging.getLogger('neural_mi').removeHandler(handler)
    nmi.set_verbosity('warning')
