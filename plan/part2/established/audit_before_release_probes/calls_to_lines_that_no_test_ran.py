"""Calls to lines of the package that no test ran before the step F-98.

The script has eight parts. The first part trains on rows that lie on the CPU and on the GPU of a Mac. The second part
gives a signal a pause that covers the stretch of time that the signals share. The third part passes one signal in
several forms. The fourth part passes labels above the largest number of 32 bits. The fifth part passes a number that no
float can represent and two critics whose signature Python cannot read. The sixth part searches the linear region of
1800 ladders of the rigorous correction and prints the fewest rungs that the search keeps. The seventh part trains
networks that diverge and draws the figures of their results. The eighth part prints the number of columns that the rows
of labels have. It gives the numbers of the entry R242. An answer ends after 300 characters. The script runs for about
8 seconds.

    python plan/part2/established/audit_before_release_probes/calls_to_lines_that_no_test_ran.py

OUTPUT_BEFORE (commit 8cc1d34, before the step F-98)
Part 1. A training on the GPU of a Mac.
  rows, dataset_device='cpu'
      0.0097 bits
  windows, dataset_device='cpu'
      0.0046 bits
  conditional_mi, dataset_device='cpu'
      0.0011 bits
  rows, dataset_device='auto'
      TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.
  windows, dataset_device='auto'
      TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.
  conditional_mi, dataset_device='auto'
      TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.
Part 2. A signal has no sample in the stretch of time that the signals share.
  mi, x has the pause
      InsufficientDataError: The signals share no stretch of time. The latest of their starts is 100. The earliest of their ends is 61.
  transfer_entropy, the source has the pause
      InsufficientDataError: The signals share no stretch of time. The latest of their starts is 100. The earliest of their ends is 61.
  transfer_entropy, the target has the pause
      TypeError: unsupported operand type(s) for /: 'NoneType' and 'int'
  transfer_entropy, the target has the pause, channel_transform='copula'
      ZeroDivisionError: float division by zero
  custom_quantity, no group reads the signal with the pause
      TypeError: unsupported operand type(s) for /: 'NoneType' and 'int'
  custom_quantity without this signal
      1.3678 bits
Part 3. The forms of a signal.
  mi, uint16, an array, rows
      1.3649 bits
  mi, uint16, an array, window_size=1
      1.3649 bits
  mi, uint16, an array in a record
      1.3649 bits
  mi, uint16, a tensor, rows
      1.3649 bits
  mi, uint16, a tensor, window_size=1
      TypeError: `x` must contain numeric data and holds type torch.uint16.
  mi, uint16, a tensor in a record
      TypeError: `x` must contain numeric data and holds type torch.uint16.
  create_dataset, an array, one clock
      the rows have the sum -37.2838
  create_dataset, an array, time stamps on no regular clock
      the rows have the sum -37.2838
  create_dataset, an array, interpolation_method='linear'
      the rows have the sum -37.2838
  create_dataset, a table, one clock
      the rows have the sum -37.2838
  create_dataset, a table, time stamps on no regular clock
      KeyError: "None of [Index([ (0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15), (16, 17, 18, 19), (20, 21, 22, 23), (24, 25, 26, 27), (28, 29, 30, 31), (32, 33, 34, 35), (36, 37, 38, 39), (40, 41, 42, 43), (44, 45, 46, 47), (48, 49, 50, 51), (52, 53, 54, 55), (56, 57, 58, 59), (60, 61, 62, ...
  create_dataset, a table, interpolation_method='linear'
      KeyError: '[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, ...
  create_dataset, a tuple of rows, one clock
      the rows have the sum -37.2838
  create_dataset, a tuple of rows, time stamps on no regular clock
      AttributeError: 'tuple' object has no attribute 'ndim'
  create_dataset, a tuple of rows, interpolation_method='linear'
      AttributeError: 'tuple' object has no attribute 'ndim'
  create_dataset, a memory view, one clock
      the rows have the sum -37.2838
  create_dataset, a memory view, time stamps on no regular clock
      TypeError: only integer scalar arrays can be converted to a scalar index
  create_dataset, a memory view, interpolation_method='linear'
      AttributeError: 'memoryview' object has no attribute 'astype'
Part 4. Labels.
  mi, integer labels [0, 1, 2]
      0.8375 bits
  mi, integer labels [0, 1, 2], on a grid in time
      0.8375 bits
  mi, float labels [0, 1, 2]
      0.8375 bits
  mi, integer labels [0, 1, 2147483648]
      0.8375 bits
  mi, integer labels [0, 1, 2147483648], on a grid in time
      0.8375 bits
  mi, float labels [0, 1, 2147483648]
      0.8375 bits
  mi, integer labels [0, 1, 4294967296]
      0.4643 bits
  mi, integer labels [0, 1, 4294967296], on a grid in time
      0.4643 bits
  mi, float labels [0, 1, 4294967296]
      0.8375 bits
  mi, labels 0, 1 and 1e300
      ValueError: `x` holds 137 values that are NaN or infinite, in channel 0. Remove or fill each such value before the call.
  mi, labels 0, 1 and 10 ** 400
      OverflowError: int too large to convert to float
Part 5. An error of Python.
  mi, the value 10 ** 400
      OverflowError: int too large to convert to float
  mi, Model(custom_critic=dict)
      ValueError: no signature found for builtin type <class 'dict'>
  mi, Model(custom_critic=max)
      ValueError: no signature found for builtin <built-in function max>
Part 6. The rungs that the fit of a ladder keeps.
  1800 ladders with 2 to 7 values of gamma. The line has at least 2 rungs.
Part 7. A network that diverges.
  mi, learning_rate 0.001 and 1e30
      estimates [0.0917, nan], failed [0, 1]
  mi, learning_rate 0.001 and 1e30, track_embedding_spectrum=True
      LinAlgError: The estimate of learning_rate=1e+30 cannot be made. SVD did not converge
  mi, the network diverges at epoch 5
      LinAlgError: SVD did not converge
  plot() of three repeats, the first network diverged
      TypeError: 'float' object is not iterable
  animate(repeat_id=0) of the first of these repeats
      TypeError: 'float' object is not iterable
  animate(repeat_id=1) of the second of these repeats
      an animation
  animate() with the embeddings of a network that diverges at its last epoch
      ValueError: Input X contains NaN. PCA does not accept missing values encoded as NaN natively. For supervised learning, you might want to consider sklearn.ensemble.HistGradientBoostingClassifier and Regressor which accept missing values encoded as NaNs natively. Alternatively, it is possible to prepr ...
  plot() of dimensionality(), every network diverged
      ValueError: Data cannot be log-scaled because all values are <= 0.
  animate() of a rigorous conditional MI
      ValueError: This result combines 3 networks, one for each chunk of the rigorous correction. Each network has its own training curve, in the column test_mi_history of result.details[config_id]['trainings']. animate() draws the training of one network, so it has no curve to draw for this result.
Part 8. The columns of the rows of labels (R242).
  create_dataset, the labels 3, 5 and 9 as integers
      10 columns, 0 warnings
  mi, the labels 3, 5 and 9 as integers
      0.8375 bits
  create_dataset, the labels 3, 5 and 9 as an array of objects
      3 columns, 0 warnings
  mi, the labels 3, 5 and 9 as an array of objects
      0.8375 bits
  create_dataset, the labels 3, 5 and 9 as floats
      3 columns, 0 warnings
  mi, the labels 3, 5 and 9 as floats
      0.8375 bits
  create_dataset, the labels 0, 1 and 9999 as integers
      10000 columns, 0 warnings

OUTPUT_AFTER (after the step F-98)
Part 1. A training on the GPU of a Mac.
  rows, dataset_device='cpu'
      0.0097 bits
  windows, dataset_device='cpu'
      0.0046 bits
  conditional_mi, dataset_device='cpu'
      0.0011 bits
  rows, dataset_device='auto'
      0.0097 bits
  windows, dataset_device='auto'
      0.0046 bits
  conditional_mi, dataset_device='auto'
      0.0011 bits
Part 2. A signal has no sample in the stretch of time that the signals share.
  mi, x has the pause
      InsufficientDataError: The signal `x` has no sample in the stretch of time that every signal covers, from 40 to 61. The first window starts at a sample of this signal, so the call has no window.
  transfer_entropy, the source has the pause
      InsufficientDataError: The signal `source` has no sample in the stretch of time that every signal covers, from 40 to 61. The first row starts at a sample of this signal, so the call has no row.
  transfer_entropy, the target has the pause
      InsufficientDataError: No row of the quantity is left, because every row reads a row of the grid that has no sample of its own in the signal `target`. A row of the quantity spans 3 rows of the grid. No stretch of the signal `target` between two holes is that long.
  transfer_entropy, the target has the pause, channel_transform='copula'
      InsufficientDataError: No row of the quantity is left, because every row reads a row of the grid that has no sample of its own in the signal `target`. A row of the quantity spans 3 rows of the grid. No stretch of the signal `target` between two holes is that long.
  custom_quantity, no group reads the signal with the pause
      1.3678 bits
  custom_quantity without this signal
      1.3678 bits
Part 3. The forms of a signal.
  mi, uint16, an array, rows
      1.3649 bits
  mi, uint16, an array, window_size=1
      1.3649 bits
  mi, uint16, an array in a record
      1.3649 bits
  mi, uint16, a tensor, rows
      1.3649 bits
  mi, uint16, a tensor, window_size=1
      1.3649 bits
  mi, uint16, a tensor in a record
      1.3649 bits
  create_dataset, an array, one clock
      the rows have the sum -37.2838
  create_dataset, an array, time stamps on no regular clock
      the rows have the sum -37.2838
  create_dataset, an array, interpolation_method='linear'
      the rows have the sum -37.2838
  create_dataset, a table, one clock
      the rows have the sum -37.2838
  create_dataset, a table, time stamps on no regular clock
      the rows have the sum -37.2838
  create_dataset, a table, interpolation_method='linear'
      the rows have the sum -37.2838
  create_dataset, a tuple of rows, one clock
      the rows have the sum -37.2838
  create_dataset, a tuple of rows, time stamps on no regular clock
      the rows have the sum -37.2838
  create_dataset, a tuple of rows, interpolation_method='linear'
      the rows have the sum -37.2838
  create_dataset, a memory view, one clock
      the rows have the sum -37.2838
  create_dataset, a memory view, time stamps on no regular clock
      the rows have the sum -37.2838
  create_dataset, a memory view, interpolation_method='linear'
      the rows have the sum -37.2838
Part 4. Labels.
  mi, integer labels [0, 1, 2]
      0.8375 bits
  mi, integer labels [0, 1, 2], on a grid in time
      0.8375 bits
  mi, float labels [0, 1, 2]
      0.8375 bits
  mi, integer labels [0, 1, 2147483648]
      ValueError: The integer labels of the signal `x` must be at most 2147483647, because each label counts as the code of its category and the rows have one column for each code from 0 to the largest label. The largest label is 2147483648. Labels that are no integers, such as strings or floats, are rela ...
  mi, integer labels [0, 1, 2147483648], on a grid in time
      ValueError: The integer labels of the signal `x` must be at most 2147483647, because each label counts as the code of its category and the rows have one column for each code from 0 to the largest label. The largest label is 2147483648. Labels that are no integers, such as strings or floats, are rela ...
  mi, float labels [0, 1, 2147483648]
      0.8375 bits
  mi, integer labels [0, 1, 4294967296]
      ValueError: The integer labels of the signal `x` must be at most 2147483647, because each label counts as the code of its category and the rows have one column for each code from 0 to the largest label. The largest label is 4294967296. Labels that are no integers, such as strings or floats, are rela ...
  mi, integer labels [0, 1, 4294967296], on a grid in time
      ValueError: The integer labels of the signal `x` must be at most 2147483647, because each label counts as the code of its category and the rows have one column for each code from 0 to the largest label. The largest label is 4294967296. Labels that are no integers, such as strings or floats, are rela ...
  mi, float labels [0, 1, 4294967296]
      0.8375 bits
  mi, labels 0, 1 and 1e300
      0.8375 bits
  mi, labels 0, 1 and 10 ** 400
      0.8375 bits
Part 5. An error of Python.
  mi, the value 10 ** 400
      TypeError: `x` must contain numeric data and holds type object.
  mi, Model(custom_critic=dict)
      TypeError: Model(custom_critic=...) must build a torch.nn.Module. It built a 'dict'.
  mi, Model(custom_critic=max)
      TypeError: max expected at least 1 argument, got 0
Part 6. The rungs that the fit of a ladder keeps.
  1800 ladders with 2 to 7 values of gamma. The line has at least 2 rungs.
Part 7. A network that diverges.
  mi, learning_rate 0.001 and 1e30
      estimates [0.0917, nan], failed [0, 1]
  mi, learning_rate 0.001 and 1e30, track_embedding_spectrum=True
      estimates [0.0917, nan], failed [0, 1]
  mi, the network diverges at epoch 5
      estimates [nan], failed [1]
  plot() of three repeats, the first network diverged
      a figure with 2 curves
  animate(repeat_id=0) of the first of these repeats
      ValueError: The network failed to train, so animate() has no training curve to draw. Training stopped after 3 consecutive NaN values of the held-out MI (epochs 0 to 2), the limit of Training(max_nan_epochs=3). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical ins ...
  animate(repeat_id=1) of the second of these repeats
      an animation
  animate() with the embeddings of a network that diverges at its last epoch
      an animation
  plot() of dimensionality(), every network diverged
      a figure with 0 curves
  animate() of a rigorous conditional MI
      ValueError: This result holds no training curve, so animate() has nothing to draw. animate() reads the curve in the column test_mi_history of result.repeats.
Part 8. The columns of the rows of labels (R242).
  create_dataset, the labels 3, 5 and 9 as integers
      10 columns, 0 warnings
  mi, the labels 3, 5 and 9 as integers
      0.8375 bits
  create_dataset, the labels 3, 5 and 9 as an array of objects
      3 columns, 0 warnings
  mi, the labels 3, 5 and 9 as an array of objects
      0.8375 bits
  create_dataset, the labels 3, 5 and 9 as floats
      3 columns, 0 warnings
  mi, the labels 3, 5 and 9 as floats
      0.8375 bits
  create_dataset, the labels 0, 1 and 9999 as integers
      10000 columns, 0 warnings
"""
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import neural_mi as nmi
from neural_mi.analysis.ladder import _find_linear_region
from neural_mi.data import create_dataset

rng = np.random.default_rng(0)
x = rng.normal(size=(400, 3))
y = x + rng.normal(size=(400, 3))
QUIET = dict(show_progress=False, seed=0)
GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), **QUIET)
PAUSED = nmi.Continuous(x[:42], timestamps=np.r_[np.arange(21.0), np.arange(100.0, 121.0)])
INSIDE = nmi.Continuous(y[:21], timestamps=np.arange(40.0, 61.0))
CLOCK = np.arange(400.0)
labels = rng.integers(0, 3, 400)
follows = np.c_[labels == 1, labels == 2] + 0.5 * rng.normal(size=(400, 2))
PAIR = {'A': [('x', 0)], 'B': [('y', 0)]}


def answer(call):
    """The estimate or the text that a call gives, or the error that stops it."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            result = call()
        except Exception as error:
            text = ' '.join(f'{type(error).__name__}: {error}'.replace('\\n', ' ').split())
            return text if len(text) <= 300 else text[:300] + ' ...'
    value = getattr(result, 'estimate', result)
    return f'{value:.4f} bits' if isinstance(value, float) else str(value)


def network(where, **settings):
    return dict(training=nmi.Training(max_epochs=3, dataset_device=where), device='mps', **settings, **QUIET)


def columns(values):
    """The number of columns of the rows of labels, and of the warnings of the call that builds them."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rows = create_dataset(nmi.Categorical(values), window_size=1).x_data
    return f'{rows.shape[-1]} columns, {len(caught)} warnings'


def rows_of(values, stamps, interpolation_method):
    """The sum of the rows that create_dataset builds from a record."""
    record = nmi.Continuous(values, timestamps=stamps, interpolation_method=interpolation_method)
    return f'the rows have the sum {create_dataset(record, window_size=4.0).x_data.sum().item():.4f}'


class FirstNetworkDiverges:
    """The factor of the learning rate: 1e30 for the first network that a call trains and 1 for each later one."""

    def __init__(self):
        self.epoch, self.networks = 0, 0

    def __call__(self, epoch):
        self.networks += epoch < self.epoch
        self.epoch = epoch
        return 1e30 if self.networks == 0 else 1.0


def trained(factor, **settings):
    """A result of mi() under a learning rate that ``factor`` multiplies at each epoch."""
    training = nmi.Training(max_epochs=8, patience=8, scheduler=torch.optim.lr_scheduler.LambdaLR,
                            scheduler_params={'lr_lambda': [factor]})
    return nmi.mi(x, y, training=training, device='cpu', **settings, **QUIET)


def networks(result):
    """The estimate of each configuration and the number of its networks without a value."""
    table = result.dataframe
    return f"estimates {table['estimate_mean'].round(4).tolist()}, failed {table['n_failed_repeats'].tolist()}"


def drawn(figure):
    """What a figure of a result draws."""
    if isinstance(figure, plt.Axes):
        curves = [line for line in figure.lines if len(line.get_xdata()) > 2 and np.isfinite(line.get_ydata()).any()]
        text = f'a figure with {len(curves)} curves'
    else:
        text = 'an animation'
        figure._init_draw()
    plt.close('all')
    return text


def show(calls):
    for name, call in calls.items():
        print(f'  {name}\n      {answer(call)}')


print('Part 1. A training on the GPU of a Mac.')
if not torch.backends.mps.is_available():
    print('  This machine has no such GPU.')
else:
    for where in ('cpu', 'auto'):
        show({f'rows, dataset_device={where!r}': lambda: nmi.mi(x, y, **network(where)),
              f'windows, dataset_device={where!r}': lambda: nmi.mi(x, y, window_size=4, **network(where)),
              f'conditional_mi, dataset_device={where!r}': lambda: nmi.conditional_mi(
                  x, y, given=x[:, :1] + y[:, 1:2], **network(where))})

print('Part 2. A signal has no sample in the stretch of time that the signals share.')
signals = {'x': nmi.Continuous(x, timestamps=CLOCK), 'y': nmi.Continuous(y, timestamps=CLOCK)}
unread = nmi.Continuous(x[:42], timestamps=np.r_[np.arange(-50.0, -29.0), np.arange(500.0, 521.0)])
show({
    'mi, x has the pause': lambda: nmi.mi(PAUSED, INSIDE, window_size=5, **GAUSSIAN),
    'transfer_entropy, the source has the pause': lambda: nmi.transfer_entropy(
        source=PAUSED, target=INSIDE, history_window=2, **GAUSSIAN),
    'transfer_entropy, the target has the pause': lambda: nmi.transfer_entropy(
        source=INSIDE, target=PAUSED, history_window=2, **GAUSSIAN),
    "transfer_entropy, the target has the pause, channel_transform='copula'": lambda: nmi.transfer_entropy(
        source=INSIDE, target=PAUSED, history_window=2, preprocessing=nmi.Preprocessing(channel_transform='copula'),
        **GAUSSIAN),
    'custom_quantity, no group reads the signal with the pause': lambda: nmi.custom_quantity(
        {**signals, 'w': unread}, PAIR, **GAUSSIAN),
    'custom_quantity without this signal': lambda: nmi.custom_quantity(signals, PAIR, **GAUSSIAN),
})

print('Part 3. The forms of a signal.')
counts = (100 + 16 * x).astype(np.uint16)
for form, values in {'an array': counts, 'a tensor': torch.tensor(counts)}.items():
    show({f'mi, uint16, {form}, rows': lambda: nmi.mi(values, y, **GAUSSIAN),
          f'mi, uint16, {form}, window_size=1': lambda: nmi.mi(values, y, window_size=1, **GAUSSIAN),
          f'mi, uint16, {form} in a record': lambda: nmi.mi(nmi.Continuous(values), y, window_size=1, **GAUSSIAN)})
late = CLOCK + 0.3 * (np.arange(400) % 2)
for form, values in {'an array': x, 'a table': pd.DataFrame(x), 'a tuple of rows': tuple(map(tuple, x)),
                     'a memory view': memoryview(x)}.items():
    show({f'create_dataset, {form}, one clock': lambda: rows_of(values, CLOCK, None),
          f'create_dataset, {form}, time stamps on no regular clock': lambda: rows_of(values, late, None),
          f"create_dataset, {form}, interpolation_method='linear'": lambda: rows_of(values, CLOCK, 'linear')})

print('Part 4. Labels.')
for values in ([0, 1, 2], [0, 1, 2 ** 31], [0, 1, 2 ** 32]):
    integers = np.array(values)[labels]
    show({f'mi, integer labels {values}': lambda: nmi.mi(
              nmi.Categorical(integers), nmi.Continuous(follows), window_size=1, **GAUSSIAN),
          f'mi, integer labels {values}, on a grid in time': lambda: nmi.mi(
              nmi.Categorical(integers, timestamps=CLOCK), nmi.Continuous(follows, timestamps=CLOCK + 0.1),
              window_size=1, **GAUSSIAN),
          f'mi, float labels {values}': lambda: nmi.mi(
              nmi.Categorical(integers.astype(float)), nmi.Continuous(follows), window_size=1, **GAUSSIAN)})
for name, largest in (('1e300', 1e300), ('10 ** 400', 10 ** 400)):
    far = labels.astype(object)
    far[labels == 2] = largest
    show({f'mi, labels 0, 1 and {name}': lambda: nmi.mi(
        nmi.Categorical(far), nmi.Continuous(follows), window_size=1, **GAUSSIAN)})

print('Part 5. An error of Python.')
big = x.astype(object)
big[0, 0] = 10 ** 400
show({
    'mi, the value 10 ** 400': lambda: nmi.mi(big, y, **GAUSSIAN),
    **{f'mi, Model(custom_critic={recipe.__name__})': lambda recipe=recipe: nmi.mi(
        x, y, model=nmi.Model(custom_critic=recipe), training=nmi.Training(max_epochs=1), device='cpu', **QUIET)
       for recipe in (dict, max)},
})

print('Part 6. The rungs that the fit of a ladder keeps.')
fewest, ladders = np.inf, 0
for n_gammas in range(2, 8):
    for rungs in (1, 2, 3):
        gamma = np.repeat(np.arange(1, n_gammas + 1), rungs)
        shapes = (1 + 0.1 * gamma, np.exp(gamma), np.ones(len(gamma)), rng.normal(size=len(gamma)),
                  1e6 * (gamma == gamma.max()))
        for values in shapes:
            for min_fit_points in (0, 1, 2, 3, 5):
                for max_fit_curvature_t in (0.0, 1e-9, 2.0, 1e9):
                    group = pd.DataFrame({'gamma': gamma, 'train_mi': values.astype(float)})
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        kept = _find_linear_region(group, max_fit_curvature_t, min_fit_points)[0]
                    fewest, ladders = min(fewest, int(group['gamma'].isin(kept).sum())), ladders + 1
print(f'  {ladders} ladders with 2 to 7 values of gamma. The line has at least {fewest} rungs.')

print('Part 7. A network that diverges.')
grid = dict(sweep_grid={'learning_rate': [0.001, 1e30]}, device='cpu', training=nmi.Training(max_epochs=5), **QUIET)
spectrum = nmi.Output(track_embedding_spectrum=True)
show({
    'mi, learning_rate 0.001 and 1e30': lambda: networks(nmi.mi(x, y, **grid)),
    'mi, learning_rate 0.001 and 1e30, track_embedding_spectrum=True': lambda: networks(
        nmi.mi(x, y, output=spectrum, **grid)),
    'mi, the network diverges at epoch 5': lambda: networks(trained(
        lambda epoch: 1.0 if epoch < 5 else 1e30, window_size=4, model=nmi.Model(hidden_dim=8, embedding_dim=2))),
    'plot() of three repeats, the first network diverged': lambda: drawn(
        trained(FirstNetworkDiverges(), n_repeats=3).plot(show=False)),
    'animate(repeat_id=0) of the first of these repeats': lambda: drawn(
        trained(FirstNetworkDiverges(), n_repeats=3).animate(repeat_id=0, show=False)),
    'animate(repeat_id=1) of the second of these repeats': lambda: drawn(
        trained(FirstNetworkDiverges(), n_repeats=3).animate(repeat_id=1, show=False)),
    'animate() with the embeddings of a network that diverges at its last epoch': lambda: drawn(trained(
        lambda epoch: 1.0 if epoch < 7 else 1e30, output=nmi.Output(track_embeddings=True)).animate(show=False)),
    'plot() of dimensionality(), every network diverged': lambda: drawn(
        nmi.dimensionality(x, y, embedding_dims=[1, 2], n_restarts=1, device='cpu',
                           training=nmi.Training(max_epochs=5, learning_rate=1e30), **QUIET).plot(show=False)),
    'animate() of a rigorous conditional MI': lambda: drawn(
        nmi.conditional_mi(x, y, given=x[:, :1] + y[:, 1:2], rigorous=nmi.Rigorous(n_chunks=[1, 2]), device='cpu',
                           training=nmi.Training(max_epochs=2), **QUIET).animate(show=False)),
})

print('Part 8. The columns of the rows of labels (R242).')
codes = np.array([3, 5, 9])[labels]
for form, values in {'integers': codes, 'an array of objects': codes.astype(object),
                     'floats': codes.astype(float)}.items():
    show({f'create_dataset, the labels 3, 5 and 9 as {form}': lambda: columns(values),
          f'mi, the labels 3, 5 and 9 as {form}': lambda: nmi.mi(
              nmi.Categorical(values), nmi.Continuous(follows), window_size=1, **GAUSSIAN)})
show({'create_dataset, the labels 0, 1 and 9999 as integers': lambda: columns(np.array([0, 1, 9999])[labels])})
