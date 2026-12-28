"""The forms of a signal: one signal as an array and in every other form, in each place that takes a signal.

Part 1 gives 400 samples as an array, a list, a tuple, a list of arrays, a list of tensors, a table of pandas and a
memory view to 32 calls. It counts the calls whose value and whose messages are those of the array. Part 2 gives one
channel as a column, as an array of one axis and as a list. Part 3 gives dates and durations as time stamps. Part 4 gives
a masked array. Part 5 compares the values for an array in the order of Fortran and for a table with those for the plain
array.

Run it from the root of the repository:
    python plan/part2/established/audit_before_release_probes/the_forms_of_a_signal.py

OUTPUT BEFORE THE STEP F-107
1. The calls whose value and whose messages are those of the array
   mi, rows of x: other for tuple, table, memory view
   mi, rows of y: other for tuple, table, memory view
   mi, rows with a transform: other for list, tuple, list of arrays, list of tensors, table, memory view
   mi, window: other for list, tuple, list of arrays, list of tensors, table, memory view
   mi, network: other for tuple, table, memory view
   mi, network and window: other for list, tuple, list of arrays, list of tensors, table, memory view
   mi, rows of three axes: other for tuple, memory view
   mi, records: other for tuple, table, memory view
   mi, records with time stamps: other for tuple, table, memory view
   mi, permutation test: other for tuple, table, memory view
   mi, pairs: other for tuple, table, memory view
   mi, pairs of one signal: other for tuple, table, memory view
   mi, pairs and window: other for list, tuple, list of arrays, list of tensors, table, memory view
   mi, one channel, rows: other for list, tuple, list of arrays, list of tensors, table, memory view
   mi, one channel, window: other for list, tuple, list of arrays, list of tensors, table, memory view
   mi, one channel, records: other for table
   conditional_mi, given: other for tuple, table, memory view
   interaction_information: other for tuple, table, memory view
   transfer_entropy: other for list, tuple, list of arrays, list of tensors, table, memory view
   transfer_entropy, records: other for tuple, table, memory view
   transfer_entropy, one channel: other for list, tuple, list of arrays, list of tensors, table, memory view
   active_information_storage: other for list, tuple, list of arrays, list of tensors, table, memory view
   custom_quantity: other for list, tuple, list of arrays, list of tensors, table, memory view
   dimensionality: other for tuple, table, memory view
   coding_precision: other for list, tuple, list of arrays, list of tensors, table, memory view
   create_dataset, rows: other for tuple
   create_dataset, window: other for list, tuple, list of arrays, list of tensors
   extract_embeddings: other for tuple, table
   80 the same, 112 other
2. One channel as a column | as an array of one axis | as a list
   mi, rows: 0.5737 | DataShapeError | IndexError
   mi, window_size=1: 0.5737 | 0.5737 | ValueError
   mi, window_size=3: 1.8060 | 1.8060 | ValueError
   conditional_mi, rows: 0.5737 | DataShapeError | IndexError
   conditional_mi, window_size=3: 1.8261 | 1.8261 | ValueError
   interaction_information, rows: 0.0000 | DataShapeError | IndexError
   transfer_entropy: 0.0055 | DataShapeError | 0.0055
   conditional_transfer_entropy: 0.0058 | DataShapeError | 0.0058
   active_information_storage: 0.0017 | DataShapeError | 0.0017
   mi_rate: 0.5792 | DataShapeError | 0.5792
   custom_quantity: 0.5777 | DataShapeError | 0.5777
   gaussian_mi: 0.3977 | 0.3977 | 0.3977
   ksg_mi: 0.4330 | 0.4330 | 0.4330
   build_offset_arrays: (399, 1, 2) | (399, 1, 2) | (399, 1, 2)
   create_dataset, rows: (400, 1, 1) | (400,) | (400,)
   create_dataset, window_size=3: (132, 1, 3) | (132, 1, 3) | ValueError
3. The time stamps of 1000 samples at 10 Hz, window_size=1.0
   seconds: 13.7138 bits from 99 windows
   an index of dates: 0.9901 bits from 1000 windows
   an array of dates: 0.9901 bits from 1000 windows
   durations: 0.9901 bits from 1000 windows
   the seconds from the first date: 13.7138 bits from 99 windows
4. One value of 1e10 in 400 rows of two channels
   the array before the value is set: 1.1264
   the array with the value: 0.5525
   the array with the value under a mask: 0.5525
5. The largest difference from the value of the plain array
   an array in the order of Fortran: 3.0e-08 in the embeddings, 1.5e-13 nats in gaussian_cmi
   a table: 3.0e-08 in the embeddings, 1.5e-13 nats in gaussian_cmi
OUTPUT AFTER THE STEP F-107
1. The calls whose value and whose messages are those of the array
   mi, one channel, rows: other for table
   transfer_entropy, one channel: other for table
   190 the same, 2 other
2. One channel as a column | as an array of one axis | as a list
   mi, rows: 0.5737 | DataShapeError | DataShapeError
   mi, window_size=1: 0.5737 | 0.5737 | 0.5737
   mi, window_size=3: 1.8060 | 1.8060 | 1.8060
   conditional_mi, rows: 0.5737 | DataShapeError | DataShapeError
   conditional_mi, window_size=3: 1.8261 | 1.8261 | 1.8261
   interaction_information, rows: 0.0000 | DataShapeError | DataShapeError
   transfer_entropy: 0.0055 | DataShapeError | DataShapeError
   conditional_transfer_entropy: 0.0058 | DataShapeError | DataShapeError
   active_information_storage: 0.0017 | DataShapeError | DataShapeError
   mi_rate: 0.5792 | DataShapeError | DataShapeError
   custom_quantity: 0.5777 | DataShapeError | DataShapeError
   gaussian_mi: 0.3977 | 0.3977 | 0.3977
   ksg_mi: 0.4330 | 0.4330 | 0.4330
   build_offset_arrays: (399, 1, 2) | (399, 1, 2) | (399, 1, 2)
   create_dataset, rows: (400, 1, 1) | (400,) | (400,)
   create_dataset, window_size=3: (132, 1, 3) | (132, 1, 3) | (132, 1, 3)
3. The time stamps of 1000 samples at 10 Hz, window_size=1.0
   seconds: 13.7138 bits from 99 windows
   an index of dates: ValueError: nmi.Continuous(timestamps=...) of `x` must be an array of one time for each sample, as a real number.
   an array of dates: ValueError: nmi.Continuous(timestamps=...) of `x` must be an array of one time for each sample, as a real number.
   durations: ValueError: nmi.Continuous(timestamps=...) of `x` must be an array of one time for each sample, as a real number.
   the seconds from the first date: 13.7138 bits from 99 windows
4. One value of 1e10 in 400 rows of two channels
   the array before the value is set: 1.1264
   the array with the value: 0.5525
   the array with the value under a mask: 0.5525
5. The largest difference from the value of the plain array
   an array in the order of Fortran: 0.0e+00 in the embeddings, 0.0e+00 nats in gaussian_cmi
   a table: 0.0e+00 in the embeddings, 0.0e+00 nats in gaussian_cmi
"""
import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import torch

import neural_mi as nmi
from neural_mi.data import create_dataset
from neural_mi.data.offsets import build_offset_arrays

nmi.set_verbosity('error')
rng = np.random.default_rng(0)
N = 400
X = rng.normal(size=(N, 2))
Y = X + rng.normal(size=(N, 2))
W = rng.normal(size=(N, 1))
T = np.arange(N) / 10
G = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
NET = dict(training=nmi.Training(max_epochs=1), model=nmi.Model(hidden_dim=8, embedding_dim=2), device='cpu',
           show_progress=False, seed=0)
COPULA = nmi.Preprocessing(channel_transform='copula')
TRIALS = nmi.Permutation(n_permutations=3, warn_permutations_below=1)
SPEC = {'A': [('x', -1), ('x', 0)], 'B': [('y', 0)]}
FORMS = {
    'array': lambda v: v,
    'list': lambda v: v.tolist(),
    'tuple': lambda v: tuple(map(tuple, v.tolist())) if v.ndim > 1 else tuple(v.tolist()),
    'list of arrays': lambda v: list(v),
    'list of tensors': lambda v: [torch.tensor(row) for row in v],
    'table': lambda v: pd.DataFrame(v) if v.ndim <= 2 else v.tolist(),
    'memory view': lambda v: memoryview(np.ascontiguousarray(v)),
}


def said(call):
    """The value of a call, or its error, and the texts of its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        torch.set_warn_always(True)
        try:
            value = call()
        except Exception as error:
            value = f'{type(error).__name__}: {" ".join(str(error).split())}'
    return value, sorted({str(w.message) for w in caught})


def matrix(result):
    return result.details[0]['estimate_matrix'].tolist()


def means(result):
    return result.dataframe['estimate_mean'].tolist()


NET_PATH = os.path.join(tempfile.mkdtemp(), 'net.pt')
said(lambda: nmi.mi(X, Y, output=nmi.Output(save_best_model_path=NET_PATH), **NET))
continuous, labels = nmi.Continuous, nmi.Categorical
CALLS = {
    'mi, rows of x': lambda f: nmi.mi(f(X), Y, **G).estimate,
    'mi, rows of y': lambda f: nmi.mi(X, f(Y), **G).estimate,
    'mi, rows with a transform': lambda f: nmi.mi(f(X ** 3), Y, preprocessing=COPULA, **G).estimate,
    'mi, window': lambda f: nmi.mi(f(X), f(Y), window_size=3, **G).estimate,
    'mi, network': lambda f: nmi.mi(f(X), f(Y), **NET).estimate,
    'mi, network and window': lambda f: nmi.mi(f(X), f(Y), window_size=3, **NET).estimate,
    'mi, rows of three axes': lambda f: nmi.mi(f(X[:, :, None]), Y, **G).estimate,
    'mi, records': lambda f: nmi.mi(continuous(f(X)), continuous(f(Y)), window_size=3, **G).estimate,
    'mi, records with time stamps': lambda f: nmi.mi(continuous(f(X), timestamps=T), continuous(f(Y), timestamps=T),
                                                     window_size=.3, **G).estimate,
    'mi, labels': lambda f: nmi.mi(labels(f((X[:, 0] > 0).astype(int))), continuous(Y), window_size=2, **G).estimate,
    'mi, permutation test': lambda f: nmi.mi(f(X), f(Y), permutation=TRIALS, **G).details[0]['null_distribution'],
    'mi, pairs': lambda f: matrix(nmi.mi(f(X), f(Y), pairwise=True, **G)),
    'mi, pairs of one signal': lambda f: matrix(nmi.mi(f(X), pairwise=True, **G)),
    'mi, pairs and window': lambda f: matrix(nmi.mi(f(X), pairwise=True, window_size=3, **G)),
    'mi, one channel, rows': lambda f: nmi.mi(f(X[:, 0]), f(Y[:, 0]), **G).estimate,
    'mi, one channel, window': lambda f: nmi.mi(f(X[:, 0]), f(Y[:, 0]), window_size=3, **G).estimate,
    'mi, one channel, records': lambda f: nmi.mi(continuous(f(X[:, 0])), continuous(f(Y[:, 0])), window_size=3,
                                                 **G).estimate,
    'conditional_mi, given': lambda f: nmi.conditional_mi(X, Y, given=f(W), **G).estimate,
    'interaction_information': lambda f: nmi.interaction_information(f(X), f(Y), f(W), **G).estimate,
    'transfer_entropy': lambda f: nmi.transfer_entropy(source=f(X), target=f(Y), history_window=2, **G).estimate,
    'transfer_entropy, records': lambda f: nmi.transfer_entropy(source=continuous(f(X)), target=continuous(f(Y)),
                                                                history_window=2, **G).estimate,
    'transfer_entropy, one channel': lambda f: nmi.transfer_entropy(source=f(X[:, 0]), target=f(Y[:, 0]),
                                                                    history_window=2, **G).estimate,
    'active_information_storage': lambda f: nmi.active_information_storage(f(X), history_window=2, **G).estimate,
    'custom_quantity': lambda f: nmi.custom_quantity({'x': f(X), 'y': f(Y)}, SPEC, **G).estimate,
    'dimensionality': lambda f: means(nmi.dimensionality(f(X), f(Y), embedding_dims=[1, 2], n_restarts=1, **NET)),
    'coding_precision': lambda f: means(nmi.coding_precision(f(X), f(Y), window_size=2, corruption_levels=[0.1, 1.0],
                                                             n_noise_draws=2, **NET)),
    'create_dataset, rows': lambda f: create_dataset(f(X), f(Y)).x_data.tolist(),
    'create_dataset, window': lambda f: create_dataset(f(X), f(Y), window_size=3).x_data.tolist(),
    'create_dataset, record': lambda f: create_dataset(continuous(f(X)), window_size=3).x_data.tolist(),
    'build_offset_arrays': lambda f: build_offset_arrays({'x': f(X), 'y': f(Y)}, SPEC)[0].tolist(),
    'extract_embeddings': lambda f: [z.tolist() for z in nmi.extract_embeddings(NET_PATH, f(X), f(Y))],
    'ksg_mi': lambda f: nmi.estimators.ksg.ksg_mi(f(X), f(Y)),
}

# The calls of part 2. a, b and c are the signals of one channel.
ONE_CHANNEL = {
    'mi, rows': lambda a, b, c: nmi.mi(a, b, **G).estimate,
    'mi, window_size=1': lambda a, b, c: nmi.mi(a, b, window_size=1, **G).estimate,
    'mi, window_size=3': lambda a, b, c: nmi.mi(a, b, window_size=3, **G).estimate,
    'conditional_mi, rows': lambda a, b, c: nmi.conditional_mi(a, b, given=c, **G).estimate,
    'conditional_mi, window_size=3': lambda a, b, c: nmi.conditional_mi(a, b, given=c, window_size=3, **G).estimate,
    'interaction_information, rows': lambda a, b, c: nmi.interaction_information(a, b, c, **G).estimate,
    'transfer_entropy': lambda a, b, c: nmi.transfer_entropy(source=a, target=b, history_window=2, **G).estimate,
    'conditional_transfer_entropy': lambda a, b, c: nmi.conditional_transfer_entropy(source=a, target=b, given=c,
                                                                                     history_window=2, **G).estimate,
    'active_information_storage': lambda a, b, c: nmi.active_information_storage(a, history_window=2, **G).estimate,
    'mi_rate': lambda a, b, c: nmi.mi_rate(a, b, history_window=2, half_window_x=1, **G).estimate,
    'custom_quantity': lambda a, b, c: nmi.custom_quantity({'x': a, 'y': b}, SPEC, **G).estimate,
    'gaussian_mi': lambda a, b, c: nmi.estimators.gaussian.gaussian_mi(a, b),
    'ksg_mi': lambda a, b, c: nmi.estimators.ksg.ksg_mi(a, b),
    'build_offset_arrays': lambda a, b, c: tuple(build_offset_arrays({'x': a, 'y': b}, SPEC)[0].shape),
    'create_dataset, rows': lambda a, b, c: tuple(create_dataset(a, b).x_data.shape),
    'create_dataset, window_size=3': lambda a, b, c: tuple(create_dataset(a, b, window_size=3).x_data.shape),
}


def short(value):
    """A value of a call on one line: a number, a shape or the kind of the error."""
    return f'{value:.4f}' if isinstance(value, float) else value.split(':')[0] if isinstance(value, str) else str(value)


if __name__ == '__main__':
    print('1. The calls whose value and whose messages are those of the array')
    same = other = 0
    for name, call in CALLS.items():
        base = said(lambda: call(FORMS['array']))
        differs = [form for form, make in FORMS.items() if form != 'array' and said(lambda: call(make)) != base]
        same, other = same + len(FORMS) - 1 - len(differs), other + len(differs)
        if differs:
            print(f"   {name}: other for {', '.join(differs)}")
    print(f'   {same} the same, {other} other')

    print('2. One channel as a column | as an array of one axis | as a list')
    one = [X[:, 0], Y[:, 0], W[:, 0]]
    for name, call in ONE_CHANNEL.items():
        values = [said(lambda: call(*map(form, one)))[0]
                  for form in (lambda v: v[:, None], lambda v: v, np.ndarray.tolist)]
        print(f'   {name}: ' + ' | '.join(map(short, values)))

    print('3. The time stamps of 1000 samples at 10 Hz, window_size=1.0')
    a = rng.normal(size=(1000, 2))
    b = a + rng.normal(size=(1000, 2))
    days = pd.date_range('2026-01-01', periods=1000, freq='100ms')
    clocks = {'seconds': np.arange(1000) / 10, 'an index of dates': days, 'an array of dates': days.to_numpy(),
              'durations': pd.timedelta_range('0s', periods=1000, freq='100ms'),
              'the seconds from the first date': (days - days[0]) / np.timedelta64(1, 's')}
    for name, clock in clocks.items():
        result = said(lambda: nmi.mi(continuous(a, timestamps=clock), continuous(b, timestamps=clock), window_size=1.0,
                                     **G))[0]
        print(f'   {name}: ' + (result.split(' It is ')[0] if isinstance(result, str) else
                                f"{result.estimate:.4f} bits from {result.get('n_windows_built')} windows"))

    print('4. One value of 1e10 in 400 rows of two channels')
    far = X.copy()
    far[5, 0] = 1e10
    for name, v in {'the array before the value is set': X, 'the array with the value': far,
                    'the array with the value under a mask': np.ma.masked_greater(far, 1e9)}.items():
        print(f'   {name}: {short(said(lambda: nmi.mi(v, Y, **G).estimate)[0])}')

    print('5. The largest difference from the value of the plain array')
    given = rng.normal(size=(N, 5))
    for name, make in {'an array in the order of Fortran': np.asfortranarray, 'a table': pd.DataFrame}.items():
        zs = [nmi.extract_embeddings(NET_PATH, f(X), Y)[0] for f in (np.asarray, make)]
        ts = [nmi.estimators.gaussian.gaussian_cmi(f(given[:, :2]), f(given[:, 2:4]), f(given))
              for f in (np.asarray, make)]
        print(f'   {name}: {np.abs(zs[0] - zs[1]).max():.1e} in the embeddings, {abs(ts[0] - ts[1]):.1e} nats in '
              f'gaussian_cmi')
