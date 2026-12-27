"""The class of a refusal and the estimate that an error stops (the step F-97).

The script has five parts. The first part prints the message of eight calls. The last of them is a call of one estimate.
In each of the others, one of several estimates has too few rows. The second part prints the class of the error of 19
calls with too little data. The third part prints the class of the error of 21 calls on a signal whose shape cannot be
read. The fourth part passes a number, None or a text in place of a signal. The fifth part runs a rigorous call whose
smallest chunks have too few rows for the estimator, with KSG, the Gaussian estimator and a network. The script runs for
about 10 seconds.

    python plan/part2/established/audit_before_release_probes/the_class_and_the_labels_of_an_error.py

OUTPUT_BEFORE (commit 7b7fcb2, before the step F-97)
Part 1. A call that one of its estimates stops.
  gaussian, 40 rows, rigorous=True
      The Gaussian estimator needs more rows than the dimensions of a row. It got 6 rows of 6 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
  ksg, 40 rows, rigorous=True
      KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 0 rows away in time (nmi.Estimator('ksg', exclusion_window=0)). 4 rows leave as few as 3 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...).
  network, 12 rows, rigorous=True
      Split(train_fraction=0.9) of 1 row is less than one row, so no row is left to train on. More data leaves training rows.
  gaussian, sweep_grid={'window_size': [1, 10]}
      The Gaussian estimator needs more rows than the dimensions of a row. It got 5 rows of 60 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
  gaussian, lag=[0, 6]
      The Gaussian estimator needs more rows than the dimensions of a row. It got 6 rows of 6 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
  gaussian, pairwise=True
      The Gaussian estimator needs more rows than the dimensions of a row. It got 2 rows of 2 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
  gaussian, conditional_mi
      The Gaussian estimator needs more rows than the dimensions of a row. It got 8 rows of 9 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
  gaussian, one estimate
      The Gaussian estimator needs more rows than the dimensions of a row. It got 5 rows of 6 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
Part 2. The signals leave too few samples, windows or rows.
  an array without a row                     ValueError
  an array without a row, ksg_mi             ValueError
  an array without a row, extract_embeddings ValueError
  a window longer than the signals           ValueError
  a window longer than the shared stretch    ValueError
  no shared stretch                          ValueError
  a hole in every window                     ValueError
  a lag longer than rows as given            ValueError
  a lag that leaves no window                ValueError
  a history longer than the signals          ValueError
  a hole in every row over time              ValueError
  offsets longer than the signals            ValueError
  a stride above the rows                    ValueError
  fewer rows than dimensions, gaussian       ValueError
  fewer rows than neighbours, ksg            ValueError
  no training row, network                   ValueError
  a temporal_lag longer than the signal      ValueError
  no circular shift                          ValueError
  more chunks than rows                      InsufficientDataError
Part 3. A signal has a shape that cannot be read.
  one value                                  DataShapeError
  one value in a record                      ValueError
  arrays of different lengths                DataShapeError
  arrays of different lengths in a record    ValueError
  parts of different shapes                  DataShapeError
  parts of different shapes in a record      ValueError
  windows in a record                        ValueError
  an array in a record of spikes             ValueError
  one axis in a function over time           DataShapeError
  windows in a function over time            ValueError
  one value in build_offset_arrays           DataShapeError
  windows in build_offset_arrays             ValueError
  rows of different numbers                  DataShapeError
  series of different lengths                ValueError
  a time stamp too few                       ValueError
  one value, ksg_mi                          ValueError
  parts of different shapes, ksg_mi          ValueError
  rows of different numbers, ksg_mi          ValueError
  other channels, extract_embeddings         ValueError
  one value, extract_embeddings              IndexError
  different shapes, extract_embeddings       ValueError
Part 4. A value is no signal.
  a number, create_dataset                   TypeError
  a number, ksg_mi                           ValueError
  a number, extract_embeddings               IndexError
  None, create_dataset                       TypeError
  None, ksg_mi                               ValueError
  None, extract_embeddings                   IndexError
  a text, create_dataset                     ValueError
  a text, build_offset_arrays                ValueError
  a text, ksg_mi                             ValueError
Part 5. The chunks of a rigorous call become too small.
  ksg, 40 rows of 2 dimensions, rigorous=True
      ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 0 rows away in time (nmi.Estimator('ksg', exclusion_window=0)). 4 rows leave as few as 3 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...).
  ksg, 40 rows of 2 dimensions, n_chunks=range(1, 9)
      0.5890 bits, is_reliable=True. Fit for this call: 2 of 36 rungs of the gamma ladder produced nothing
  gaussian, 60 rows of 6 dimensions, rigorous=True
      ValueError: The Gaussian estimator needs more rows than the dimensions of a row. It got 6 rows of 6 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
  gaussian, 60 rows of 6 dimensions, n_chunks=range(1, 9)
      1.2852 bits, is_reliable=True
  network, 40 rows of 6 dimensions, rigorous=True
      no estimate, is_reliable=False. Fit for this call: 50 of 55 rungs of the gamma ladder produced nothing

OUTPUT_AFTER (after the step F-97)
Part 1. A call that one of its estimates stops.
  gaussian, 40 rows, rigorous=True
      The estimate of n_chunks=6, chunk_id=4 cannot be made. The Gaussian estimator needs more rows than the dimensions of a row. It got 6 rows of 6 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data. Smaller values of Rigorous(n_chunks=...) give each chunk more rows.
  ksg, 40 rows, rigorous=True
      The estimate of n_chunks=9, chunk_id=4 cannot be made. KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 0 rows away in time (nmi.Estimator('ksg', exclusion_window=0)). 4 rows leave as few as 3 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...). Smaller values of Rigorous(n_chunks=...) give each chunk more rows.
  network, 12 rows, rigorous=True
      The estimate of n_chunks=7, chunk_id=5 cannot be made. Split(train_fraction=0.9) of 1 row is less than one row, so no row is left to train on. More data leaves training rows. Smaller values of Rigorous(n_chunks=...) give each chunk more rows.
  gaussian, sweep_grid={'window_size': [1, 10]}
      The estimate of window_size=10 cannot be made. The Gaussian estimator needs more rows than the dimensions of a row. It got 5 rows of 60 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
  gaussian, lag=[0, 6]
      The estimate of lag=6 cannot be made. The Gaussian estimator needs more rows than the dimensions of a row. It got 6 rows of 6 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
  gaussian, pairwise=True
      The estimate of channel_x=0, channel_y=0 cannot be made. The Gaussian estimator needs more rows than the dimensions of a row. It got 2 rows of 2 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
  gaussian, conditional_mi
      The estimate of term='mi_xw_y' cannot be made. The Gaussian estimator needs more rows than the dimensions of a row. It got 8 rows of 9 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
  gaussian, one estimate
      The Gaussian estimator needs more rows than the dimensions of a row. It got 5 rows of 6 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data.
Part 2. The signals leave too few samples, windows or rows.
  an array without a row                     InsufficientDataError
  an array without a row, ksg_mi             InsufficientDataError
  an array without a row, extract_embeddings InsufficientDataError
  a window longer than the signals           InsufficientDataError
  a window longer than the shared stretch    InsufficientDataError
  no shared stretch                          InsufficientDataError
  a hole in every window                     InsufficientDataError
  a lag longer than rows as given            InsufficientDataError
  a lag that leaves no window                InsufficientDataError
  a history longer than the signals          InsufficientDataError
  a hole in every row over time              InsufficientDataError
  offsets longer than the signals            InsufficientDataError
  a stride above the rows                    InsufficientDataError
  fewer rows than dimensions, gaussian       InsufficientDataError
  fewer rows than neighbours, ksg            InsufficientDataError
  no training row, network                   InsufficientDataError
  a temporal_lag longer than the signal      InsufficientDataError
  no circular shift                          InsufficientDataError
  more chunks than rows                      InsufficientDataError
Part 3. A signal has a shape that cannot be read.
  one value                                  DataShapeError
  one value in a record                      DataShapeError
  arrays of different lengths                DataShapeError
  arrays of different lengths in a record    DataShapeError
  parts of different shapes                  DataShapeError
  parts of different shapes in a record      DataShapeError
  windows in a record                        DataShapeError
  an array in a record of spikes             DataShapeError
  one axis in a function over time           DataShapeError
  windows in a function over time            DataShapeError
  one value in build_offset_arrays           DataShapeError
  windows in build_offset_arrays             DataShapeError
  rows of different numbers                  DataShapeError
  series of different lengths                DataShapeError
  a time stamp too few                       DataShapeError
  one value, ksg_mi                          DataShapeError
  parts of different shapes, ksg_mi          DataShapeError
  rows of different numbers, ksg_mi          DataShapeError
  other channels, extract_embeddings         DataShapeError
  one value, extract_embeddings              DataShapeError
  different shapes, extract_embeddings       DataShapeError
Part 4. A value is no signal.
  a number, create_dataset                   TypeError
  a number, ksg_mi                           TypeError
  a number, extract_embeddings               TypeError
  None, create_dataset                       TypeError
  None, ksg_mi                               TypeError
  None, extract_embeddings                   TypeError
  a text, create_dataset                     TypeError
  a text, build_offset_arrays                TypeError
  a text, ksg_mi                             TypeError
Part 5. The chunks of a rigorous call become too small.
  ksg, 40 rows of 2 dimensions, rigorous=True
      InsufficientDataError: The estimate of n_chunks=9, chunk_id=4 cannot be made. KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 0 rows away in time (nmi.Estimator('ksg', exclusion_window=0)). 4 rows leave as few as 3 such rows. Give the call more rows, or a smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...). Smaller values of Rigorous(n_chunks=...) give each chunk more rows.
  ksg, 40 rows of 2 dimensions, n_chunks=range(1, 9)
      0.5890 bits, is_reliable=True. Fit for this call: 2 of 36 rungs of the gamma ladder produced nothing
  gaussian, 60 rows of 6 dimensions, rigorous=True
      InsufficientDataError: The estimate of n_chunks=9, chunk_id=6 cannot be made. The Gaussian estimator needs more rows than the dimensions of a row. It got 6 rows of 6 dimensions, so their covariance is singular and the ridge alone would decide the value. Use fewer channels, a shorter window or more data. Smaller values of Rigorous(n_chunks=...) give each chunk more rows.
  gaussian, 60 rows of 6 dimensions, n_chunks=range(1, 9)
      1.2852 bits, is_reliable=True
  network, 40 rows of 6 dimensions, rigorous=True
      no estimate, is_reliable=False. Fit for this call: 50 of 55 rungs of the gamma ladder produced nothing
"""
import os
import tempfile
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi.data import build_offset_arrays, create_dataset
from neural_mi.estimators import ksg_mi

rng = np.random.default_rng(0)
x = rng.normal(size=(400, 3))
y = x + rng.normal(size=(400, 3))
CLOCK = np.arange(400) / 100
QUIET = dict(show_progress=False, seed=0)
GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), **QUIET)
KSG = dict(estimator=nmi.Estimator('ksg'), **QUIET)
NETWORK = dict(training=nmi.Training(max_epochs=1), device='cpu', **QUIET)
SPEC = {'A': [('x', -30)], 'B': [('x', 0)]}


def clock(data, shift=0.0):
    return nmi.Continuous(data, timestamps=CLOCK[:len(data)] + shift)


def embeddings_of(rows):
    """The embeddings of ``rows`` under a network that was trained on rows of 3 channels and saved."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'network.pt')
        nmi.mi(x, y, output=nmi.Output(save_best_model_path=path), **NETWORK)
        return nmi.extract_embeddings(path, rows, y)


def without_every_fifth_sample(data):
    kept = np.arange(len(data)) % 5 != 0
    return nmi.Continuous(data[kept], timestamps=CLOCK[:len(data)][kept])


SEVERAL = {
    'gaussian, 40 rows, rigorous=True': lambda: nmi.mi(x[:40], y[:40], rigorous=True, **GAUSSIAN),
    'ksg, 40 rows, rigorous=True': lambda: nmi.mi(x[:40], y[:40], rigorous=True, **KSG),
    'network, 12 rows, rigorous=True': lambda: nmi.mi(x[:12], y[:12], rigorous=True, **NETWORK),
    "gaussian, sweep_grid={'window_size': [1, 10]}": lambda: nmi.mi(
        x[:60], y[:60], sweep_grid={'window_size': [1, 10]}, **GAUSSIAN),
    'gaussian, lag=[0, 6]': lambda: nmi.mi(x[:12], y[:12], lag=[0, 6], **GAUSSIAN),
    'gaussian, pairwise=True': lambda: nmi.mi(x[:2], y[:2], pairwise=True, **GAUSSIAN),
    'gaussian, conditional_mi': lambda: nmi.conditional_mi(x[:8], y[:8], given=x[8:16], **GAUSSIAN),
    'gaussian, one estimate': lambda: nmi.mi(x[:5], y[:5], **GAUSSIAN),
}
TOO_LITTLE = {
    'an array without a row': lambda: nmi.mi(x[:0], y, **GAUSSIAN),
    'an array without a row, ksg_mi': lambda: ksg_mi(x[:0], y[:0]),
    'an array without a row, extract_embeddings': lambda: embeddings_of(x[:0]),
    'a window longer than the signals': lambda: nmi.mi(x[:8], y[:8], window_size=20, **GAUSSIAN),
    'a window longer than the shared stretch': lambda: nmi.mi(
        clock(x[:60]), clock(y[:60], 0.5), window_size=0.2, **GAUSSIAN),
    'no shared stretch': lambda: nmi.mi(clock(x[:60]), clock(y[:60], 1.0), window_size=0.2, **GAUSSIAN),
    'a hole in every window': lambda: nmi.mi(without_every_fifth_sample(x), clock(y), window_size=0.1, **GAUSSIAN),
    'a lag longer than rows as given': lambda: nmi.mi(x[:40], y[:40], lag=40, **GAUSSIAN),
    'a lag that leaves no window': lambda: nmi.mi(x[:40], y[:40], lag=38, window_size=5, **GAUSSIAN),
    'a history longer than the signals': lambda: nmi.transfer_entropy(
        source=x[:8], target=y[:8], history_window=20, **GAUSSIAN),
    'a hole in every row over time': lambda: nmi.active_information_storage(
        without_every_fifth_sample(x), history_window=10, **GAUSSIAN),
    'offsets longer than the signals': lambda: build_offset_arrays({'x': x[:20]}, SPEC),
    'a stride above the rows': lambda: nmi.transfer_entropy(
        source=x[:20], target=y[:20], history_window=1, stride=50, **GAUSSIAN),
    'fewer rows than dimensions, gaussian': lambda: nmi.mi(x[:5], y[:5], **GAUSSIAN),
    'fewer rows than neighbours, ksg': lambda: nmi.mi(x[:4], y[:4], **KSG),
    'no training row, network': lambda: nmi.mi(x[:1], y[:1], **NETWORK),
    'a temporal_lag longer than the signal': lambda: nmi.dimensionality(
        x[:20], channel_split_method='lagged', temporal_lag=20, **NETWORK),
    'no circular shift': lambda: nmi.mi(
        x[:9, :1], y[:9, :1], permutation=nmi.Permutation(n_permutations=2, min_shift_fraction=0.45), **KSG),
    'more chunks than rows': lambda: nmi.mi(x[:9], y[:9], rigorous=True, **GAUSSIAN),
}
WINDOWS, UNEVEN, TRAINS = np.zeros((400, 3, 5)), [np.zeros((400, 2)), np.zeros((400, 1))], [CLOCK[:30], CLOCK[:40]]
SHAPES = {
    'one value': lambda: create_dataset(np.array(3.0), window_size=5),
    'one value in a record': lambda: create_dataset(nmi.Continuous(np.array(3.0)), window_size=5),
    'arrays of different lengths': lambda: create_dataset(TRAINS, window_size=5),
    'arrays of different lengths in a record': lambda: create_dataset(nmi.Continuous(TRAINS), window_size=5),
    'parts of different shapes': lambda: create_dataset(UNEVEN, window_size=5),
    'parts of different shapes in a record': lambda: create_dataset(nmi.Continuous(UNEVEN), window_size=5),
    'windows in a record': lambda: create_dataset(nmi.Continuous(WINDOWS), window_size=5),
    'an array in a record of spikes': lambda: create_dataset(nmi.Spikes(x), window_size=5),
    'one axis in a function over time': lambda: nmi.active_information_storage(x[:, 0], history_window=1, **GAUSSIAN),
    'windows in a function over time': lambda: nmi.active_information_storage(WINDOWS, history_window=1, **GAUSSIAN),
    'one value in build_offset_arrays': lambda: build_offset_arrays({'x': np.array(3.0)}, SPEC),
    'windows in build_offset_arrays': lambda: build_offset_arrays({'x': WINDOWS}, SPEC),
    'rows of different numbers': lambda: create_dataset(x[:50], y[:40]),
    'series of different lengths': lambda: build_offset_arrays({'x': x[:50], 'y': y[:40]}, SPEC),
    'a time stamp too few': lambda: create_dataset(nmi.Continuous(x, timestamps=CLOCK[1:]), window_size=5),
    'one value, ksg_mi': lambda: ksg_mi(np.array(3.0), y),
    'parts of different shapes, ksg_mi': lambda: ksg_mi(UNEVEN, y),
    'rows of different numbers, ksg_mi': lambda: ksg_mi(x[:300], y),
    'other channels, extract_embeddings': lambda: embeddings_of(x[:, :1]),
    'one value, extract_embeddings': lambda: embeddings_of(np.array(3.0)),
    'different shapes, extract_embeddings': lambda: embeddings_of(UNEVEN),
}
NO_SIGNALS = {
    'a number, create_dataset': lambda: create_dataset(3.0),
    'a number, ksg_mi': lambda: ksg_mi(3.0, y),
    'a number, extract_embeddings': lambda: embeddings_of(3.0),
    'None, create_dataset': lambda: create_dataset(None),
    'None, ksg_mi': lambda: ksg_mi(None, y),
    'None, extract_embeddings': lambda: embeddings_of(None),
    'a text, create_dataset': lambda: create_dataset('spikes.npy'),
    'a text, build_offset_arrays': lambda: build_offset_arrays({'x': 'spikes.npy'}, SPEC),
    'a text, ksg_mi': lambda: ksg_mi('spikes.npy', y),
}
UP_TO_8 = nmi.Rigorous(n_chunks=range(1, 9))
SMALL_CHUNKS = {
    'ksg, 40 rows of 2 dimensions, rigorous=True': lambda: nmi.mi(x[:40, :1], y[:40, :1], rigorous=True, **KSG),
    'ksg, 40 rows of 2 dimensions, n_chunks=range(1, 9)': lambda: nmi.mi(
        x[:40, :1], y[:40, :1], rigorous=UP_TO_8, **KSG),
    'gaussian, 60 rows of 6 dimensions, rigorous=True': lambda: nmi.mi(x[:60], y[:60], rigorous=True, **GAUSSIAN),
    'gaussian, 60 rows of 6 dimensions, n_chunks=range(1, 9)': lambda: nmi.mi(
        x[:60], y[:60], rigorous=UP_TO_8, **GAUSSIAN),
    'network, 40 rows of 6 dimensions, rigorous=True': lambda: nmi.mi(x[:40], y[:40], rigorous=True, **NETWORK),
}


def refusal(call):
    """The class and the text of the error of ``call()``."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            call()
        except Exception as error:
            return type(error).__name__, str(error)
    return 'runs', ''


def outcome(call):
    """The estimate of ``call()`` with its verdict, or the error that stops it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            result = call()
        except Exception as error:
            return f"{type(error).__name__}: {error}"
    left_out = [str(m.message).split(' and are left out')[0] for m in caught
                if 'produced nothing and' in str(m.message)]
    value = 'no estimate' if result.estimate is None else f"{result.estimate:.4f} bits"
    return '. '.join([f"{value}, is_reliable={result.get('is_reliable')}", *left_out])


if __name__ == '__main__':
    print("Part 1. A call that one of its estimates stops.")
    for name, call in SEVERAL.items():
        print(f"  {name}\n      {refusal(call)[1]}")
    print("Part 2. The signals leave too few samples, windows or rows.")
    for name, call in TOO_LITTLE.items():
        print(f"  {name:42s} {refusal(call)[0]}")
    print("Part 3. A signal has a shape that cannot be read.")
    for name, call in SHAPES.items():
        print(f"  {name:42s} {refusal(call)[0]}")
    print("Part 4. A value is no signal.")
    for name, call in NO_SIGNALS.items():
        print(f"  {name:42s} {refusal(call)[0]}")
    print("Part 5. The chunks of a rigorous call become too small.")
    for name, call in SMALL_CHUNKS.items():
        print(f"  {name}\n      {outcome(call)}")
