"""The small points that wait for the owner, each on one measured case.

The points are those of the part "The points that wait for the owner" of `plan/part2/7_audit_before_release.md`. The
number of a point is its number in that part. The point 8 (the number of workers) has a script of its own,
`the_threads_of_a_worker.py`.

Run it from the root of the repository:
    python plan/part2/established/audit_before_release_probes/the_small_points_that_wait.py

OUTPUT of 27 Dec 2026 after the step F-112
Point 1. The windows of 3 s with a step of 1 s in a recording from 0 to 10 s
   samples: 7 windows, the last one from 6 to 9 s
   labels: 7 windows, the last one from 6 to 9 s
   spike times, duration=10: 9 windows, the last one from 8 to 11 s
   spikes in bins, duration=10: 9 windows, the last one from 8 to 11 s
   spike times up to 10 s, no duration: 9 windows, the last one from 8 to 11 s
Point 2. The curve of coding_precision for a signal that is 0 in half of its samples
   noise, the signal: 1.25 bits at 0, 1.25 bits at 0.1, 1.10 bits at 0.5, 0.66 bits at 1
   noise, the signal plus 0.000001: 1.25 bits at 0, 1.20 bits at 0.1, 0.40 bits at 0.5, 0.00 bits at 1
   rounding, the signal: 1.25 bits at 0, 1.25 bits at 0.1, 1.20 bits at 0.5, 0.95 bits at 1
   rounding, the signal plus 0.000001: 1.25 bits at 0, 1.11 bits at 0.1, 0.00 bits at 0.5, 0.00 bits at 1
Point 5. extract_embeddings(path, x, y, model=...) on a network that was saved with the default settings
   the standard deviation of the embeddings is 0.107
   activation='tanh': an embedding changes by up to 0.849, 0 warnings
   hidden_dim=8: RuntimeError: Error(s) in loading state_dict for SeparableCritic:, 0 warnings
Point 6. A random split leaves 128, 129 and 130 training rows, and a batch has 128 rows
   143 rows: infonce 0.0088 bits, smile 0.0088 bits, tuba 0.0088 bits, infonce with batch norm 0.0185 bits
   144 rows: infonce 0.0137 bits, smile no estimate, tuba no estimate, infonce with batch norm ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 64])
   145 rows: infonce 0.0137 bits, smile 0.0110 bits, tuba 0.0110 bits, infonce with batch norm 0.0627 bits
Point 34. custom_quantity with a signal that no group of the spec reads
   x and y: 1.2026 bits
   x, y and 300 samples of w: 1.1940 bits
Point 38. A grid over the learning rate. At 1e12 every network fails to train
   plain call: nan bits, 1.0 of 1.0 repeats counted as failed
   rigorous call: 0.0 bits, 0.0 of 1.0 repeats counted as failed
Point 40. One value of 1e10 in 400 rows of two channels
   the data before the value was set: 1.7403 bits
   the value in the data: 0.8609 bits
   the value masked: 0.8609 bits
   the value replaced by NaN: ValueError: `x` holds 1 value that is NaN or infinite, in channel 0. Remove or fill each such value before the call.
Point 41. Two arrays of 400 numbers
   nmi.mi(x, y): DataShapeError: `x` holds the rows of the call as given, of shape (samples, channels) or (samples, channels, window). It is a 
   nmi.mi(x[:, None], y[:, None]): 0.5573 bits
   nmi.mi(x, y, window_size=1): 0.5573 bits
   nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=1): 0.5573 bits
   nmi.transfer_entropy(source=x, target=y, history_window=2): DataShapeError: `source` is a 1-D array. A function over time reads a plain array as a series of shape (n_samples, n_channels)
   the same with nmi.Continuous: 0.0015 bits
   nmi.estimators.gaussian_mi(x, y): 0.5573 bits

OUTPUT of 28 Dec 2026 after the step F-124. Every line that is not listed is the same. The folder of the saved
network is written as ... here.
Point 1. The windows of 3 s with a step of 1 s in a recording from 0 to 10 s
   spike times, duration=10: 7 windows, the last one from 6 to 9 s
   spikes in bins, duration=10: 7 windows, the last one from 6 to 9 s
   spike times up to 10 s, no duration: 6 windows, the last one from 5 to 8 s
Point 2. The curve of coding_precision for a signal that is 0 in half of its samples
   noise, the signal: 1.25 bits at 0, 1.20 bits at 0.1, 0.41 bits at 0.5, 0.00 bits at 1
   rounding, the signal: 1.25 bits at 0, 1.11 bits at 0.1, 0.00 bits at 0.5, 0.00 bits at 1
Point 5. extract_embeddings(path, x, y, model=...) on a network that was saved with the default settings
   activation='tanh': ValueError: The network of '.../network.pt' was trained with acti, 0 warnings
   hidden_dim=8: ValueError: The network of '.../network.pt' was trained with hidd, 0 warnings
Point 6. A random split leaves 128, 129 and 130 training rows, and a batch has 128 rows
   144 rows: infonce 0.0075 bits, smile 0.0076 bits, tuba 0.0076 bits, infonce with batch norm 0.0144 bits
Point 34. custom_quantity with a signal that no group of the spec reads
   x, y and 300 samples of w: 1.2026 bits
Point 40. One value of 1e10 in 400 rows of two channels
   the value masked: ValueError: `x` holds 1 value that is NaN, infinite or masked, in channel 0. Remove or fill each such value before the cal
   the value replaced by NaN: ValueError: `x` holds 1 value that is NaN, infinite or masked, in channel 0. Remove or fill each such value before the cal
Point 41. Two arrays of 400 numbers
   nmi.mi(x, y): 0.5573 bits
   nmi.transfer_entropy(source=x, target=y, history_window=2): 0.0015 bits
"""
import os
import tempfile
import warnings

import numpy as np

import neural_mi as nmi

nmi.set_verbosity('error')
CALL = dict(seed=0, show_progress=False)
GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), **CALL)
NETWORK = dict(device='cpu', **CALL)


def said(call):
    """The result of a call, or the text of its error, with the texts of its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            result = call()
        except Exception as error:
            result = f'{type(error).__name__}: {str(error).splitlines()[0][:110]}'
    return result, [str(warning.message) for warning in caught]


def value(call):
    result, _ = said(call)
    return result if isinstance(result, str) else 'no estimate' if result.estimate is None else f'{result.estimate:.4f} bits'


def the_end_of_a_recording():
    print('Point 1. The windows of 3 s with a step of 1 s in a recording from 0 to 10 s')
    rng = np.random.default_rng(0)
    clock = np.arange(1000) / 100
    spikes = np.append(np.sort(rng.uniform(0, 12, 600)), 0.0)
    spikes.sort()
    signals = {
        'samples': nmi.Continuous(rng.normal(size=(1000, 1)), timestamps=clock),
        'labels': nmi.Categorical(rng.integers(0, 3, (1000, 1)), timestamps=clock),
        'spike times, duration=10': nmi.Spikes([spikes], duration=10),
        'spikes in bins, duration=10': nmi.Spikes([spikes], duration=10, bin_size=0.1),
        'spike times up to 10 s, no duration': nmi.Spikes([spikes[spikes < 10]])}
    for name, signal in signals.items():
        rows, _ = said(lambda: nmi.data.create_dataset(signal, window_size=3, step_size=1))
        starts = np.asarray(rows.window_times)
        print(f'   {name}: {len(starts)} windows, the last one from {starts[-1]:.0f} to {starts[-1] + 3:.0f} s')


def the_value_zero():
    print('Point 2. The curve of coding_precision for a signal that is 0 in half of its samples')
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(4000, 1))
    x = np.maximum(latent + 0.2 * rng.normal(size=(4000, 1)), 0)
    y = latent + 0.2 * rng.normal(size=(4000, 1))
    for method in ('noise', 'rounding'):
        for name, signal in (('the signal', x), ('the signal plus 0.000001', x + 1e-6)):
            result, _ = said(lambda: nmi.coding_precision(
                signal, y, corruption_levels=[0.1, 0.5, 1], corruption_method=method,
                training=nmi.Training(max_epochs=30), **NETWORK))
            curve = dict(zip(result.dataframe['corruption_level'], result.dataframe['estimate_mean']))
            print(f'   {method}, {name}: ' + ', '.join(f'{v:.2f} bits at {k:g}' for k, v in curve.items()))


def a_setting_that_differs_from_the_saved_one():
    print('Point 5. extract_embeddings(path, x, y, model=...) on a network that was saved with the default settings')
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 3))
    y = x + rng.normal(size=(1000, 3))
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'network.pt')
        said(lambda: nmi.mi(x, y, training=nmi.Training(max_epochs=5), output=nmi.Output(save_best_model_path=path),
                            **NETWORK))
        saved, _ = said(lambda: nmi.extract_embeddings(path, x, y)[0])
        print(f'   the standard deviation of the embeddings is {saved.std():.3f}')
        for name, model in (("activation='tanh'", nmi.Model(activation='tanh')),
                            ('hidden_dim=8', nmi.Model(hidden_dim=8))):
            other, texts = said(lambda: nmi.extract_embeddings(path, x, y, model=model)[0])
            found = other if isinstance(other, str) else f'an embedding changes by up to {np.abs(other - saved).max():.3f}'
            print(f'   {name}: {found}, {len(texts)} warnings')


def a_last_batch_of_one_row():
    print('Point 6. A random split leaves 128, 129 and 130 training rows, and a batch has 128 rows')
    rng = np.random.default_rng(0)
    settings = dict(split=nmi.Split(split_method='random'), training=nmi.Training(max_epochs=8), **NETWORK)
    for n in (143, 144, 145):
        x = rng.normal(size=(n, 2))
        y = x + rng.normal(size=(n, 2))
        found = {name: value(lambda: nmi.mi(x, y, estimator=nmi.Estimator(name), **settings))
                 for name in ('infonce', 'smile', 'tuba')}
        found['infonce with batch norm'] = value(lambda: nmi.mi(x, y, model=nmi.Model(norm_layer='batch'), **settings))
        print(f'   {n} rows: ' + ', '.join(f'{name} {text}' for name, text in found.items()))


def a_signal_that_no_group_reads():
    print('Point 34. custom_quantity with a signal that no group of the spec reads')
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 1))
    y = x + 0.5 * rng.normal(size=(400, 1))
    spec = {'A': [('x', 0)], 'B': [('y', 0)]}
    for name, data in (('x and y', {'x': x, 'y': y}), ('x, y and 300 samples of w',
                                                       {'x': x, 'y': y, 'w': rng.normal(size=(300, 1))})):
        print(f'   {name}: {value(lambda: nmi.custom_quantity(data, spec, **GAUSSIAN))}')


def networks_that_all_failed():
    print('Point 38. A grid over the learning rate. At 1e12 every network fails to train')
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 2))
    y = x + rng.normal(size=(600, 2))
    for name, steps in (('plain call', {}), ('rigorous call', {'rigorous': nmi.Rigorous(n_chunks=[1, 2, 3])})):
        result, _ = said(lambda: nmi.mi(x, y, sweep_grid={'learning_rate': [1e-3, 1e12]},
                                        training=nmi.Training(max_epochs=6, max_nan_epochs=1), **steps, **NETWORK))
        failed = result.dataframe[result.dataframe['learning_rate'] > 1].iloc[0]
        print(f"   {name}: {failed['estimate_mean']} bits, {failed['n_failed_repeats']} of {failed['n_repeats']} "
              f'repeats counted as failed')


def a_masked_array():
    print('Point 40. One value of 1e10 in 400 rows of two channels')
    rng = np.random.default_rng(0)
    clean = rng.normal(size=(400, 2))
    y = clean + 0.7 * rng.normal(size=(400, 2))
    wrong = clean.copy()
    wrong[7, 0] = 1e10
    for name, x in (('the data before the value was set', clean), ('the value in the data', wrong),
                    ('the value masked', np.ma.masked_greater(wrong, 1e9)),
                    ('the value replaced by NaN', np.where(wrong > 1e9, np.nan, wrong))):
        print(f'   {name}: {value(lambda: nmi.mi(x, y, **GAUSSIAN))}')


def an_array_of_one_axis():
    print('Point 41. Two arrays of 400 numbers')
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = x + rng.normal(size=400)
    calls = {
        'nmi.mi(x, y)': lambda: nmi.mi(x, y, **GAUSSIAN),
        'nmi.mi(x[:, None], y[:, None])': lambda: nmi.mi(x[:, None], y[:, None], **GAUSSIAN),
        'nmi.mi(x, y, window_size=1)': lambda: nmi.mi(x, y, window_size=1, **GAUSSIAN),
        'nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=1)':
            lambda: nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=1, **GAUSSIAN),
        'nmi.transfer_entropy(source=x, target=y, history_window=2)':
            lambda: nmi.transfer_entropy(source=x, target=y, history_window=2, **GAUSSIAN),
        'the same with nmi.Continuous':
            lambda: nmi.transfer_entropy(source=nmi.Continuous(x), target=nmi.Continuous(y), history_window=2, **GAUSSIAN)}
    for name, call in calls.items():
        print(f'   {name}: {value(call)}')
    print(f'   nmi.estimators.gaussian_mi(x, y): {nmi.estimators.gaussian_mi(x, y) / np.log(2):.4f} bits')


if __name__ == '__main__':
    the_end_of_a_recording()
    the_value_zero()
    a_setting_that_differs_from_the_saved_one()
    a_last_batch_of_one_row()
    a_signal_that_no_group_reads()
    networks_that_all_failed()
    a_masked_array()
    an_array_of_one_axis()
