"""The findings of the review of the steps F-66 and F-67 that the step F-70 leaves for a later batch, and the calls
whose result the step F-66 changed without naming them in its record. Each line is one call. A line says what the
call returns or the error that stops it.

The output on the code after the step F-70. A long line is cut.

1. A signal of one axis as an array and as a list
mi(x), array                                               DataShapeError: x holds the rows of the call as given, of shape (samples, channels) or (samples, channels, window). It is a 1-D array. Th ...
conditional_mi(given), array                               DataShapeError: given holds the rows of the call as given, of shape (samples, channels) or (samples, channels, window). It is a 1-D array ...
transfer_entropy(source), array                            DataShapeError: source holds the rows of the call as given, of shape (samples, channels) or (samples, channels, window). It is a 1-D arra ...
conditional_transfer_entropy(given), array                 DataShapeError: given holds the rows of the call as given, of shape (samples, channels) or (samples, channels, window). It is a 1-D array ...
custom_quantity, the signal r, array                       DataShapeError: r holds the rows of the call as given, of shape (samples, channels) or (samples, channels, window). It is a 1-D array. Th ...
mi(x), list                                                IndexError: tuple index out of range
conditional_mi(given), list                                IndexError: tuple index out of range
transfer_entropy(source), list                             runs [0.0105]
conditional_transfer_entropy(given), list                  runs [0.0158]
custom_quantity, the signal r, list                        runs [0.0099]
mi(x), column                                              runs [0.2608]
conditional_mi(given), column                              runs [0.8952]
transfer_entropy(source), column                           runs [0.0105]
conditional_transfer_entropy(given), column                runs [0.0158]
custom_quantity, the signal r, column                      runs [0.0099]
transfer_entropy with the window_size of the message       TypeError: transfer_entropy() takes no `window_size`. It is an argument of mi(), conditional_mi(), interaction_information(), dimensional ...
mi(x), rows of two channels, array                         runs [1.1478]
mi(x), window, samples of two channels, array              runs [2.3441]
transfer_entropy(source), two channels, array              runs [0.0189]
mi(x), rows of two channels, list                          runs [1.1478]
mi(x), window, samples of two channels, list               ValueError: A signal given as rows built already cannot share a call with a signal that a window cuts. The signal `x` is built already. T ...
transfer_entropy(source), two channels, list               TypeError: Raw spike times were passed to a quantity that indexes by integer time offset. That needs a regularly sampled (n_samples, n_ch ...
mi(x), rows as a list of text                              runs [0.0016]
mi(x), rows as an array of text                            TypeError: `x` must contain numeric data and holds type <U2.
transfer_entropy(source), a record of 200 samples without a channel ValueError: `source` holds no data.

2. An array of objects that are numbers
mi(x), rows built already                                  runs [1.1478]
mi(x), window                                              runs [2.3441]
transfer_entropy(source)                                   TypeError: can't convert np.ndarray of type numpy.object_. The only supported types are: float64, float32, float16, complex64, complex128 ...
custom_quantity, the signal p                              TypeError: can't convert np.ndarray of type numpy.object_. The only supported types are: float64, float32, float16, complex64, complex128 ...

3. Arrays that are read from the last sample to the first, and arrays of other float types
mi, rows built already, float64                            runs [1.1478]
mi, window, float64                                        runs [2.3622]
transfer_entropy, float64                                  ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You ...
mi, rows built already, float32                            ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You ...
mi, window, float32                                        ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You ...
transfer_entropy, float32                                  ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You ...
mi, rows built already, float32, copied                    runs [1.1478]
mi, window, float32, copied                                runs [2.3622]
transfer_entropy, float32, copied                          runs [0.0174]
mi, rows built already, big-endian floats                  runs [1.1478]
mi, window, big-endian floats                              runs [2.3441]
transfer_entropy, big-endian floats                        ValueError: given numpy array has byte order different from the native byte order. Conversion between byte orders is currently not supported.
mi, rows built already, long doubles                       runs [1.1478]
mi, window, long doubles                                   runs [2.3441]
transfer_entropy, long doubles                             TypeError: can't convert np.ndarray of type numpy.longdouble. The only supported types are: float64, float32, float16, complex64, complex ...

4. Tensors
samples, tensor that requires grad                         runs [2.3441]
samples, array                                             runs [2.3441]
spike times, arrays                                        runs [0.6238]
spike times, tensors                                       runs [0.6238]
spike times, tensors that require grad                     RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
time stamps, array                                         runs [2.3441]
time stamps, tensor that requires grad                     RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
samples, tensor of float16                                 runs [1.1478]
samples, tensor of float16, window                         runs [2.3441]
samples, tensor of bfloat16                                TypeError: iteration over a 0-d tensor
samples, tensor of bfloat16, window                        TypeError: iteration over a 0-d tensor
spike times, tensors of bfloat16                           TypeError: Got unsupported ScalarType BFloat16
labels, a list of tensors of one number                    TypeError: len() of a 0-d tensor
labels, a list of numbers                                  runs [0.0688]

5. Text in create_dataset
mi, categorical record of text                             TypeError: `x` must contain numeric data and holds type <U1.
create_dataset, categorical record of text                 runs PreparedRows of 74 rows
create_dataset, categorical record of numbers              runs PreparedRows of 74 rows
mi, continuous record, list of text                        TypeError: `x` must contain numeric data and holds type <U1.
create_dataset, continuous record, list of text            ValueError: could not convert string to float: np.str_('b')
create_dataset, continuous record, array of text           ValueError: could not convert string to float: np.str_('b')

6. A record whose samples are a list, an array or a tensor, in dimensionality()
dimensionality, array                                      runs [0.0012, 0.0007, 0.0006, 0.0, 0.0, 0.0]
dimensionality, list                                       runs [0.0012, 0.0007, 0.0006, 0.0, 0.0, 0.0]
dimensionality, tensor of 64 bits                          runs [0.0012, 0.0007, 0.0006, 0.0, 0.0, 0.0]

The lines that the code of the audit (commit c263679) printed in another way:

conditional_mi(given), array                               IndexError: tuple index out of range
conditional_transfer_entropy(given), array                 runs [0.0158]
custom_quantity, the signal r, array                       runs [0.0099]
transfer_entropy(source), a record of 200 samples without a channel runs [0.0]
mi(x), window                                              TypeError: x must contain numeric data and holds type object.
mi, window, float64                                        ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You ...
mi, window, big-endian floats                              ValueError: given numpy array has byte order different from the native byte order. Conversion between byte orders is currently not supported.
mi, window, long doubles                                   TypeError: can't convert np.ndarray of type numpy.longdouble. The only supported types are: float64, float32, float16, complex64, complex ...
create_dataset, continuous record, list of text            TypeError: can't convert np.ndarray of type numpy.str_. The only supported types are: float64, float32, float16, complex64, complex128, i ...
create_dataset, continuous record, array of text           TypeError: can't convert np.ndarray of type numpy.str_. The only supported types are: float64, float32, float16, complex64, complex128, i ...
dimensionality, list                                       runs [0.0, 0.001, 0.0, 0.0, 0.0, 0.0008, 0.0, 0.0011, 0.001, 0.0]
dimensionality, tensor of 64 bits                          RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float

The lines that the code after the step F-66 (commit 595ce86) printed in another way:

conditional_mi(given), array                               IndexError: tuple index out of range
conditional_transfer_entropy(given), array                 runs [0.0158]
custom_quantity, the signal r, array                       runs [0.0099]
mi(x), window                                              TypeError: x must contain numeric data and holds type object.
"""
import warnings

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.data import create_dataset


def run(label, call, shown=lambda result: result.dataframe['estimate_mean'].round(4).tolist()):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            out = f"runs {shown(call())}"
        except Exception as error:
            out = f"{type(error).__name__}: {str(error)[:190]}"
    print(f"{label:<58} {out}")


rng = np.random.default_rng(0)
a = rng.normal(size=(300, 2))
b = a + rng.normal(size=(300, 2))
c = a[:, 0] + rng.normal(size=300)
g = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
ksg = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
spec = {'A': [('p', -1)], 'B': [('q', 0)], 'C': [('r', -1)]}

print('1. A signal of one axis as an array and as a list')
for form, one in (('array', c), ('list', c.tolist()), ('column', c[:, None])):
    run(f"mi(x), {form}", lambda: nmi.mi(one, b, **g))
    run(f"conditional_mi(given), {form}", lambda: nmi.conditional_mi(a, b, given=one, **g))
    run(f"transfer_entropy(source), {form}", lambda: nmi.transfer_entropy(source=one, target=b, history_window=2, **g))
    run(f"conditional_transfer_entropy(given), {form}",
        lambda: nmi.conditional_transfer_entropy(source=a, target=b, given=one, history_window=2, **g))
    run(f"custom_quantity, the signal r, {form}", lambda: nmi.custom_quantity({'p': a, 'q': b, 'r': one}, spec, **g))
run('transfer_entropy with the window_size of the message',
    lambda: nmi.transfer_entropy(source=c, target=b, history_window=2, window_size=2, **g))
for form, two in (('array', a), ('list', a.tolist())):
    run(f"mi(x), rows of two channels, {form}", lambda: nmi.mi(two, b, **g))
    run(f"mi(x), window, samples of two channels, {form}", lambda: nmi.mi(two, b, window_size=2, **g))
    run(f"transfer_entropy(source), two channels, {form}",
        lambda: nmi.transfer_entropy(source=two, target=b, history_window=2, **g))
text = [['1'], ['2'], ['10']] * 100
run('mi(x), rows as a list of text', lambda: nmi.mi(text, b, **g))
run('mi(x), rows as an array of text', lambda: nmi.mi(np.array(text), b, **g))

run('transfer_entropy(source), a record of 200 samples without a channel',
    lambda: nmi.transfer_entropy(source=nmi.Continuous([[]] * 200), target=b[:200], history_window=2, **g))

print()
print('2. An array of objects that are numbers')
objects = a.astype(object)
run('mi(x), rows built already', lambda: nmi.mi(objects, b, **g))
run('mi(x), window', lambda: nmi.mi(objects, b, window_size=2, **g))
run('transfer_entropy(source)', lambda: nmi.transfer_entropy(source=objects, target=b, history_window=2, **g))
run('custom_quantity, the signal p', lambda: nmi.custom_quantity({'p': objects, 'q': b, 'r': a}, spec, **g))

print()
print('3. Arrays that are read from the last sample to the first, and arrays of other float types')
a32, b32 = a.astype(np.float32), b.astype(np.float32)
for kind, x, y in (('float64', a[::-1], b[::-1]), ('float32', a32[::-1], b32[::-1]),
                   ('float32, copied', a32[::-1].copy(), b32[::-1].copy())):
    run(f"mi, rows built already, {kind}", lambda: nmi.mi(x, y, **g))
    run(f"mi, window, {kind}", lambda: nmi.mi(x, y, window_size=2, **g))
    run(f"transfer_entropy, {kind}", lambda: nmi.transfer_entropy(source=x, target=y, history_window=2, **g))

for kind, x, y in (('big-endian floats', a.astype('>f8'), b.astype('>f8')),
                   ('long doubles', a.astype(np.longdouble), b.astype(np.longdouble))):
    run(f"mi, rows built already, {kind}", lambda: nmi.mi(x, y, **g))
    run(f"mi, window, {kind}", lambda: nmi.mi(x, y, window_size=2, **g))
    run(f"transfer_entropy, {kind}", lambda: nmi.transfer_entropy(source=x, target=y, history_window=2, **g))

print()
print('4. Tensors')
spikes = [np.sort(rng.uniform(0, 50, 200)) for _ in range(3)]
stamps = np.arange(300) / 10.0
with_grad = lambda values: torch.tensor(values, dtype=torch.float64, requires_grad=True)
run('samples, tensor that requires grad', lambda: nmi.mi(nmi.Continuous(with_grad(a)), nmi.Continuous(b), window_size=2, **g))
run('samples, array', lambda: nmi.mi(nmi.Continuous(a), nmi.Continuous(b), window_size=2, **g))
run('spike times, arrays', lambda: nmi.mi(nmi.Spikes(spikes), nmi.Spikes(spikes), window_size=1.0, **ksg))
run('spike times, tensors', lambda: nmi.mi(nmi.Spikes([torch.tensor(s) for s in spikes]), nmi.Spikes(spikes), window_size=1.0, **ksg))
run('spike times, tensors that require grad',
    lambda: nmi.mi(nmi.Spikes([with_grad(s) for s in spikes]), nmi.Spikes(spikes), window_size=1.0, **ksg))
run('time stamps, array', lambda: nmi.mi(nmi.Continuous(a, timestamps=stamps), nmi.Continuous(b, timestamps=stamps), window_size=0.2, **g))
run('time stamps, tensor that requires grad',
    lambda: nmi.mi(nmi.Continuous(a, timestamps=with_grad(stamps)), nmi.Continuous(b, timestamps=stamps), window_size=0.2, **g))
for kind in (torch.float16, torch.bfloat16):
    name = str(kind).replace('torch.', '')
    run(f"samples, tensor of {name}", lambda: nmi.mi(torch.tensor(a, dtype=kind), torch.tensor(b, dtype=kind), **g))
    run(f"samples, tensor of {name}, window", lambda: nmi.mi(torch.tensor(a, dtype=kind), torch.tensor(b, dtype=kind), window_size=2, **g))
run('spike times, tensors of bfloat16',
    lambda: nmi.mi(nmi.Spikes([torch.tensor(s, dtype=torch.bfloat16) for s in spikes]), nmi.Spikes(spikes), window_size=1.0, **ksg))
labels = rng.integers(0, 3, 300)
run('labels, a list of tensors of one number', lambda: nmi.mi(nmi.Categorical(list(torch.from_numpy(labels))), nmi.Continuous(b), window_size=2, **g))
run('labels, a list of numbers', lambda: nmi.mi(nmi.Categorical(labels.tolist()), nmi.Continuous(b), window_size=2, **g))

print()
print('5. Text in create_dataset')
words = np.array(['a', 'b', 'c'])[labels]
built = lambda rows: f"{type(rows).__name__} of {len(rows)} rows"
run('mi, categorical record of text', lambda: nmi.mi(nmi.Categorical(words), nmi.Continuous(b), window_size=4, **g))
run('create_dataset, categorical record of text', lambda: create_dataset(nmi.Categorical(words), window_size=4), built)
run('create_dataset, categorical record of numbers', lambda: create_dataset(nmi.Categorical(labels), window_size=4), built)
run('mi, continuous record, list of text', lambda: nmi.mi(nmi.Continuous(words.tolist()), nmi.Continuous(b), window_size=4, **g))
run('create_dataset, continuous record, list of text', lambda: create_dataset(nmi.Continuous(words.tolist()), window_size=4), built)
run('create_dataset, continuous record, array of text', lambda: create_dataset(nmi.Continuous(words), window_size=4), built)

print()
print('6. A record whose samples are a list, an array or a tensor, in dimensionality()')
samples = rng.normal(size=(200, 4))
one_epoch = dict(training=nmi.Training(max_epochs=1), show_progress=False, seed=0)
for form, data in (('array', samples), ('list', samples.tolist()), ('tensor of 64 bits', torch.from_numpy(samples))):
    run(f"dimensionality, {form}", lambda: nmi.dimensionality(
        nmi.Continuous(data), window_size=4, embedding_dims=[2], n_restarts=1, **one_epoch))
