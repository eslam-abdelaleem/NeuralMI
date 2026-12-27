"""What does a call do with numbers in an unusual form, with complex numbers and with numbers of an extreme size?

The script follows seven entries of plan/part2/7_audit_before_release.md: R22, R127, R128, R168, R170, R194 and R195.

- Part 1 passes the same numbers in eight forms to mi() on rows, to mi() with a window and to transfer_entropy(). The
  forms are the plain array, an array of objects, a big-endian array, an array of long doubles, a view with a negative
  stride of 64 and of 32 bits, a tensor that requires grad and a tensor of bfloat16. Then it passes the plain array
  and one or two other forms to each other place that takes numbers: the time stamps, the spike times and the labels
  of a record, the direct functions, create_dataset(), extract_embeddings() and the indices of a custom split. Two
  calls pass spike times that are bools. The last calls pass a tensor on a GPU (R127, R128 and R194).
- Part 2 passes complex numbers to each of these places apart from the indices. Each distinct label is one category,
  so complex labels run. The last call passes the two channels that the message of the refusal gives (R22).
- Part 3 passes text. The check that refuses complex numbers also refuses text in the direct functions, in the samples
  of create_dataset() and as spike times, with the message that a call has for it. The entry R129 is about the text
  labels of create_dataset(). It waits for the owner, so this call keeps its rows.
- Part 4 calls gaussian_mi() and ksg_mi() with one value whose square is infinite in 64 bits and with a whole signal
  times a power of two. Such a factor changes no digit of a number, so both functions must give one value for every
  power (R168). The part also calls them with values whose square is 0 and with a column in a unit that is 2**30 times
  larger. KSG centres a column whose spread is at most 1e-8 of the largest of its signal without scaling it. These
  calls give the same lines in both outputs.
- Part 5 passes floats of 16 bits to a call on rows and to a quantity over time, without a transform (R170) and with
  one (R195). One call has an infinite value.

Each line gives a call and what it returns or the error that stops it. A warning of numpy follows on the same line.
Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/the_forms_of_the_numbers.py

A copy of the script in a worktree of an earlier commit prints the lines of that commit.

OUTPUT_BEFORE (commit 1686923, before the step F-85)
PART 1. The same numbers in other forms (R127 and R128)
  the signals: x and y have 300 samples of two channels and y is x plus noise. Every form has the numbers
  of x. The form 'x reversed twice' is x[::-1].copy()[::-1], a view with a negative stride. A tensor of
  bfloat16 has 8 binary digits for a number, so it has the numbers of x after a rounding.
  nmi.mi(x, y)
    x                                                        returns 1.147835 bits
    x.astype(object)                                         returns 1.147835 bits
    x.astype('>f8')                                          returns 1.147835 bits
    x.astype(np.longdouble)                                  returns 1.147835 bits
    x reversed twice                                         returns 1.147835 bits
    x of 32 bits reversed twice                              ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently suppo
    a tensor that requires grad                              returns 1.147835 bits
    a tensor of bfloat16                                     TypeError: iteration over a 0-d tensor
  nmi.mi(x, y, window_size=2)
    x                                                        returns 2.344064 bits
    x.astype(object)                                         returns 2.344064 bits
    x.astype('>f8')                                          returns 2.344064 bits
    x.astype(np.longdouble)                                  returns 2.344064 bits
    x reversed twice                                         returns 2.344064 bits
    x of 32 bits reversed twice                              ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently suppo
    a tensor that requires grad                              returns 2.344064 bits
    a tensor of bfloat16                                     TypeError: iteration over a 0-d tensor
  nmi.transfer_entropy(source=x, target=y)
    x                                                        returns 0.018940 bits
    x.astype(object)                                         TypeError: can't convert np.ndarray of type numpy.object_. The only supported types are: float64, float32, float16, complex64,
    x.astype('>f8')                                          ValueError: given numpy array has byte order different from the native byte order. Conversion between byte orders is currently
    x.astype(np.longdouble)                                  TypeError: can't convert np.ndarray of type numpy.longdouble. The only supported types are: float64, float32, float16, complex
    x reversed twice                                         ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently suppo
    x of 32 bits reversed twice                              ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently suppo
    a tensor that requires grad                              returns 0.018940 bits
    a tensor of bfloat16                                     TypeError: iteration over a 0-d tensor
  mi(x, y), the array of the numbers of bfloat16             returns 1.147927 bits
  mi(x, y), a list of tensors that require grad              RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
  the other places that take numbers
  nmi.Continuous(timestamps=...), an array                   returns 5.210855 bits
  nmi.Continuous(timestamps=...), requires grad              RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
  nmi.Spikes(), an array                                     returns 4.880454 bits
  nmi.Spikes(), requires grad                                RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
  nmi.Spikes(), bfloat16                                     TypeError: Got unsupported ScalarType BFloat16
  nmi.Categorical(), a list of numbers                       returns 0.056605 bits
  nmi.Categorical(), a list of tensors                       TypeError: len() of a 0-d tensor
  gaussian_mi(x, y), an array                                returns 0.795618 nats
  gaussian_mi(x, y), requires grad                           RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
  ksg_mi(x, y), an array                                     returns 0.754709 nats
  ksg_mi(x, y), requires grad                                RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
  create_dataset(), time stamps as an array                  returns 74 rows with the sum -8.9759
  create_dataset(), time stamps that require grad            RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
  extract_embeddings(), an array                             returns embeddings with the sum -23.0867
  extract_embeddings(), requires grad                        returns embeddings with the sum -23.0867
  Split(train_indices=...), an array                         returns 0.000085 bits
  Split(train_indices=...), an array of objects              ValueError: nmi.Split(train_indices=...) must be a list of one or more indices of the 300 rows, from 0 to 299. It is [0, 1, 2,
  create_dataset(nmi.Spikes()), a list of bools              returns 25 rows with the sum 38.5168
  create_dataset(nmi.Spikes()), an array of bools            TypeError: numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, the `^` operator, or the logical_x
  Split(train_indices=5)                                     TypeError: object of type 'int' has no len()
  Split(train_indices=[[1, 2], [3]])                         ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions. The de
  a tensor of 32 bits on the GPU
  mi(x, y)                                                   returns 1.147835 bits
  nmi.Continuous(timestamps=...)                             TypeError: can't convert mps:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.
  create_dataset(nmi.Spikes())                               TypeError: can't convert mps:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.
  nmi.Categorical()                                          TypeError: can't convert mps:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.
  gaussian_mi(x, y)                                          TypeError: can't convert mps:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.
  Split(train_indices=...)                                   TypeError: can't convert mps:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.

PART 2. Complex numbers (R22)
  each call takes the numbers of part 1 plus 0j. The last call takes a signal with imaginary parts as the
  two channels that the message gives.
  mi(x, y)                                                   returns 1.147835 bits  warns: Casting complex values to real discards the imaginary part
  mi(x, y, window_size=2)                                    returns 2.344064 bits  warns: Casting complex values to real discards the imaginary part
  nmi.Continuous()                                           returns 2.344064 bits  warns: Casting complex values to real discards the imaginary part
  nmi.Continuous(timestamps=...)                             returns 5.210855 bits  warns: Casting complex values to real discards the imaginary part
  nmi.Spikes()                                               TypeError: ufunc 'floor' not supported for the input types, and the inputs could not be safely coerced to any supported types   warns: Casting complex values to real discards the imaginary part
  nmi.Categorical()                                          returns 0.056605 bits
  nmi.Categorical(), labels that differ in the imaginary part returns 0.056605 bits
  transfer_entropy(source=x, target=y)                       returns 0.018940 bits
  gaussian_mi(x, y)                                          returns 0.795618 nats  warns: Casting complex values to real discards the imaginary part
  ksg_mi(x, y)                                               returns 0.754709 nats  warns: Casting complex values to real discards the imaginary part
  create_dataset()                                           returns 300 rows with the sum -13.6278  warns: Casting complex values to real discards the imaginary part
  extract_embeddings()                                       returns embeddings with the sum -23.0867  warns: Casting complex values to real discards the imaginary part
  mi(np.column_stack([np.real(x), np.imag(x)]), y)           returns 1.149190 bits

PART 3. Values that are no numbers
  the entry R129 is about the third call. It waits for the owner, so the call stays as it is.
  gaussian_mi(x, y), an object of x is a word                ValueError: could not convert string to float: 'word'
  create_dataset(nmi.Continuous(words))                      ValueError: could not convert string to float: np.str_('b')
  create_dataset(nmi.Categorical(words))                     returns 74 rows with the sum 74.0000
  mi(nmi.Categorical(words), y)                              TypeError: `x` must contain numeric data and holds type <U1.
  mi(nmi.Spikes(times as text), y)                           UFuncTypeError: ufunc 'less' did not contain a loop with signature matching types (<class 'numpy.dtypes.StrDType'>, <class 'numpy.d
  create_dataset(nmi.Spikes(times as dates))                 UFuncTypeError: ufunc 'less' did not contain a loop with signature matching types (<class 'numpy.dtypes.Float64DType'>, <class 'num
  gaussian_mi(3.0, y)                                        TypeError: len() of unsized object
  ksg_mi(x[:0], y[:0])                                       ValueError: cannot reshape array of size 0 into shape (0,newaxis)

PART 4. A direct call on numbers of an extreme size (R168)
  the signals: a and b have 400 rows of two columns. The first column of b is noise plus the first of a.
  gaussian_mi(a, b), one value of b is 1e+39                 returns 0.273956 nats
  ksg_mi(a, b), one value of b is 1e+39                      returns 0.258719 nats
  gaussian_mi(a, b), one value of b is 1e+200                returns nan nats  warns: invalid value encountered in divide | invalid value encountered in slogdet
  ksg_mi(a, b), one value of b is 1e+200                     returns 0.276099 nats  warns: overflow encountered in square
  gaussian_mi(a, b), one value of b is -1e+200               returns nan nats  warns: invalid value encountered in divide | invalid value encountered in slogdet
  ksg_mi(a, b), one value of b is -1e+200                    returns 0.276099 nats  warns: overflow encountered in square
  gaussian_mi(a, b * 2**0)                                   returns 0.279096 nats
  ksg_mi(a, b * 2**0)                                        returns 0.235699 nats
  gaussian_mi(a, b * 2**500)                                 returns 0.279096 nats
  ksg_mi(a, b * 2**500)                                      returns 0.235699 nats
  gaussian_mi(a, b * 2**1000)                                returns nan nats  warns: invalid value encountered in divide | invalid value encountered in slogdet
  ksg_mi(a, b * 2**1000)                                     returns 0.235699 nats  warns: overflow encountered in square
  the square of a value below 1.5e-162 is 0. These calls stay as they are.
  gaussian_mi(a, b * 2**-500)                                returns 0.279096 nats
  ksg_mi(a, b * 2**-500)                                     returns 0.235699 nats
  gaussian_mi(a, b * 2**-540)                                returns 0.000000 nats
  ksg_mi(a, b * 2**-540)                                     returns 0.007083 nats
  the first column of b in a unit that is 2**30 times larger. This call stays as it is.
  ksg_mi(a, b * [2**-30, 1])                                 returns -0.018783 nats

PART 5. Floats of 16 bits (R170 and R195)
  the signals: x has the whole numbers -3 to 3 in 2000 rows of 16 bits and y is x plus noise.
  mi(x, y)                                                   returns 1.129076 bits  warns: overflow encountered in cast
  transfer_entropy(source=x, target=y)                       returns 0.001401 bits  warns: overflow encountered in cast
  mi(x, y), one value of x is infinite                       ValueError: `x` holds 1 value that is NaN or infinite, in channel 0. Remove or fill each such value before the call.  warns: overflow encountered in cast
  the signals of part 1 with x in 16 bits, under Preprocessing(channel_transform='std')
  mi(x, y)                                                   returns 1.147810 bits  warns: overflow encountered in cast
  mi(x, y), the same numbers in 64 bits                      returns 1.147864 bits
  transfer_entropy(source=x, target=y)                       returns 0.018943 bits  warns: overflow encountered in cast
  transfer_entropy(), the same numbers in 64 bits            returns 0.018943 bits

98 calls, 36 of them stop with an error

OUTPUT_AFTER (after the step F-85)
PART 1. The same numbers in other forms (R127 and R128)
  the signals: x and y have 300 samples of two channels and y is x plus noise. Every form has the numbers
  of x. The form 'x reversed twice' is x[::-1].copy()[::-1], a view with a negative stride. A tensor of
  bfloat16 has 8 binary digits for a number, so it has the numbers of x after a rounding.
  nmi.mi(x, y)
    x                                                        returns 1.147835 bits
    x.astype(object)                                         returns 1.147835 bits
    x.astype('>f8')                                          returns 1.147835 bits
    x.astype(np.longdouble)                                  returns 1.147835 bits
    x reversed twice                                         returns 1.147835 bits
    x of 32 bits reversed twice                              returns 1.147835 bits
    a tensor that requires grad                              returns 1.147835 bits
    a tensor of bfloat16                                     returns 1.147927 bits
  nmi.mi(x, y, window_size=2)
    x                                                        returns 2.344064 bits
    x.astype(object)                                         returns 2.344064 bits
    x.astype('>f8')                                          returns 2.344064 bits
    x.astype(np.longdouble)                                  returns 2.344064 bits
    x reversed twice                                         returns 2.344064 bits
    x of 32 bits reversed twice                              returns 2.344064 bits
    a tensor that requires grad                              returns 2.344064 bits
    a tensor of bfloat16                                     returns 2.344147 bits
  nmi.transfer_entropy(source=x, target=y)
    x                                                        returns 0.018940 bits
    x.astype(object)                                         returns 0.018940 bits
    x.astype('>f8')                                          returns 0.018940 bits
    x.astype(np.longdouble)                                  returns 0.018940 bits
    x reversed twice                                         returns 0.018940 bits
    x of 32 bits reversed twice                              returns 0.018940 bits
    a tensor that requires grad                              returns 0.018940 bits
    a tensor of bfloat16                                     returns 0.018934 bits
  mi(x, y), the array of the numbers of bfloat16             returns 1.147927 bits
  mi(x, y), a list of tensors that require grad              returns 1.147835 bits
  the other places that take numbers
  nmi.Continuous(timestamps=...), an array                   returns 5.210855 bits
  nmi.Continuous(timestamps=...), requires grad              returns 5.210855 bits
  nmi.Spikes(), an array                                     returns 4.880454 bits
  nmi.Spikes(), requires grad                                returns 4.880454 bits
  nmi.Spikes(), bfloat16                                     returns 4.816726 bits
  nmi.Categorical(), a list of numbers                       returns 0.056605 bits
  nmi.Categorical(), a list of tensors                       returns 0.056605 bits
  gaussian_mi(x, y), an array                                returns 0.795618 nats
  gaussian_mi(x, y), requires grad                           returns 0.795618 nats
  ksg_mi(x, y), an array                                     returns 0.754709 nats
  ksg_mi(x, y), requires grad                                returns 0.754709 nats
  create_dataset(), time stamps as an array                  returns 74 rows with the sum -8.9759
  create_dataset(), time stamps that require grad            returns 74 rows with the sum -8.9759
  extract_embeddings(), an array                             returns embeddings with the sum -23.0867
  extract_embeddings(), requires grad                        returns embeddings with the sum -23.0867
  Split(train_indices=...), an array                         returns 0.000085 bits
  Split(train_indices=...), an array of objects              returns 0.000085 bits
  create_dataset(nmi.Spikes()), a list of bools              returns 25 rows with the sum 38.5168
  create_dataset(nmi.Spikes()), an array of bools            returns 25 rows with the sum 38.5168
  Split(train_indices=5)                                     ValueError: nmi.Split(train_indices=...) must be a list of one or more indices of the 300 rows, from 0 to 299. It is 5.
  Split(train_indices=[[1, 2], [3]])                         ValueError: nmi.Split(train_indices=...) must be a list of one or more indices of the 300 rows, from 0 to 299. It is [[1, 2], [
  a tensor of 32 bits on the GPU
  mi(x, y)                                                   returns 1.147835 bits
  nmi.Continuous(timestamps=...)                             returns 5.210855 bits
  create_dataset(nmi.Spikes())                               returns 28 rows with the sum 77.1045
  nmi.Categorical()                                          returns 0.056605 bits
  gaussian_mi(x, y)                                          returns 0.795618 nats
  Split(train_indices=...)                                   returns 0.000085 bits

PART 2. Complex numbers (R22)
  each call takes the numbers of part 1 plus 0j. The last call takes a signal with imaginary parts as the
  two channels that the message gives.
  mi(x, y)                                                   TypeError: `x` must contain real numbers and holds complex numbers of type complex128. One value of a signal is one real numbe
  mi(x, y, window_size=2)                                    TypeError: `x` must contain real numbers and holds complex numbers of type complex128. One value of a signal is one real numbe
  nmi.Continuous()                                           TypeError: `x` must contain real numbers and holds complex numbers of type complex128. One value of a signal is one real numbe
  nmi.Continuous(timestamps=...)                             ValueError: nmi.Continuous(timestamps=...) of `x` must be an array of one time for each sample, as a real number. It is array([
  nmi.Spikes()                                               TypeError: nmi.Spikes() of `x` must contain real numbers and holds complex numbers of type complex128. A spike time is one rea
  nmi.Categorical()                                          returns 0.056605 bits
  nmi.Categorical(), labels that differ in the imaginary part returns 0.056605 bits
  transfer_entropy(source=x, target=y)                       TypeError: `source` must contain real numbers and holds complex numbers of type complex128. One value of a signal is one real
  gaussian_mi(x, y)                                          TypeError: `x` must contain real numbers and holds complex numbers of type complex128. One value of a signal is one real numbe
  ksg_mi(x, y)                                               TypeError: `x` must contain real numbers and holds complex numbers of type complex128. One value of a signal is one real numbe
  create_dataset()                                           TypeError: `x` must contain real numbers and holds complex numbers of type complex128. One value of a signal is one real numbe
  extract_embeddings()                                       TypeError: `x` must contain real numbers and holds complex numbers of type complex128. One value of a signal is one real numbe
  mi(np.column_stack([np.real(x), np.imag(x)]), y)           returns 1.149190 bits

PART 3. Values that are no numbers
  the entry R129 is about the third call. It waits for the owner, so the call stays as it is.
  gaussian_mi(x, y), an object of x is a word                TypeError: `x` must contain numeric data and holds type object.
  create_dataset(nmi.Continuous(words))                      TypeError: `x` must contain numeric data and holds type <U1.
  create_dataset(nmi.Categorical(words))                     returns 74 rows with the sum 74.0000
  mi(nmi.Categorical(words), y)                              TypeError: `x` must contain numeric data and holds type <U1.
  mi(nmi.Spikes(times as text), y)                           TypeError: nmi.Spikes() of `x` must contain numeric data and holds type <U32.
  create_dataset(nmi.Spikes(times as dates))                 TypeError: nmi.Spikes() of 'x' must contain numeric data and holds type datetime64[s].
  gaussian_mi(3.0, y)                                        ValueError: `x` must be an array of one or more rows. It is 3.0.
  ksg_mi(x[:0], y[:0])                                       ValueError: `x` must be an array of one or more rows. It is array([], shape=(0, 2), dtype=float64).

PART 4. A direct call on numbers of an extreme size (R168)
  the signals: a and b have 400 rows of two columns. The first column of b is noise plus the first of a.
  gaussian_mi(a, b), one value of b is 1e+39                 returns 0.273956 nats
  ksg_mi(a, b), one value of b is 1e+39                      returns 0.258719 nats
  gaussian_mi(a, b), one value of b is 1e+200                returns 0.273956 nats
  ksg_mi(a, b), one value of b is 1e+200                     returns 0.258719 nats
  gaussian_mi(a, b), one value of b is -1e+200               returns 0.273956 nats
  ksg_mi(a, b), one value of b is -1e+200                    returns 0.263325 nats
  gaussian_mi(a, b * 2**0)                                   returns 0.279096 nats
  ksg_mi(a, b * 2**0)                                        returns 0.235699 nats
  gaussian_mi(a, b * 2**500)                                 returns 0.279096 nats
  ksg_mi(a, b * 2**500)                                      returns 0.235699 nats
  gaussian_mi(a, b * 2**1000)                                returns 0.279096 nats
  ksg_mi(a, b * 2**1000)                                     returns 0.235699 nats
  the square of a value below 1.5e-162 is 0. These calls stay as they are.
  gaussian_mi(a, b * 2**-500)                                returns 0.279096 nats
  ksg_mi(a, b * 2**-500)                                     returns 0.235699 nats
  gaussian_mi(a, b * 2**-540)                                returns 0.000000 nats
  ksg_mi(a, b * 2**-540)                                     returns 0.007083 nats
  the first column of b in a unit that is 2**30 times larger. This call stays as it is.
  ksg_mi(a, b * [2**-30, 1])                                 returns -0.018783 nats

PART 5. Floats of 16 bits (R170 and R195)
  the signals: x has the whole numbers -3 to 3 in 2000 rows of 16 bits and y is x plus noise.
  mi(x, y)                                                   returns 1.129076 bits
  transfer_entropy(source=x, target=y)                       returns 0.001401 bits
  mi(x, y), one value of x is infinite                       ValueError: `x` holds 1 value that is NaN or infinite, in channel 0. Remove or fill each such value before the call.
  the signals of part 1 with x in 16 bits, under Preprocessing(channel_transform='std')
  mi(x, y)                                                   returns 1.147864 bits
  mi(x, y), the same numbers in 64 bits                      returns 1.147864 bits
  transfer_entropy(source=x, target=y)                       returns 0.018943 bits
  transfer_entropy(), the same numbers in 64 bits            returns 0.018943 bits

98 calls, 20 of them stop with an error
"""

import builtins
import os
import tempfile
import warnings

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.data import create_dataset
from neural_mi.estimators.gaussian import gaussian_mi
from neural_mi.estimators.ksg import ksg_mi

GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, verbose=False, seed=0)
NETWORK = dict(training=nmi.Training(max_epochs=1), model=nmi.Model(hidden_dim=8, embedding_dim=2), device='cpu',
               show_progress=False, verbose=False, seed=0)
TOTALS = {'calls': 0, 'stops': 0}

# The signals of the entries R22, R127 and R128: 300 samples of two channels, the clock of a sample every 0.1 s,
# labels of three states and the spike times of two neurons.
RNG = np.random.default_rng(0)
X = RNG.normal(size=(300, 2))
Y = X + RNG.normal(size=(300, 2))
STAMPS = np.arange(300) / 10.0
LABELS = RNG.integers(0, 3, 300)
TRAINS = [np.sort(RNG.uniform(0, 29, 80)) for _ in range(2)]


def print(line: str = '') -> None:  # noqa: A001
    """Print a line without the spaces that a cut text leaves at its end."""
    builtins.print(line.rstrip())


def shown(out) -> str:
    """What a call returns: the estimate, the value of a direct call, or the rows and the embeddings by their sum."""
    if isinstance(out, float):
        return f"{out:.6f} nats"
    if isinstance(out, tuple):
        return f"embeddings with the sum {sum(float(side.sum()) for side in out):.4f}"
    if hasattr(out, 'x_data'):
        return f"{len(out)} rows with the sum {float(out.x_data.sum()):.4f}"
    return f"{out.dataframe['estimate_mean'].iloc[0]:.6f} bits"


def run(label, call) -> None:
    """Print what ``call`` returns or the error that stops it. A warning of numpy follows it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            outcome = f"returns {shown(call())}"
        except Exception as error:  # the probe prints every outcome
            outcome = f"{type(error).__name__}: {' '.join(str(error).split())[:115]}"
            TOTALS['stops'] += 1
    TOTALS['calls'] += 1
    kinds = (RuntimeWarning, np.exceptions.ComplexWarning)
    texts = sorted({' '.join(str(w.message).split()).strip("'")[:58] for w in caught if issubclass(w.category, kinds)})
    print(f"  {label:58s} {outcome}{'  warns: ' if texts else ''}{' | '.join(texts)}")


def saved_network() -> str:
    """The path of a network that one epoch on X and Y trained."""
    path = os.path.join(tempfile.mkdtemp(), 'network.pt')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nmi.mi(X, Y, output=nmi.Output(save_best_model_path=path), **NETWORK)
    return path


def with_stamps(stamps):
    return nmi.mi(nmi.Continuous(X, timestamps=stamps), nmi.Continuous(Y, timestamps=STAMPS), window_size=0.4,
                  **GAUSSIAN)


def with_train(train):
    return nmi.mi(nmi.Spikes([train, TRAINS[1]], bin_size=0.5), nmi.Continuous(Y, timestamps=STAMPS), window_size=1.0,
                  **GAUSSIAN)


def with_labels(labels):
    return nmi.mi(nmi.Categorical(labels), nmi.Continuous(Y), window_size=2, **GAUSSIAN)


def with_indices(indices):
    return nmi.mi(X, Y, split=nmi.Split(train_indices=indices, test_indices=np.arange(250, 300)), **NETWORK)


def part_1(network: str) -> None:
    print("PART 1. The same numbers in other forms (R127 and R128)")
    print("  the signals: x and y have 300 samples of two channels and y is x plus noise. Every form has the numbers")
    print("  of x. The form 'x reversed twice' is x[::-1].copy()[::-1], a view with a negative stride. A tensor of")
    print("  bfloat16 has 8 binary digits for a number, so it has the numbers of x after a rounding.")
    grad, single = torch.tensor(X, requires_grad=True), X.astype(np.float32)
    rounded = torch.tensor(X, dtype=torch.bfloat16)
    forms = {'x': X, 'x.astype(object)': X.astype(object), "x.astype('>f8')": X.astype('>f8'),
             'x.astype(np.longdouble)': X.astype(np.longdouble), 'x reversed twice': X[::-1].copy()[::-1],
             'x of 32 bits reversed twice': single[::-1].copy()[::-1], 'a tensor that requires grad': grad,
             'a tensor of bfloat16': rounded}
    calls = {'mi(x, y)': lambda v: nmi.mi(v, Y, **GAUSSIAN),
             'mi(x, y, window_size=2)': lambda v: nmi.mi(v, Y, window_size=2, **GAUSSIAN),
             'transfer_entropy(source=x, target=y)': lambda v: nmi.transfer_entropy(source=v, target=Y,
                                                                                    history_window=2, **GAUSSIAN)}
    for name, call in calls.items():
        print(f"  nmi.{name}")
        for form, values in forms.items():
            run(f"  {form}", lambda: call(values))
    run("mi(x, y), the array of the numbers of bfloat16", lambda: nmi.mi(rounded.double().numpy(), Y, **GAUSSIAN))
    run("mi(x, y), a list of tensors that require grad", lambda: nmi.mi(list(grad), Y, **GAUSSIAN))
    print("  the other places that take numbers")
    stamps, train = torch.tensor(STAMPS, requires_grad=True), torch.tensor(TRAINS[0], requires_grad=True)
    run("nmi.Continuous(timestamps=...), an array", lambda: with_stamps(STAMPS))
    run("nmi.Continuous(timestamps=...), requires grad", lambda: with_stamps(stamps))
    run("nmi.Spikes(), an array", lambda: with_train(TRAINS[0]))
    run("nmi.Spikes(), requires grad", lambda: with_train(train))
    run("nmi.Spikes(), bfloat16", lambda: with_train(torch.tensor(TRAINS[0], dtype=torch.bfloat16)))
    run("nmi.Categorical(), a list of numbers", lambda: with_labels(LABELS.tolist()))
    run("nmi.Categorical(), a list of tensors", lambda: with_labels(list(torch.from_numpy(LABELS))))
    run("gaussian_mi(x, y), an array", lambda: gaussian_mi(X, Y))
    run("gaussian_mi(x, y), requires grad", lambda: gaussian_mi(grad, Y))
    run("ksg_mi(x, y), an array", lambda: ksg_mi(X, Y))
    run("ksg_mi(x, y), requires grad", lambda: ksg_mi(grad, Y))
    run("create_dataset(), time stamps as an array",
        lambda: create_dataset(nmi.Continuous(X, timestamps=STAMPS), window_size=0.4))
    run("create_dataset(), time stamps that require grad",
        lambda: create_dataset(nmi.Continuous(X, timestamps=stamps), window_size=0.4))
    run("extract_embeddings(), an array", lambda: nmi.extract_embeddings(network, X, Y))
    run("extract_embeddings(), requires grad", lambda: nmi.extract_embeddings(network, grad, Y))
    run("Split(train_indices=...), an array", lambda: with_indices(np.arange(250)))
    run("Split(train_indices=...), an array of objects", lambda: with_indices(np.arange(250).astype(object)))
    bools = np.arange(80) > 40
    run("create_dataset(nmi.Spikes()), a list of bools",
        lambda: create_dataset(nmi.Spikes([bools.tolist(), TRAINS[1]]), window_size=1.0))
    run("create_dataset(nmi.Spikes()), an array of bools",
        lambda: create_dataset(nmi.Spikes([bools, TRAINS[1]]), window_size=1.0))
    run("Split(train_indices=5)", lambda: with_indices(5))
    run("Split(train_indices=[[1, 2], [3]])", lambda: with_indices([[1, 2], [3]]))
    gpu = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None
    if gpu:
        print("  a tensor of 32 bits on the GPU")
        there = lambda values: torch.tensor(values, dtype=torch.float32, device=gpu)  # noqa: E731
        run("mi(x, y)", lambda: nmi.mi(there(X), Y, **GAUSSIAN))
        run("nmi.Continuous(timestamps=...)", lambda: with_stamps(there(STAMPS)))
        run("create_dataset(nmi.Spikes())",
            lambda: create_dataset(nmi.Spikes([there(TRAINS[0]), TRAINS[1]]), window_size=1.0))
        run("nmi.Categorical()", lambda: with_labels(there(LABELS)))
        run("gaussian_mi(x, y)", lambda: gaussian_mi(there(X), Y))
        run("Split(train_indices=...)", lambda: with_indices(torch.arange(250, device=gpu)))
    print()


def part_2(network: str) -> None:
    print("PART 2. Complex numbers (R22)")
    print("  each call takes the numbers of part 1 plus 0j. The last call takes a signal with imaginary parts as the")
    print("  two channels that the message gives.")
    data = X + 1j * Y[::-1]
    run("mi(x, y)", lambda: nmi.mi(X + 0j, Y, **GAUSSIAN))
    run("mi(x, y, window_size=2)", lambda: nmi.mi(X + 0j, Y, window_size=2, **GAUSSIAN))
    run("nmi.Continuous()", lambda: nmi.mi(nmi.Continuous(X + 0j), nmi.Continuous(Y), window_size=2, **GAUSSIAN))
    run("nmi.Continuous(timestamps=...)", lambda: with_stamps(STAMPS + 0j))
    run("nmi.Spikes()", lambda: with_train(TRAINS[0] + 0j))
    run("nmi.Categorical()", lambda: with_labels(LABELS + 0j))
    run("nmi.Categorical(), labels that differ in the imaginary part", lambda: with_labels(1j * LABELS))
    run("transfer_entropy(source=x, target=y)",
        lambda: nmi.transfer_entropy(source=X + 0j, target=Y, history_window=2, **GAUSSIAN))
    run("gaussian_mi(x, y)", lambda: gaussian_mi(X + 0j, Y))
    run("ksg_mi(x, y)", lambda: ksg_mi(X + 0j, Y))
    run("create_dataset()", lambda: create_dataset(X + 0j, Y))
    run("extract_embeddings()", lambda: nmi.extract_embeddings(network, X + 0j, Y))
    run("mi(np.column_stack([np.real(x), np.imag(x)]), y)",
        lambda: nmi.mi(np.column_stack([np.real(data), np.imag(data)]), Y, **GAUSSIAN))
    print()


def part_3() -> None:
    print("PART 3. Values that are no numbers")
    print("  the entry R129 is about the third call. It waits for the owner, so the call stays as it is.")
    words, mixed = np.array(['a', 'b', 'c'])[LABELS], X.astype(object)
    mixed[3, 1] = 'word'
    run("gaussian_mi(x, y), an object of x is a word", lambda: gaussian_mi(mixed, Y))
    run("create_dataset(nmi.Continuous(words))", lambda: create_dataset(nmi.Continuous(words), window_size=4))
    run("create_dataset(nmi.Categorical(words))", lambda: create_dataset(nmi.Categorical(words), window_size=4))
    run("mi(nmi.Categorical(words), y)", lambda: with_labels(words))
    run("mi(nmi.Spikes(times as text), y)", lambda: with_train(TRAINS[0].astype(str)))
    run("create_dataset(nmi.Spikes(times as dates))",
        lambda: create_dataset(nmi.Spikes([TRAINS[0].astype('datetime64[s]'), TRAINS[1]]), window_size=1.0))
    run("gaussian_mi(3.0, y)", lambda: gaussian_mi(3.0, Y))
    run("ksg_mi(x[:0], y[:0])", lambda: ksg_mi(X[:0], Y[:0]))
    print()


def part_4() -> None:
    print("PART 4. A direct call on numbers of an extreme size (R168)")
    print("  the signals: a and b have 400 rows of two columns. The first column of b is noise plus the first of a.")
    rng = np.random.default_rng(153)
    a, b = (rng.standard_normal((400, 2)) for _ in range(2))
    b[:, 0] += a[:, 0]

    def one(value):
        rows = b.copy()
        rows[7, 1] = value
        return rows
    for value in (1e39, 1e200, -1e200):
        run(f"gaussian_mi(a, b), one value of b is {value:g}", lambda: gaussian_mi(a, one(value)))
        run(f"ksg_mi(a, b), one value of b is {value:g}", lambda: ksg_mi(a, one(value)))
    for power in (0, 500, 1000):
        run(f"gaussian_mi(a, b * 2**{power})", lambda: gaussian_mi(a, np.ldexp(b, power)))
        run(f"ksg_mi(a, b * 2**{power})", lambda: ksg_mi(a, np.ldexp(b, power)))
    print("  the square of a value below 1.5e-162 is 0. These calls stay as they are.")
    for power in (-500, -540):
        run(f"gaussian_mi(a, b * 2**{power})", lambda: gaussian_mi(a, np.ldexp(b, power)))
        run(f"ksg_mi(a, b * 2**{power})", lambda: ksg_mi(a, np.ldexp(b, power)))
    print("  the first column of b in a unit that is 2**30 times larger. This call stays as it is.")
    run("ksg_mi(a, b * [2**-30, 1])", lambda: ksg_mi(a, b * [2.0 ** -30, 1.0]))
    print()


def part_5() -> None:
    print("PART 5. Floats of 16 bits (R170 and R195)")
    print("  the signals: x has the whole numbers -3 to 3 in 2000 rows of 16 bits and y is x plus noise.")
    rng = np.random.default_rng(170)
    x = rng.integers(-3, 4, (2000, 1)).astype(np.float16)
    y = (x + rng.standard_normal((2000, 1))).astype(np.float32)
    broken = x.copy()
    broken[5, 0] = np.inf
    run("mi(x, y)", lambda: nmi.mi(x, y, **GAUSSIAN))
    run("transfer_entropy(source=x, target=y)",
        lambda: nmi.transfer_entropy(source=x, target=y, history_window=2, **GAUSSIAN))
    run("mi(x, y), one value of x is infinite", lambda: nmi.mi(broken, y, **GAUSSIAN))
    print("  the signals of part 1 with x in 16 bits, under Preprocessing(channel_transform='std')")
    half, std = X.astype(np.float16), dict(preprocessing=nmi.Preprocessing(channel_transform='std'))
    run("mi(x, y)", lambda: nmi.mi(half, Y, **std, **GAUSSIAN))
    run("mi(x, y), the same numbers in 64 bits", lambda: nmi.mi(half.astype(float), Y, **std, **GAUSSIAN))
    run("transfer_entropy(source=x, target=y)",
        lambda: nmi.transfer_entropy(source=half, target=Y, history_window=2, **std, **GAUSSIAN))
    run("transfer_entropy(), the same numbers in 64 bits",
        lambda: nmi.transfer_entropy(source=half.astype(float), target=Y, history_window=2, **std, **GAUSSIAN))
    print()


if __name__ == '__main__':
    NETWORK_OF_X_AND_Y = saved_network()
    part_1(NETWORK_OF_X_AND_Y)
    part_2(NETWORK_OF_X_AND_Y)
    part_3()
    part_4()
    part_5()
    print(f"{TOTALS['calls']} calls, {TOTALS['stops']} of them stop with an error")
