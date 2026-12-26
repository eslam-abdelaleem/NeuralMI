# tests/test_precision_of_a_quantity_over_time.py
"""A quantity over time reads its signals in the precision of the caller before its rows are built. The preprocessing
and the check of the signals read the series of the quantity as the caller gave them, for an array, for a tensor and
for a record of a continuous signal. The rows that the estimator reads are floats of 32 bits. reference/MESSAGES.md
gives two ways to keep the variation of a channel that lies far from zero: subtract its mean before the call, or set
Preprocessing(channel_transform='std')."""
import warnings
from collections import OrderedDict

import numpy as np
import pytest
import torch
from scipy.signal import lfilter

import neural_mi as nmi
from neural_mi.data import offsets
from neural_mi.data.arrays import float_tensor, float_type_of
from neural_mi.data.create import create_dataset
from neural_mi.data.offsets import one_step_series
from neural_mi.data.plan import resolve_stream

N = 4000
_RNG = np.random.default_rng(163)
DRIVE = _RNG.standard_normal((N, 1))
# Y follows the drive one step later, so the transfer entropy from the drive to Y over one step is 0.5 bits.
Y = np.roll(DRIVE, 1, axis=0) + _RNG.standard_normal((N, 1))
W = _RNG.standard_normal((N, 1))
# Floats of 32 bits are 0.0625 apart at 1e6, so every sample of this signal is 1e6 there.
FAR = 1e6 + 1e-3 * DRIVE
# One step of the past of S gives 0.737 bits about its next value.
FAR_OWN = 1e6 + 1e-3 * lfilter([1.0], [1.0, -0.8], _RNG.standard_normal(N))[:, None]
STAMPS = np.arange(N, dtype=float)
PAUSED = STAMPS.copy()
PAUSED[2000:] += 40.0
GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, verbose=False, seed=1)
KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, verbose=False, seed=1)

FORMS = {
    'an array': lambda values: values,
    'a tensor': lambda values: torch.tensor(values),
    'a record with a rate': lambda values: nmi.Continuous(values, sample_rate=1.0),
    'a record with time stamps': lambda values: nmi.Continuous(values, timestamps=STAMPS),
    'a record of a tensor': lambda values: nmi.Continuous(torch.tensor(values), sample_rate=1.0),
    'a record with a pause': lambda values: nmi.Continuous(values, timestamps=PAUSED),
    'a record read between its samples': lambda values: nmi.Continuous(values, timestamps=STAMPS,
                                                                       interpolation_method='linear'),
}
CHANNEL_TRANSFORMS = ('std', 'zca', 'pca', 'copula')


def _run(call):
    """The estimate of a call in bits and its warnings, each as one line."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = call()
    return float(result.dataframe['estimate_mean'].iloc[0]), [' '.join(str(w.message).split()) for w in caught]


def _preprocessing(channel=None, time=None):
    settings = {key: value for key, value in (('channel_transform', channel), ('time_transform', time)) if value}
    return {'preprocessing': nmi.Preprocessing(**settings)} if settings else {}


# ---------------------------------------------------------------------------
# A signal far from zero
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('transform', CHANNEL_TRANSFORMS)
@pytest.mark.parametrize('form', FORMS)
def test_a_channel_transform_keeps_the_variation_of_a_signal_far_from_zero(form, transform):
    """The transform centres the signal in the precision of the caller, so the estimate is the known 0.5 bits and
    no channel counts as constant."""
    make = FORMS[form]
    estimate, said = _run(lambda: nmi.transfer_entropy(source=make(FAR), target=make(Y), history_window=1,
                                                       **_preprocessing(transform), **GAUSSIAN))
    assert abs(estimate - 0.5) < 0.02
    assert not any('constant channel' in text for text in said)


@pytest.mark.parametrize('form', FORMS)
def test_without_a_preprocessing_the_check_names_the_offset_of_the_signal(form):
    """The check reads the signal as the caller gave it. It finds a channel that varies and lies far from zero, and
    its warning names the two ways to keep the variation. The rows of 32 bits have lost it, so the estimate is 0."""
    make = FORMS[form]
    estimate, said = _run(lambda: nmi.transfer_entropy(source=make(FAR), target=make(Y), history_window=1,
                                                       **GAUSSIAN))
    assert any('warn_offset_above' in text and '`source`' in text for text in said)
    assert not any('constant channel' in text for text in said)
    assert estimate == pytest.approx(0.0, abs=1e-9)


CALLS = {
    'active_information_storage': lambda x, y, w, keys: nmi.active_information_storage(x, history_window=1, **keys),
    'predictive_information': lambda x, y, w, keys: nmi.predictive_information(x, history_window=1, future_window=1,
                                                                               **keys),
    'cross_predictive_information': lambda x, y, w, keys: nmi.cross_predictive_information(
        source=x, target=y, history_window=1, future_window=1, **keys),
    'transfer_entropy': lambda x, y, w, keys: nmi.transfer_entropy(source=x, target=y, history_window=1, **keys),
    'transfer_entropy in both directions': lambda x, y, w, keys: nmi.transfer_entropy(
        source=x, target=y, history_window=1, both_directions=True, **keys),
    'transfer_entropy with a stride': lambda x, y, w, keys: nmi.transfer_entropy(
        source=x, target=y, history_window=2, stride=2, **keys),
    'conditional_transfer_entropy': lambda x, y, w, keys: nmi.conditional_transfer_entropy(
        source=x, target=y, given=w, history_window=1, **keys),
    'mi_rate': lambda x, y, w, keys: nmi.mi_rate(x, y, history_window=2, half_window_x=1, **keys),
    'instantaneous_exchange': lambda x, y, w, keys: nmi.instantaneous_exchange(x, y, history_window=1, **keys),
    'directed_information_rate': lambda x, y, w, keys: nmi.directed_information_rate(
        source=x, target=y, history_window=1, **keys),
    'custom_quantity': lambda x, y, w, keys: nmi.custom_quantity(
        {'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]}, **keys),
}


@pytest.mark.parametrize('form', ['an array', 'a record with a rate'])
@pytest.mark.parametrize('name', CALLS)
def test_each_quantity_over_time_agrees_with_the_mean_subtracted_before_the_call(name, form):
    """The two ways of reference/MESSAGES.md give one estimate: the transform 'std' on the signal far from zero, and
    the same transform on the signal whose mean the caller subtracted in 64 bits."""
    make, own = FORMS[form], name in ('active_information_storage', 'predictive_information')
    far = FAR_OWN if own else FAR
    keys = dict(**_preprocessing('std'), **GAUSSIAN)
    estimate, said = _run(lambda: CALLS[name](make(far), make(Y), make(W), keys))
    centred, _ = _run(lambda: CALLS[name](make(far - far.mean()), make(Y), make(W), keys))
    assert estimate == pytest.approx(centred, abs=1e-6)
    assert not any('constant channel' in text for text in said)
    if name != 'instantaneous_exchange':
        assert estimate > 0.4


@pytest.mark.parametrize('form', ['an array', 'a record with a rate'])
def test_the_pairs_of_the_channels_read_the_signal_in_the_precision_of_the_caller(form):
    make, two = FORMS[form], np.hstack([FAR, 1e6 + 1e-3 * W])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.transfer_entropy(source=make(two), target=make(Y), history_window=1, pairwise=True,
                                      **_preprocessing('std'), **GAUSSIAN)
    matrix = result.details[0]['estimate_matrix']
    assert abs(matrix[0, 0] - 0.5) < 0.02 and matrix[1, 0] < 0.01
    assert not any('constant channel' in str(w.message) for w in caught)


@pytest.mark.parametrize('form', ['an array', 'a tensor', 'a record with a rate'])
def test_whole_numbers_of_64_bits_are_read_exactly(form):
    """Floats of 32 bits are 64 apart at 1e9, so whole numbers that differ by less are one number there. The transform
    reads them exactly, as it reads the same values in floats of 64 bits."""
    steps = np.random.default_rng(5).integers(-3, 4, (N, 1))
    target = np.roll(steps, 1, axis=0) + np.random.default_rng(6).standard_normal((N, 1))
    whole, make = 1_000_000_000 + steps, FORMS[form]
    keys = dict(**_preprocessing('std'), **GAUSSIAN)
    estimate, said = _run(lambda: nmi.transfer_entropy(source=make(whole), target=make(target), history_window=1,
                                                       **keys))
    floats, _ = _run(lambda: nmi.transfer_entropy(source=make(whole.astype(float)), target=make(target),
                                                  history_window=1, **keys))
    assert estimate == floats and estimate > 1.0
    assert not any('constant channel' in text for text in said)


# ---------------------------------------------------------------------------
# One estimate for one set of values, whatever their form
# ---------------------------------------------------------------------------

_TWO = np.hstack([DRIVE, 0.5 * DRIVE + _RNG.standard_normal((N, 1))])


@pytest.mark.parametrize('settings', [GAUSSIAN, KSG], ids=['gaussian', 'ksg'])
@pytest.mark.parametrize('channel, time', [(None, None), ('std', None), ('zca', None), ('pca', None),
                                           ('copula', None), (None, 'ar'), ('std', 'ar')])
@pytest.mark.parametrize('form', ['an array', 'a record with a rate'])
def test_an_array_gives_the_estimate_of_a_tensor_of_the_same_values(form, channel, time, settings):
    """The estimate does not depend on the form of the signal. An array of 64 bits and a record of it give the
    estimate of a tensor of 64 bits digit by digit, without a transform and under each transform."""
    def estimate(make):
        return _run(lambda: nmi.transfer_entropy(source=make(_TWO), target=make(Y), history_window=1,
                                                 **_preprocessing(channel, time), **settings))[0]
    assert estimate(FORMS[form]) == estimate(FORMS['a tensor'])


# ---------------------------------------------------------------------------
# The types of the series and of the rows
# ---------------------------------------------------------------------------

def _builds(monkeypatch, call):
    """The types of the series that the builder of the rows by offset reads in a call, and the types of the rows
    that it returns."""
    seen, build = [], offsets.build_offset_arrays

    def spy(data, *args, **kwargs):
        rows = build(data, *args, **kwargs)
        seen.append(({series.dtype for series in data.values()}, {part.dtype for part in rows if part is not None}))
        return rows
    monkeypatch.setattr(offsets, 'build_offset_arrays', spy)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        call()
    return seen


@pytest.mark.parametrize('transform', [None, 'std'])
@pytest.mark.parametrize('form', FORMS)
def test_the_series_have_64_bits_and_the_rows_have_32_bits(monkeypatch, form, transform):
    """The preprocessing hands the series on in the precision of the caller. The builder of the rows by offset turns
    them into the floats of 32 bits that the estimator reads."""
    make = FORMS[form]
    seen = _builds(monkeypatch, lambda: nmi.transfer_entropy(source=make(FAR), target=make(Y), history_window=1,
                                                             **_preprocessing(transform), **GAUSSIAN))
    assert seen
    for series, rows in seen:
        assert series == {torch.float64} and rows == {torch.float32}


KINDS = {'float64': np.float64, 'float32': np.float32, 'float16': np.float32, 'int64': np.float64,
         'int32': np.float64, 'uint32': np.float64, 'int16': np.float32, 'uint16': np.float32, 'int8': np.float32,
         'uint8': np.float32, 'bool': np.float32}


def _values(kind):
    steps = np.random.default_rng(7).integers(0, 2 if kind == 'bool' else 100, (600, 2))
    return steps.astype(kind)


@pytest.mark.parametrize('kind', KINDS)
def test_the_type_of_floats_that_keeps_every_value(kind):
    """Floats of 32 bits keep floats of at most 32 bits, whole numbers of at most 16 bits and bools. Every other
    type needs floats of 64 bits. The rule is the same for an array and for a tensor."""
    values = _values(kind)
    assert float_type_of(values) is KINDS[kind]
    kept = float_tensor(values, in_single_precision=False)
    assert kept.dtype == (torch.float32 if KINDS[kind] is np.float32 else torch.float64)
    np.testing.assert_array_equal(kept.numpy(), values.astype(KINDS[kind]))
    assert float_tensor(values).dtype == torch.float32
    if kind not in ('uint16', 'uint32'):
        tensor = torch.tensor(values)
        assert float_type_of(tensor) is KINDS[kind]
        assert float_tensor(tensor, in_single_precision=False).dtype == kept.dtype
        assert float_tensor(tensor).dtype == torch.float32


@pytest.mark.parametrize('clock', ['a regular clock', 'a pause', 'between the samples'])
@pytest.mark.parametrize('kind', KINDS)
def test_the_series_of_a_record_have_the_type_that_keeps_every_value(kind, clock):
    """The grid of a quantity over time contains the samples of a record in the type that keeps every value of the
    caller, when the plan cuts by sample number and when it reads a grid in time."""
    values, stamps = _values(kind), np.arange(600.0)
    settings = {'window_size': 1.0}
    if clock == 'a pause':
        stamps[300:] += 40.0
    if clock == 'between the samples':
        settings['interpolation_method'] = 'previous'
    series, missing, _ = one_step_series(OrderedDict(x=resolve_stream(values, stamps, 'continuous', settings)),
                                         'test')
    read = series['x']
    assert read.dtype == (torch.float32 if KINDS[kind] is np.float32 else torch.float64)
    kept = np.ones(len(read), dtype=bool) if missing is None else ~missing.rows['x']
    assert kept.sum() == 600
    np.testing.assert_array_equal(read.numpy()[kept], values.astype(KINDS[kind]))


@pytest.mark.parametrize('clock', ['a regular clock', 'a pause'])
@pytest.mark.parametrize('kind', ['float64', 'int64', 'float32'])
def test_create_dataset_gives_floats_of_32_bits_when_it_keeps_every_window(kind, clock):
    """The rows of create_dataset are the rows of a call, so they are floats of 32 bits whatever the type of the
    signal, also on a grid that keeps every window."""
    values, stamps = _values(kind), np.arange(600.0)
    if clock == 'a pause':
        stamps[300:] += 40.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rows = create_dataset(nmi.Continuous(values, timestamps=stamps), window_size=1.0, keep_every_window=True)
    assert rows.x_data.dtype == torch.float32


# ---------------------------------------------------------------------------
# The data of the caller
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('channel, time', [(None, None), ('std', None), ('zca', None), ('pca', None),
                                           ('copula', None), ('std', 'ar')])
@pytest.mark.parametrize('form', ['an array', 'a tensor', 'a record with a rate', 'a record with a pause'])
def test_a_call_leaves_the_data_of_the_caller_as_they_are(form, channel, time):
    """A series of 64 bits can share its memory with the array of the caller, so no step of a call may write into
    it."""
    source, target = _TWO.copy(), Y.copy()
    given_source, given_target = FORMS[form](source), FORMS[form](target)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nmi.transfer_entropy(source=given_source, target=given_target, history_window=1,
                             **_preprocessing(channel, time), **GAUSSIAN)
    np.testing.assert_array_equal(source, _TWO)
    np.testing.assert_array_equal(target, Y)
    if form == 'a tensor':
        np.testing.assert_array_equal(given_source.numpy(), _TWO)
        assert given_source.dtype == torch.float64


MORE_WORK = {'a permutation test': dict(permutation=nmi.Permutation(n_permutations=3)),
             'the pairs with a permutation test': dict(pairwise=True, permutation=nmi.Permutation(n_permutations=3)),
             'a stride': dict(stride=2), 'two lags': dict(lag=[0, 1]), 'both directions': dict(both_directions=True)}


@pytest.mark.parametrize('work', MORE_WORK)
@pytest.mark.parametrize('channel, time', [(None, None), ('std', None), (None, 'ar')])
@pytest.mark.parametrize('form', ['an array', 'a record with a pause'])
def test_a_call_with_more_work_leaves_the_data_of_the_caller_as_they_are(form, channel, time, work):
    """The same holds for a call with a permutation test, with the pairs of the channels, with a stride, with two
    lags and in both directions."""
    source, target = _TWO.copy(), Y.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nmi.transfer_entropy(source=FORMS[form](source), target=FORMS[form](target), history_window=1,
                             **MORE_WORK[work], **_preprocessing(channel, time), **GAUSSIAN)
    np.testing.assert_array_equal(source, _TWO)
    np.testing.assert_array_equal(target, Y)
