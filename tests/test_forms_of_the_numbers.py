# tests/test_forms_of_the_numbers.py
"""A call reads the same numbers in the same way in every form, in each place where it takes numbers.

The forms are the ones that numpy or torch does not read as they are, such as an array of objects, a view that starts
at its last row, a tensor that requires grad and a tensor of whole numbers without a sign. Complex numbers and whole
numbers beyond the range of a float are refused in each place but as labels. Values that are no numbers are refused in
each place. A direct call of an estimator without a network reads a finite value whose square is beyond the range of 64
bits. A signal of floats of 16 bits gives no warning of numpy and has the value of the same numbers in 64 bits. A
network trains on rows that lie on the GPU.
"""
import math
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
import torch

import neural_mi as nmi
from neural_mi.analysis.report import held_out_count
from neural_mi.data import create_dataset
from neural_mi.data.arrays import as_tensor, float_tensor, plain_numbers, rows_of_a_direct_call
from neural_mi.estimators.gaussian import gaussian_cmi, gaussian_mi
from neural_mi.estimators.ksg import ksg_cmi, ksg_mi

GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
NETWORK = dict(training=nmi.Training(max_epochs=1), model=nmi.Model(hidden_dim=8, embedding_dim=2), device='cpu',
               show_progress=False, seed=0)
N = 200
_RNG = np.random.default_rng(127)
# The samples, the time stamps and the spike times have at most 8 binary digits, so every type of floats holds them.
X = np.clip(np.round(16 * _RNG.standard_normal((N, 2))), -64, 64) / 16
Y = X + _RNG.standard_normal((N, 2))
STAMPS = np.arange(N, dtype=float)
LABELS = _RNG.integers(0, 3, N)
TRAINS = [np.sort(_RNG.choice(np.arange(1, 255), 80, replace=False)) / 2 for _ in range(2)]
# Three signals without a tie. A shares information with B and with C.
A = _RNG.standard_normal((N, 2))
B, C = (A + _RNG.standard_normal((N, 2)) for _ in range(2))


def _backwards(values):
    """The same values as a view that starts at the last row of its memory."""
    return values[::-1].copy()[::-1]


# Each form with the type of the plain array of the same numbers.
FORMS = {
    'an array of objects': (lambda v: v.astype(object), np.float64),
    'a big-endian array': (lambda v: v.astype('>f8'), np.float64),
    'an array of long doubles': (lambda v: v.astype(np.longdouble), np.float64),
    'a view that starts at its last row': (lambda v: _backwards(v.astype(np.float64)), np.float64),
    'such a view of 32 bits': (lambda v: _backwards(v.astype(np.float32)), np.float32),
    'a tensor that requires grad': (lambda v: torch.tensor(v, dtype=torch.float64, requires_grad=True), np.float64),
    'a tensor of bfloat16': (lambda v: torch.tensor(v, dtype=torch.bfloat16), np.float32),
}
LISTS = {
    'a list of tensors': (lambda v: list(torch.tensor(v, dtype=torch.float64)), np.float64),
    'a list of tensors that require grad': (lambda v: list(torch.tensor(v, dtype=torch.float64, requires_grad=True)),
                                            np.float64),
    'a list of tensors of bfloat16': (lambda v: list(torch.tensor(v, dtype=torch.bfloat16)), np.float32),
}

# Each place with the numbers that it takes and a call that reads them.
PLACES = {
    'rows of an estimator': (X, lambda v: nmi.mi(v, Y, **GAUSSIAN).estimate),
    'rows of a network': (X, lambda v: nmi.mi(v, Y, **NETWORK).estimate),
    'a conditioning signal': (X, lambda v: nmi.conditional_mi(Y[:, :1], Y[:, 1:], given=v, **GAUSSIAN).estimate),
    'a plain signal under a window': (X, lambda v: nmi.mi(v, Y, window_size=2, **GAUSSIAN).estimate),
    'the samples of a record': (X, lambda v: nmi.mi(nmi.Continuous(v), nmi.Continuous(Y), window_size=2,
                                                    **GAUSSIAN).estimate),
    'time stamps': (STAMPS, lambda v: nmi.mi(nmi.Continuous(X, timestamps=v), nmi.Continuous(Y, timestamps=STAMPS),
                                             window_size=2.0, **GAUSSIAN).estimate),
    'spike times': (TRAINS[0], lambda v: nmi.mi(nmi.Spikes([v, TRAINS[1]], bin_size=1.0),
                                                nmi.Continuous(Y, timestamps=STAMPS), window_size=4.0,
                                                **GAUSSIAN).estimate),
    'labels': (LABELS, lambda v: nmi.mi(nmi.Categorical(v), nmi.Continuous(Y), window_size=2, **GAUSSIAN).estimate),
    'a plain signal over time': (X, lambda v: nmi.transfer_entropy(source=v, target=Y, history_window=2,
                                                                   **GAUSSIAN).estimate),
    'a record over time': (X, lambda v: nmi.transfer_entropy(source=nmi.Continuous(v), target=nmi.Continuous(Y),
                                                             history_window=2, **GAUSSIAN).estimate),
    'gaussian_mi': (X, lambda v: gaussian_mi(v, Y)),
    'gaussian_cmi': (X, lambda v: gaussian_cmi(Y[:, :1], Y[:, 1:], v)),
    'ksg_mi': (X, lambda v: ksg_mi(v, Y)),
    'ksg_cmi': (X, lambda v: ksg_cmi(Y[:, :1], Y[:, 1:], v)),
    'rows of create_dataset': (X, lambda v: create_dataset(v, Y).x_data.tolist()),
    'samples of create_dataset': (X, lambda v: create_dataset(nmi.Continuous(v), window_size=4).x_data.tolist()),
    'time stamps of create_dataset': (STAMPS, lambda v: create_dataset(nmi.Continuous(X, timestamps=v),
                                                                       window_size=4.0).x_data.tolist()),
    'spike times of create_dataset': (TRAINS[0], lambda v: create_dataset(nmi.Spikes([v, TRAINS[1]]),
                                                                          window_size=4.0).x_data.tolist()),
    'labels of create_dataset': (LABELS, lambda v: create_dataset(nmi.Categorical(v), window_size=4).x_data.tolist()),
}
# A plain list is no array of samples, so these two places take a list only inside a record.
NO_LIST = ('a plain signal under a window', 'a plain signal over time')


def _outcome(call):
    """What a call returns, or the error that stops it as text."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            return call()
        except Exception as error:
            return f"{type(error).__name__}: {error}"


@pytest.fixture(scope='module')
def saved_network(tmp_path_factory):
    path = str(tmp_path_factory.mktemp('network') / 'network.pt')
    nmi.mi(X, Y, output=nmi.Output(save_best_model_path=path), **NETWORK)
    return path


@pytest.mark.filterwarnings('ignore')
class TestEveryFormOfTheSameNumbers:
    """``reference/USING.md`` says that "the numbers of a signal can have any real type and any layout in memory". Each
    form therefore gives the result of the plain array of the same numbers, in every digit."""

    @pytest.mark.parametrize('place', PLACES)
    def test_it_gives_the_result_of_the_plain_array(self, place):
        values, call = PLACES[place]
        forms = FORMS if place in NO_LIST else {**FORMS, **LISTS}
        assert {form: _outcome(lambda: call(make(values))) for form, (make, _) in forms.items()} == {
            form: call(values.astype(kind)) for form, (_, kind) in forms.items()}

    @pytest.mark.parametrize('signal', ['x', 'y'])
    def test_it_gives_the_embeddings_of_the_plain_array(self, saved_network, signal):
        def embeddings(values):
            rows = {'x': X, 'y': Y, signal: values}
            return [side.tolist() for side in nmi.extract_embeddings(saved_network, rows['x'], rows['y'])]
        forms = {**FORMS, **LISTS}
        assert {form: _outcome(lambda: embeddings(make(X))) for form, (make, _) in forms.items()} == {
            form: embeddings(X) for form in forms}

    # An index is a whole number, so these are forms of whole numbers. The check of the indices takes every shape.
    INDICES = {'an array of objects': lambda v: v.astype(object), 'a big-endian array': lambda v: v.astype('>i8'),
               'a view that starts at its last index': _backwards, 'a tensor': torch.tensor,
               'a list of tensors': lambda v: list(torch.tensor(v)), 'a range': lambda v: range(v[0], v[-1] + 1),
               'a column': lambda v: v[:, None], 'a row': lambda v: v[None]}

    @pytest.mark.parametrize('name', ['train_indices', 'test_indices'])
    def test_the_indices_of_a_split(self, name):
        indices = {'train_indices': np.arange(150), 'test_indices': np.arange(150, N)}

        def estimate(values):
            return nmi.mi(X, Y, split=nmi.Split(**{**indices, name: values}), **NETWORK).estimate
        assert {form: _outcome(lambda: estimate(make(indices[name]))) for form, make in self.INDICES.items()} == {
            form: estimate(indices[name]) for form in self.INDICES}

    @pytest.mark.parametrize('name', ['train_indices', 'test_indices'])
    @pytest.mark.parametrize('values, shown', [(5, '5'), (np.int64(5), '5'), ([[1, 2], [3]], '[[1, 2], [3]]'),
                                               ([1.0, 2.0], '[1.0, 2.0]'), ([True, False], '[True, False]')])
    def test_indices_that_are_no_list_of_whole_numbers(self, name, values, shown):
        indices = {'train_indices': np.arange(150), 'test_indices': np.arange(150, N), name: values}
        assert _outcome(lambda: nmi.mi(X, Y, split=nmi.Split(**indices), **NETWORK)) == (
            f"ValueError: nmi.Split({name}=...) must be a list of one or more indices of the {N} rows, from 0 to "
            f"{N - 1}. It is {shown}.")

    def test_the_count_of_the_held_out_rows(self):
        """The data check of a call counts the indices in every form."""
        counts = {form: held_out_count(N, {'test_indices': make(np.arange(150, N))})
                  for form, make in self.INDICES.items()}
        assert counts == {form: N - 150 for form in counts}

    def test_time_stamps_with_a_jitter(self):
        """The library looks up the samples of each window when the time stamps have a jitter. It takes another path
        when they are evenly spaced."""
        stamps = STAMPS + np.random.default_rng(0).uniform(-1e-3, 1e-3, N)

        def estimate(values):
            return nmi.mi(nmi.Continuous(X, timestamps=values), nmi.Continuous(Y, timestamps=stamps), window_size=2.0,
                          **GAUSSIAN).estimate
        forms = {form: make for form, (make, kind) in {**FORMS, **LISTS}.items() if kind is np.float64}
        assert {form: _outcome(lambda: estimate(make(stamps))) for form, make in forms.items()} == {
            form: estimate(stamps) for form in forms}

    @pytest.mark.parametrize('bits', [8, 16, 32, 64])
    def test_tensors_of_whole_numbers_without_a_sign(self, bits):
        """numpy and torch both have these types. The tensor gives the result of the array of the same type."""
        counts = (64 + 16 * X).astype(f'uint{bits}')
        calls = {place: call for place, (values, call) in PLACES.items() if values is X}
        assert {place: _outcome(lambda: call(torch.tensor(counts))) for place, call in calls.items()} == {
            place: call(counts) for place, call in calls.items()}

    @pytest.mark.parametrize('stamps', [STAMPS, STAMPS + 0.3 * (np.arange(N) % 2)], ids=['a clock', 'no clock'])
    @pytest.mark.parametrize('interpolation_method', [None, 'linear', 'previous', 'sinc'])
    def test_the_other_objects_that_create_dataset_reads(self, stamps, interpolation_method):
        """``create_dataset`` reads a table, a tuple of rows and a memory view, whatever the time stamps and the
        interpolation of the record are."""
        def rows(values):
            record = nmi.Continuous(values, timestamps=stamps, interpolation_method=interpolation_method)
            return create_dataset(record, window_size=4.0).x_data.tolist()
        forms = {'a table': pd.DataFrame(X), 'a tuple of rows': tuple(map(tuple, X)), 'a memory view': memoryview(X)}
        assert {form: _outcome(lambda: rows(values)) for form, values in forms.items()} == {
            form: rows(X) for form in forms}

    def test_spike_times_that_are_bools(self):
        """numpy subtracts no bools. An array of them gives the rows of the list of the same bools."""
        rows_of, train = PLACES['spike times of create_dataset'][1], np.arange(80) > 40
        assert _outcome(lambda: rows_of(train)) == rows_of(train.tolist())

    def test_a_training_adds_nothing_to_the_gradient_of_the_caller(self):
        x = torch.tensor(X, dtype=torch.float32, requires_grad=True)
        nmi.mi(x, Y, **NETWORK)
        assert x.requires_grad and x.grad is None

    def test_an_array_that_torch_reads_is_not_copied(self):
        """This test pins the memory of the plain forms."""
        single, listed = X.astype(np.float32), X.tolist()
        assert plain_numbers(X) is X and plain_numbers(listed) is listed
        assert np.shares_memory(as_tensor(X).numpy(), X)
        assert np.shares_memory(as_tensor(single).numpy(), single)
        assert np.shares_memory(float_tensor(single).numpy(), single)


class TestComplexNumbers:
    """One value of a signal is one real number, so the library cannot read a complex number. The library refuses what
    it cannot do, and the message gives the reason. An imaginary part of zero changes nothing about the type. Each
    distinct label is one category, so the library reads complex labels."""

    FORMS = {'an array': lambda v: v + 0j, 'an array with imaginary parts': lambda v: v * (1 + 1j),
             'an array of 64 bits': lambda v: v.astype(np.complex64), 'a list': lambda v: (v + 0j).tolist(),
             'an array of objects': lambda v: (v + 0j).astype(object), 'a tensor': lambda v: torch.tensor(v + 0j),
             'a tensor with its conjugate bit set': lambda v: torch.tensor(v + 0j).conj()}

    @pytest.mark.parametrize('place', [place for place in PLACES if 'labels' not in place])
    def test_they_are_refused_in_each_place(self, place):
        values, call = PLACES[place]
        text = ('must be an array of one time for each sample, as a real number' if 'time stamps' in place else
                'must contain real numbers and holds complex numbers of type')
        outcomes = {form: _outcome(lambda: call(make(values))) for form, make in self.FORMS.items()}
        assert [form for form, outcome in outcomes.items() if text not in str(outcome)] == []

    @pytest.mark.filterwarnings('ignore')
    @pytest.mark.parametrize('place', ['labels', 'labels of create_dataset'])
    def test_each_distinct_label_is_one_category(self, place):
        """These labels differ in their imaginary part alone. This test pins the calls on complex labels."""
        labels, call = PLACES[place]
        for form in ('an array', 'an array of 64 bits', 'a list', 'a tensor'):
            assert call(self.FORMS[form](1j * labels)) == call(labels), form

    @pytest.mark.parametrize('signal', ['x', 'y'])
    def test_extract_embeddings_refuses_them(self, saved_network, signal):
        rows = {'x': X, 'y': Y, signal: X + 0j}
        with pytest.raises(TypeError, match=f'^`{signal}` must contain real numbers and holds complex numbers'):
            nmi.extract_embeddings(saved_network, rows['x'], rows['y'])

    @pytest.mark.parametrize('shape', [(N,), (N, 2), (N, 2, 1)])
    @pytest.mark.parametrize('form', ['an array', 'a list', 'a tensor'])
    def test_the_message_gives_a_call_that_runs(self, shape, form):
        real, imaginary = (rows[:, :math.prod(shape[1:])].reshape(shape) for rows in (X, Y[::-1]))
        data = self.FORMS[form](real + 1j * imaginary)
        advice = 'np.column_stack([np.real(data), np.imag(data)])'
        with pytest.raises(TypeError) as stop:
            gaussian_mi(data, Y)
        assert str(stop.value) == (
            f"`x` must contain real numbers and holds complex numbers of type "
            f"{'torch.complex128' if form == 'a tensor' else 'complex128'}. One value of a signal is one real number. "
            f"Pass the real part and the imaginary part as two channels, as in {advice}.")
        channels = np.concatenate([part.reshape(N, -1) for part in (real, imaginary)], axis=1)
        assert gaussian_mi(eval(advice), Y) == gaussian_mi(channels, Y)


@pytest.mark.filterwarnings('ignore')
class TestValuesThatAreNoNumbers:
    """A call refuses a signal of values that are no numbers and gives their type. The direct functions,
    ``create_dataset`` and ``extract_embeddings`` refuse them with the same text."""

    @pytest.mark.parametrize('place', PLACES)
    def test_they_are_refused_in_each_place(self, place):
        values, call = PLACES[place]
        data = values.astype(object)
        data[3] = 'word'
        assert ('must be an array of one time for each sample, as a real number' if 'time stamps' in place else
                'must contain numeric data and holds type object.') in str(_outcome(lambda: call(data)))

    @pytest.mark.parametrize('place', [place for place in PLACES if 'labels' not in place])
    def test_a_whole_number_beyond_the_range_of_a_float(self, place):
        values, call = PLACES[place]
        data = values.astype(object)
        data[3] = 10 ** 400
        assert ('must be an array of one time for each sample, as a real number' if 'time stamps' in place else
                'must contain numeric data and holds type object.') in str(_outcome(lambda: call(data)))

    @pytest.mark.parametrize('place', ['labels', 'labels of create_dataset'])
    @pytest.mark.parametrize('label', [1e300, 10 ** 400], ids=['beyond 32 bits', 'beyond a float'])
    def test_a_label_of_any_size_is_one_category(self, place, label):
        """The rows hold the code of a label and never its value. The largest of four labels has the code 3."""
        labels, call = PLACES[place]
        data, codes = labels.astype(object), labels.copy()
        data[3], codes[3] = label, 3
        assert _outcome(lambda: call(data)) == call(codes)

    @pytest.mark.parametrize('place', ['spike times', 'spike times of create_dataset'])
    def test_text_that_spells_spike_times(self, place):
        """``validation.holds_numbers`` says that "text is no number, also where it spells one". The list of text and
        the empty array of text pin the trains of text that run."""
        train, call = PLACES[place]
        for text in (train.astype(str), train.astype(str).astype(object)):
            assert 'must contain numeric data and holds type' in str(_outcome(lambda: call(text)))
        assert _outcome(lambda: call([str(time) for time in train])) == call(train)
        assert _outcome(lambda: call(train[:0].astype(str))) == call(train[:0])

    @pytest.mark.parametrize('place', ['spike times', 'spike times of create_dataset'])
    @pytest.mark.parametrize('kind', ['datetime64[s]', 'timedelta64[s]'])
    def test_dates_and_durations_as_spike_times(self, place, kind):
        train, call = PLACES[place]
        assert f'must contain numeric data and holds type {kind}.' in str(_outcome(lambda: call(train.astype(kind))))

    @pytest.mark.parametrize('name, call', [(name, call) for name, (_, call) in PLACES.items() if name in (
        'gaussian_mi', 'gaussian_cmi', 'ksg_mi', 'ksg_cmi')])
    @pytest.mark.parametrize('kind, data', [
        ('TypeError', 3.0), ('TypeError', None), ('TypeError', 'abc'), ('DataShapeError', np.array(3.0)),
        ('InsufficientDataError', np.empty((0, 2))), ('InsufficientDataError', np.empty((N, 0))),
        ('InsufficientDataError', [])], ids=str)
    def test_a_direct_call_without_rows(self, name, call, kind, data):
        """The message says what the call needs and what it got. A number, None and a text are no array. An array of a
        single value has no axis of rows. An array without a row is too little data."""
        argument = 'z' if 'cmi' in name else 'x'
        assert _outcome(lambda: call(data)) == (
            f"{kind}: `{argument}` must be an array of one or more rows. It is {data!r}.")

    @pytest.mark.parametrize('name, call', [(name, call) for name, (_, call) in PLACES.items() if name in (
        'gaussian_mi', 'gaussian_cmi', 'ksg_mi', 'ksg_cmi')])
    def test_a_direct_call_with_rows_that_form_no_array_or_no_pairs(self, name, call):
        """A list of parts with different shapes is no array of rows. Arguments with different numbers of rows give no
        row for each observation."""
        argument = 'z' if 'cmi' in name else 'x'
        assert _outcome(lambda: call([X, X[:, :1]])) == (
            f"DataShapeError: `{argument}` is a list of parts with different shapes, such as {X.shape} and "
            f"{X[:, :1].shape}, so it has no rows. A signal has the shape (n_samples, n_channels).")
        counts = {'x': N, 'y': N, **({'z': N} if 'cmi' in name else {}), argument: N - 1}
        named = [f'`{key}` has {n}' for key, n in counts.items()]
        assert _outcome(lambda: call(X[:-1])) == (
            f"DataShapeError: Every argument must have the same number of rows, because one row of each is one "
            f"observation. {', '.join(named[:-1])} and {named[-1]}.")

    def test_none_among_objects_is_a_missing_value(self):
        """``None`` among objects that are numbers reads as NaN. This test pins the message that counts it."""
        data = X.astype(object)
        data[3, 1] = None
        with pytest.raises(ValueError, match='^`x` holds 1 value that is NaN or infinite, in channel 1'):
            nmi.mi(data, Y, **GAUSSIAN)

    @pytest.mark.parametrize('signal', ['x', 'y'])
    def test_extract_embeddings_refuses_them(self, saved_network, signal):
        rows = {'x': X, 'y': Y, signal: X.astype(object)}
        rows[signal][3] = 'word'
        with pytest.raises(TypeError, match=f'^`{signal}` must contain numeric data and holds type object'):
            nmi.extract_embeddings(saved_network, rows['x'], rows['y'])


class TestSquaresBeyondTheRangeOf64Bits:
    """The module ``neural_mi.estimators.gaussian`` says that its "value is invariant to the scale of each channel".
    ``reference/THEORY.md`` says of KSG that "each column is scaled to unit variance". A direct call therefore gives
    one value on every scale of a column. The square of a value above 1.3e154 is infinite in 64 bits."""

    CALLS = {
        'gaussian_mi': lambda v: gaussian_mi(A, v),
        'gaussian_cmi': lambda v: gaussian_cmi(A, v, C),
        'gaussian_cmi given it': lambda v: gaussian_cmi(A, C, v),
        'ksg_mi': lambda v: ksg_mi(A, v),
        'ksg_mi without the ranks': lambda v: ksg_mi(A, v, gaussianize=False, exclusion_window=0),
        'ksg_cmi given it': lambda v: ksg_cmi(A, C, v),
    }

    # KSG without the ranks reads a column beside one of a much larger spread on the scale of the caller
    # (transforms.constant_channels), so its rows change their scale together.
    @pytest.mark.filterwarnings('error')
    @pytest.mark.parametrize('name, columns', [(name, columns) for name in CALLS for columns in ([0, 1], [1])
                                               if (name, columns) != ('ksg_mi without the ranks', [1])])
    def test_the_value_is_the_same_on_every_scale(self, name, columns):
        """A power of two changes no digit, so the values agree in every digit. The powers up to 500 pin the calls
        whose squares are finite."""
        values = {}
        for power in (0, 100, 500, 508, 512, 1000, 1020):
            rows = B.copy()
            rows[:, columns] = np.ldexp(rows[:, columns], power)
            values[power] = self.CALLS[name](rows)
        assert values == {power: values[0] for power in values}

    @pytest.mark.filterwarnings('error')
    @pytest.mark.parametrize('value', [1e39, 1e155, 1e200, 1.7e308, -1e200])
    def test_one_large_value_against_exact_arithmetic(self, value):
        """The value of one channel for each signal is -0.5 * log(1 - r ** 2). Fractions give r without a rounding,
        whatever the size of the numbers."""
        y = B[:, 0].copy()
        y[7] = value
        x_exact, y_exact = ([Fraction(v) for v in column] for column in (A[:, 0], y))
        x_exact, y_exact = ([v - sum(column) / N for v in column] for column in (x_exact, y_exact))
        squared = (sum(p * q for p, q in zip(x_exact, y_exact)) ** 2
                   / (sum(p * p for p in x_exact) * sum(q * q for q in y_exact)))
        assert gaussian_mi(A[:, 0], y, ridge_fraction=0.0) == pytest.approx(-0.5 * math.log(1 - squared))

    @pytest.mark.filterwarnings('error')
    @pytest.mark.parametrize('value', [1e155, 1e200, 1.7e308])
    def test_one_large_value_keeps_its_place_in_the_ranks_of_ksg(self, value):
        """1e39 is the largest value of its column as well. Its square is finite."""
        rows, reference = B.copy(), B.copy()
        rows[7, 1], reference[7, 1] = value, 1e39
        assert ksg_mi(A, rows) == ksg_mi(A, reference)

    def test_rows_with_finite_variances_stay_as_they_are(self):
        """This test pins the rows of every other direct call."""
        rows = B.copy()
        rows[7, 1] = 1e154
        assert rows_of_a_direct_call(x=rows)[0] is rows


@pytest.mark.skipif(not (torch.backends.mps.is_available() or torch.cuda.is_available()), reason='needs a GPU')
@pytest.mark.filterwarnings('ignore')
class TestTensorsOfAGPU:
    """A tensor of a GPU gives the result of the array of the same numbers of 32 bits, in each place that takes
    numbers. A Mac has no floats of 64 bits on its GPU."""

    DEVICE = 'cuda' if torch.cuda.is_available() else 'mps'

    def _on_the_gpu(self, values):
        return torch.tensor(np.asarray(values), dtype=torch.float32).to(self.DEVICE)

    @pytest.mark.parametrize('place', PLACES)
    def test_it_gives_the_result_of_the_array(self, place):
        values, call = PLACES[place]
        assert _outcome(lambda: call(self._on_the_gpu(values))) == call(np.asarray(values, dtype=np.float32))
        if place not in NO_LIST:
            assert _outcome(lambda: call(list(self._on_the_gpu(values)))) == call(np.asarray(values, dtype=np.float32))

    def test_the_indices_of_a_split(self):
        indices = {'train_indices': torch.arange(150), 'test_indices': torch.arange(150, N)}
        on_the_gpu = {name: values.to(self.DEVICE) for name, values in indices.items()}
        assert nmi.mi(X, Y, split=nmi.Split(**on_the_gpu), **NETWORK).estimate == nmi.mi(
            X, Y, split=nmi.Split(**indices), **NETWORK).estimate

    TRAININGS = {
        'rows': lambda **k: nmi.mi(X, Y, **k),
        'windows': lambda **k: nmi.mi(nmi.Continuous(X), nmi.Continuous(Y), window_size=4, **k),
        'a grid over the scaling of the input': lambda **k: nmi.mi(
            X, Y, sweep_grid={'use_input_scaling': [True, False]}, **k),
        'two terms': lambda **k: nmi.conditional_mi(X, Y, given=X[:, :1] + Y[:, 1:], **k),
    }

    @pytest.mark.parametrize('dataset_device', ['auto', DEVICE])
    @pytest.mark.parametrize('name', TRAININGS)
    def test_a_training_on_rows_that_lie_there(self, name, dataset_device):
        """``Training(dataset_device='auto')`` puts the rows on the compute device (``reference/PARAMETERS.md``). The
        network then trains as it does on rows of the CPU. The scaling of the input reads the statistics of the
        rows."""
        def estimates(where):
            training = nmi.Training(max_epochs=2, dataset_device=where)
            result = self.TRAININGS[name](**{**NETWORK, 'training': training, 'device': self.DEVICE})
            return result.dataframe['estimate_mean'].tolist()
        assert estimates(dataset_device) == pytest.approx(estimates('cpu'), abs=1e-4)


class TestFloatsOf16Bits:
    """A warning is for what may change how a result should be read. The check of the values compares a signal with the
    range of the rows of a call. The largest number of 32 bits is infinite in 16 bits, and every finite float of 16
    bits lies in the range."""

    HALF = X.astype(np.float16)
    CALLS = {
        'rows': lambda v: nmi.mi(v, Y, **GAUSSIAN),
        'a tensor': lambda v: nmi.mi(torch.tensor(v), Y, **GAUSSIAN),
        'a window': lambda v: nmi.mi(v, Y, window_size=2, **GAUSSIAN),
        'a record': lambda v: nmi.mi(nmi.Continuous(v), nmi.Continuous(Y), window_size=2, **GAUSSIAN),
        'a signal over time': lambda v: nmi.transfer_entropy(source=v, target=Y, history_window=2, **GAUSSIAN),
        'create_dataset': lambda v: create_dataset(v, Y),
    }

    @pytest.mark.parametrize('name', CALLS)
    def test_a_signal_gives_no_warning_of_numpy(self, name):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.CALLS[name](self.HALF)
        assert [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)] == []

    @pytest.mark.filterwarnings('ignore')
    @pytest.mark.parametrize('name', [name for name in CALLS if name != 'create_dataset'])
    @pytest.mark.parametrize('transform', ['std', 'zca', 'pca', 'copula'])
    def test_a_transform_gives_the_value_of_the_same_numbers_in_64_bits(self, name, transform):
        """The rows of a call hold numbers of 32 bits, so the transformed values keep more digits than 16 bits have."""
        prepared = dict(preprocessing=nmi.Preprocessing(channel_transform=transform))
        calls = {
            'rows': lambda v: nmi.mi(v, Y, **prepared, **GAUSSIAN),
            'a tensor': lambda v: nmi.mi(torch.tensor(v), Y, **prepared, **GAUSSIAN),
            'a window': lambda v: nmi.mi(v, Y, window_size=2, **prepared, **GAUSSIAN),
            'a record': lambda v: nmi.mi(nmi.Continuous(v), nmi.Continuous(Y), window_size=2, **prepared, **GAUSSIAN),
            'a signal over time': lambda v: nmi.transfer_entropy(source=v, target=Y, history_window=2, **prepared,
                                                                 **GAUSSIAN)}
        assert calls[name](self.HALF).estimate == calls[name](self.HALF.astype(np.float64)).estimate

    def test_the_check_of_the_values_keeps_its_result(self):
        """This test pins the values that pass the check and the ones that stop the call."""
        for value, count in ((65504.0, 0), (np.inf, 1), (-np.inf, 1), (np.nan, 1)):
            values = self.HALF.copy()
            values[0, 1] = value
            stopped = '`x` holds 1 value that is NaN or infinite, in channel 1.' in str(
                _outcome(lambda: nmi.mi(values, Y, **GAUSSIAN)))
            assert stopped == bool(count)
