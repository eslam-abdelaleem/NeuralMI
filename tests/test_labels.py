# tests/test_labels.py
"""Each distinct label of a categorical signal is one category, whether the labels are integers, words or dates.

The library numbers the labels in sorted order. A call on words, or on integers such as 1001, therefore gives the result
of a call on the numbers 0, 1, 2 and so on that stand for the same labels in sorted order. The tests check this for each
function that reads labels under the three encodings. They cover windows that move at each epoch and windows that stay,
windows that are cut by sample number and windows on a grid in time, and labels that are read at their time stamps. A
label that is missing and labels that cannot be sorted stop a call.
"""
import datetime
import fractions
import logging

import numpy as np
import pandas as pd
import pytest

import neural_mi as nmi
from neural_mi.data import create_dataset

pytestmark = pytest.mark.filterwarnings('ignore')

RNG = np.random.default_rng(0)
N = 300
WORDS = np.array(['left', 'none', 'right', 'up'])
INTEGERS = np.array([-7, 3, 1001, 2 ** 40])
_STATE = np.repeat(RNG.integers(0, 4, N // 5), 5)
# Two channels of codes from 0 to 3, a second signal that shares part of them and a continuous signal that follows them.
CODES = np.stack([_STATE, np.where(RNG.random(N) < 0.8, _STATE, RNG.integers(0, 4, N))], axis=1)
OTHER = np.where(RNG.random((N, 2)) < 0.6, CODES, RNG.integers(0, 4, (N, 2)))
Y = _STATE[:, None] + RNG.normal(size=(N, 2))
STAMPS = np.sort(RNG.uniform(0, N / 50, N))

KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
TRAINING = dict(max_epochs=1, batch_size=32)
NETWORK = dict(training=nmi.Training(**TRAINING), model=nmi.Model(hidden_dim=8, embedding_dim=2, n_layers=1),
               device='cpu', show_progress=False, seed=0)
UNMOVED = dict(NETWORK, training=nmi.Training(use_random_window_offset=False, **TRAINING))
SHARED = dict(NETWORK, model=nmi.Model(hidden_dim=8, n_layers=1), embedding_dims=[1], n_restarts=1)
TRIALS = nmi.Permutation(n_permutations=2, warn_permutations_below=1)

# Each call takes the maker of a record of labels, the labels of CODES and those of OTHER.
CALLS = {
    'an estimator without a network': lambda r, x, z: nmi.mi(r(x), nmi.Continuous(Y), window_size=4, **KSG),
    'windows that move': lambda r, x, z: nmi.mi(r(x), r(z), window_size=4, **NETWORK),
    'windows that stay': lambda r, x, z: nmi.mi(r(x), r(z), window_size=4, **UNMOVED),
    'a grid in time': lambda r, x, z: nmi.mi(
        r(x, timestamps=np.arange(N) / 30.0),
        nmi.Continuous(np.repeat(Y, 2, axis=0)[:500], timestamps=np.arange(500) / 50.0), window_size=0.25, **NETWORK),
    'labels at their time stamps': lambda r, x, z: nmi.mi(
        r(x, timestamps=STAMPS, sample_rate=50.0, reading_method='timestamps'),
        nmi.Continuous(Y, timestamps=np.arange(N) / 50.0), window_size=0.2, **NETWORK),
    'the rigorous correction': lambda r, x, z: nmi.mi(r(x), nmi.Continuous(Y), window_size=2,
                                                      rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), **GAUSSIAN),
    'a permutation test': lambda r, x, z: nmi.mi(r(x), nmi.Continuous(Y), window_size=4, permutation=TRIALS, **NETWORK),
    'pairs of channels': lambda r, x, z: nmi.mi(r(x), nmi.Continuous(Y), window_size=4, pairwise=True, **KSG),
    'pairs of one signal': lambda r, x, z: nmi.mi(r(x), window_size=4, pairwise=True, **NETWORK),
    'lags': lambda r, x, z: nmi.mi(r(x), nmi.Continuous(Y), window_size=4, lag=[0, 5], **KSG),
    'a grid over windows': lambda r, x, z: nmi.mi(r(x), nmi.Continuous(Y), window_size=[2, 4], **KSG),
    'a conditioning signal': lambda r, x, z: nmi.conditional_mi(
        nmi.Continuous(Y[:, :1]), nmi.Continuous(Y[:, 1:]), given=r(x), window_size=4, **NETWORK),
    'three signals': lambda r, x, z: nmi.interaction_information(r(x), nmi.Continuous(Y), r(z), window_size=4, **KSG),
    'dimensionality': lambda r, x, z: nmi.dimensionality(r(x), nmi.Continuous(Y), window_size=4, **SHARED),
    'the halves of one signal': lambda r, x, z: nmi.dimensionality(r(x), window_size=4, n_channel_splits=1, **SHARED),
    'coding precision': lambda r, x, z: nmi.coding_precision(nmi.Continuous(Y), r(x), window_size=4,
                                                             corruption_levels=[0.1], n_noise_draws=1, **NETWORK),
}
# Each form of the labels 0, 1, 2 and 3 in their sorted order.
FORMS = {
    'an array of words': lambda c: WORDS[c],
    'words as objects': lambda c: WORDS[c].astype(object),
    'a list of words': lambda c: WORDS[c].tolist(),
    'a tuple of words': lambda c: tuple(map(tuple, WORDS[c])),
    'a table of words': lambda c: pd.DataFrame(WORDS[c]),
    'a table of categories': lambda c: pd.DataFrame(WORDS[c]).astype('category'),
    'bytes': lambda c: WORDS[c].astype(bytes),
    'words that spell numbers': lambda c: np.array(['1', '10', '2', 'nan'])[c],
    'dates': lambda c: np.datetime64('2026-01-01') + c.astype('timedelta64[D]'),
    'a table of dates': lambda c: pd.DataFrame(np.datetime64('2026-01-01') + c.astype('timedelta64[D]')),
    'dates of Python': lambda c: np.array([datetime.date(2026, 1, day) for day in (1, 2, 3, 4)], dtype=object)[c],
    'durations': lambda c: c.astype('timedelta64[s]'),
    'integers with gaps': lambda c: INTEGERS[c],
    'a list of integers with gaps': lambda c: INTEGERS[c].tolist(),
    'a table of integers with gaps': lambda c: pd.DataFrame(INTEGERS[c]),
    'integers as objects': lambda c: INTEGERS[c].astype(object),
    'integers from 1 on': lambda c: c.astype(np.int8) + 1,
    'integers without a sign': lambda c: c.astype(np.uint64) + np.uint64(2 ** 63),
    'floats': lambda c: c - 1.5,
    'complex numbers': lambda c: c - 1j,
    'fractions': lambda c: np.array([fractions.Fraction(k, 3) for k in range(4)], dtype=object)[c],
}


def _numbers(result):
    """The tables of a result with every digit, and the values of each trial of a permutation test."""
    return (result.dataframe.astype(str).to_csv(), result.repeats.astype(str).to_csv(),
            result.details[0].get('null_distribution'))


class TestLabelsGiveTheResultOfTheirNumbers:
    @pytest.mark.parametrize('encoding', ['majority_vote', 'probability', 'full_trajectory'])
    @pytest.mark.parametrize('call', CALLS.values(), ids=CALLS)
    def test_in_each_function_that_reads_labels(self, call, encoding):
        def record(labels, **settings):
            return nmi.Categorical(labels, encoding_method=encoding, **settings)
        of_the_numbers = _numbers(call(record, CODES, OTHER))
        assert _numbers(call(record, WORDS[CODES], WORDS[OTHER])) == of_the_numbers
        assert _numbers(call(record, INTEGERS[CODES], INTEGERS[OTHER])) == of_the_numbers

    @pytest.mark.parametrize('make', FORMS.values(), ids=FORMS)
    def test_in_each_form(self, make):
        records = nmi.Categorical(make(CODES)), nmi.Categorical(CODES)
        rows, of_codes = (create_dataset(record, window_size=4).x_data for record in records)
        assert np.array_equal(rows, of_codes)
        call = CALLS['an estimator without a network']
        assert _numbers(call(nmi.Categorical, make(CODES), None)) == _numbers(call(nmi.Categorical, CODES, None))

    def test_the_words_of_one_channel(self):
        """A list of words is one channel, and a word is one label whatever its length."""
        channel = CODES[:, 0]
        for labels in (WORDS[channel], WORDS[channel].tolist(), pd.Series(WORDS[channel])):
            assert np.array_equal(create_dataset(nmi.Categorical(labels), window_size=4).x_data,
                                  create_dataset(nmi.Categorical(channel), window_size=4).x_data)

    def test_a_label_has_one_number_in_every_channel_of_its_signal(self):
        """The first channel has the labels 3 and 9 and the second one the labels 5 and 9, so the rows of both have the
        columns of 3, 5 and 9."""
        labels = np.stack([np.where(CODES[:, 0] < 2, 3, 9), np.where(CODES[:, 0] < 2, 5, 9)], axis=1)
        rows = create_dataset(nmi.Categorical(labels), window_size=1).x_data
        assert rows.shape == (N, 2, 3)
        assert np.array_equal(rows.argmax(axis=-1), np.searchsorted([3, 5, 9], labels))


class TestTheLineAboutTheNumbers:
    @staticmethod
    def _lines(caplog, call):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            call()
        return [record.getMessage() for record in caplog.records if 'numbers the labels' in record.getMessage()]

    @pytest.mark.parametrize('labels, listed', [
        (WORDS[CODES], "'left', 'none', 'right', 'up'"), (INTEGERS[CODES], "-7, 3, 1001, 1099511627776"),
        (CODES + 1, "1, 2, 3, 4"), (CODES / 2, "0.0, 0.5, 1.0, 1.5"),
        (np.datetime64('2026-01-01') + CODES, "2026-01-01, 2026-01-02, 2026-01-03, 2026-01-04"),
        (np.arange(N) % 12 + 5, "5, 6, 7, 8, 9, 10, 11, 12, 13, 14 and 2 more")],
        ids=['words', 'integers with gaps', 'integers from 1 on', 'floats', 'dates', 'many labels'])
    def test_it_lists_the_labels_in_the_order_of_their_numbers(self, caplog, labels, listed):
        text = f"The library numbers the labels of the signal `x` in sorted order: {listed}."
        assert self._lines(caplog, lambda: create_dataset(nmi.Categorical(labels), window_size=4)) == [text]
        assert self._lines(caplog, lambda: nmi.mi(nmi.Categorical(labels), nmi.Continuous(Y), window_size=4,
                                                  **KSG)) == [text]

    @pytest.mark.parametrize('labels', [CODES, CODES.astype(float), CODES > 1, CODES.astype(object)],
                             ids=['integers', 'floats', 'booleans', 'objects'])
    def test_labels_that_are_their_own_numbers_need_no_line(self, caplog, labels):
        assert self._lines(caplog, lambda: create_dataset(nmi.Categorical(labels), window_size=4)) == []

    @pytest.mark.parametrize('moves', [True, False])
    @pytest.mark.parametrize('settings', [dict(), dict(lag=2), dict(permutation=TRIALS)],
                             ids=['a call', 'a lag', 'a permutation test'])
    def test_a_call_says_it_once_for_all_its_pairs(self, caplog, settings, moves):
        training = nmi.Training(use_random_window_offset=moves)
        [line] = self._lines(caplog, lambda: nmi.mi(nmi.Categorical(WORDS[CODES]), pairwise=True, window_size=4,
                                                    training=training, **settings, **KSG))
        assert line.startswith("The library numbers the labels of the signal `x` ")

    def test_a_call_says_it_for_each_signal(self, caplog):
        lines = self._lines(caplog, lambda: nmi.mi(nmi.Categorical(WORDS[CODES]), nmi.Categorical(INTEGERS[OTHER]),
                                                   window_size=4, **KSG))
        assert [line.split('`')[1] for line in lines] == ['x', 'y']


PLACES = {
    'x': lambda labels: nmi.mi(nmi.Categorical(labels), nmi.Continuous(Y), window_size=4, **KSG),
    'y': lambda labels: nmi.mi(nmi.Continuous(Y), nmi.Categorical(labels), window_size=4, **KSG),
    'given': lambda labels: nmi.conditional_mi(nmi.Continuous(Y), nmi.Continuous(Y), given=nmi.Categorical(labels),
                                               window_size=4, **KSG),
    'state': lambda labels: create_dataset({'state': nmi.Categorical(labels)}, window_size=4),
}


@pytest.mark.parametrize('place', PLACES)
class TestLabelsThatStopACall:
    @pytest.mark.parametrize('missing', [None, np.nan, pd.NA, pd.NaT], ids=str)
    def test_a_missing_label_among_words(self, place, missing):
        """A sample that is NaN stops a call with the same text."""
        labels = WORDS[CODES].astype(object)
        labels[3:5, 1] = missing
        with pytest.raises(ValueError, match=f"^`{place}` holds 2 values that are NaN, infinite or masked, in "
                                             f"channel 1. Remove or fill each such value before the call.$"):
            PLACES[place](labels)

    @pytest.mark.parametrize('kind', ['datetime64[D]', 'timedelta64[s]'])
    def test_a_missing_date(self, place, kind):
        labels = CODES.astype(kind)
        labels[7, 0] = 'NaT'
        with pytest.raises(ValueError, match=f"^`{place}` holds 1 value that is NaN, infinite or masked, in "
                                             f"channel 0."):
            PLACES[place](labels)

    @pytest.mark.parametrize('labels, kinds', [
        (['a', 'b', 3], 'types int and str'), ([0, '1', 2.0], 'types float, int and str'),
        ([{'a': 1}, {'a': 2}, {'a': 3}], 'type dict')], ids=['words and a number', 'numbers and text', 'dicts'])
    def test_labels_that_cannot_be_sorted(self, place, labels, kinds):
        """Text that spells a number is a word."""
        values = np.empty(N, dtype=object)
        values[:] = [labels[code % 3] for code in CODES[:, 0]]
        with pytest.raises(TypeError, match=f"^The labels of `{place}` cannot be sorted. The library numbers the "
                                            f"labels in sorted order, so they must all be numbers, all be words or "
                                            f"all be dates. They are of the {kinds}.$"):
            PLACES[place](values)
