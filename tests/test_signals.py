# tests/test_signals.py
"""What a call takes as a signal and what it refuses.

A signal is an array or a record of its kind: ``nmi.Continuous``, ``nmi.Spikes`` or ``nmi.Categorical``.
"""
import numpy as np
import pytest

import neural_mi as nmi
from tests.helpers import KSG, noisy_copy, quietly, spike_trains

X, Y = noisy_copy(n=200)
T = np.arange(200) / 10.0


class TestARecord:
    def test_it_has_its_data_and_the_settings_that_the_caller_wrote(self):
        trains = spike_trains()
        record = nmi.Spikes(trains, bin_size=0.01)
        assert record.data is trains and record.settings() == {'bin_size': 0.01}

    def test_it_prints_its_kind_and_its_size(self):
        text = repr(nmi.Continuous(X, sample_rate=10.0))
        assert text == 'nmi.Continuous(200 samples × 2 channels, sample_rate=10.0)'

    def test_a_setting_that_belongs_elsewhere_is_named_with_its_place(self):
        with pytest.raises(TypeError, match='window_size'):
            nmi.Spikes(spike_trains(), window_size=1.0)

    def test_the_names_of_the_channels_label_the_result(self):
        record = nmi.Continuous(X, channel_names=['left', 'right'])
        r = quietly(nmi.mi, record, window_size=1, pairwise=True, **KSG)
        assert r.details[0]['channel_names_x'] == ['left', 'right']


class TestAMissingValue:
    """No value stands for a missing one, so the call stops and says where the value is."""

    @pytest.mark.parametrize('place, value', [('x', np.nan), ('y', np.inf), ('given', -np.inf)])
    def test_in_each_signal(self, place, value):
        signals = dict(x=X, y=Y, given=np.random.default_rng(1).standard_normal((200, 2)))
        signals[place] = signals[place].copy()
        signals[place][7, 1] = value
        with pytest.raises(ValueError, match=f'`{place}` holds 1 value.*channel 1'):
            nmi.conditional_mi(signals['x'], signals['y'], given=signals['given'], **KSG)

    def test_a_masked_value(self):
        with pytest.raises(ValueError, match='`x` holds .* masked'):
            nmi.mi(np.ma.masked_greater(X, 2.0), Y, **KSG)

    def test_a_spike_time(self):
        trains = spike_trains()
        trains[1][3] = np.nan
        with pytest.raises(ValueError, match='NaN'):
            nmi.mi(*(nmi.Spikes(a, bin_size=0.5) for a in (trains, spike_trains(seed=1))), window_size=1.0, **KSG)

    @pytest.mark.parametrize('labels', [np.array(['a', 'b', None, 'a'] * 50, dtype=object),
                                        ['a', 'b', np.nan, 'a'] * 50], ids=['an array of objects', 'a list'])
    def test_a_label(self, labels):
        with pytest.raises(ValueError, match='`x` holds 50 values'):
            nmi.mi(nmi.Categorical(labels), nmi.Continuous(Y), window_size=1, **KSG)


class TestDataThatTheLibraryCannotRead:
    @pytest.mark.parametrize('data', [np.array([['a'], ['b']] * 100), X + 1j, 'x.npy', 3.0],
                             ids=['words', 'complex numbers', 'a path', 'one number'])
    def test_values_that_are_no_real_numbers(self, data):
        for call in (lambda: nmi.mi(data, Y, **KSG), lambda: nmi.data.create_dataset(data, window_size=1)):
            with pytest.raises((TypeError, ValueError), match='`x`'):
                call()

    def test_a_record_without_a_window(self):
        with pytest.raises((TypeError, ValueError), match='window_size'):
            nmi.mi(nmi.Spikes(spike_trains()), nmi.Spikes(spike_trains(seed=1)), **KSG)
        with pytest.raises((TypeError, ValueError), match='create_dataset'):
            nmi.mi(np.zeros((200, 1, 8, 8)), nmi.Categorical(np.arange(200) % 3), **KSG)
        with pytest.raises((TypeError, ValueError), match='series'):
            nmi.transfer_entropy(source=np.zeros((200, 2, 3)), target=nmi.Continuous(Y), history_window=1, **KSG)

    def test_one_signal_where_the_quantity_needs_two(self):
        with pytest.raises((TypeError, ValueError), match='`y`'):
            nmi.mi(X, **KSG)

    def test_labels_in_a_function_over_time(self):
        with pytest.raises((TypeError, ValueError), match='Categorical'):
            nmi.transfer_entropy(source=nmi.Categorical(np.arange(200) % 3), target=nmi.Continuous(Y), history_window=2,
                                 **KSG)


class TestTimeStamps:
    def test_one_for_each_sample(self):
        with pytest.raises(ValueError, match='199'):
            nmi.mi(nmi.Continuous(X, timestamps=T[:-1]), nmi.Continuous(Y, timestamps=T), window_size=0.5, **KSG)

    def test_they_never_go_back(self):
        with pytest.raises(ValueError, match='must increase'):
            nmi.mi(nmi.Continuous(X, timestamps=T[::-1]), nmi.Continuous(Y, timestamps=T), window_size=0.5, **KSG)

    def test_a_sample_rate_that_contradicts_them(self):
        with pytest.raises(ValueError, match='sample_rate'):
            nmi.mi(nmi.Continuous(X, timestamps=T, sample_rate=25.0), nmi.Continuous(Y, timestamps=T), window_size=0.5,
                   **KSG)

    def test_a_column_of_them_and_a_list(self):
        plain = quietly(nmi.mi, *(nmi.Continuous(a, timestamps=T) for a in (X, Y)), window_size=0.5, **KSG)
        other = quietly(nmi.mi, nmi.Continuous(X, timestamps=T[:, None]), nmi.Continuous(Y, timestamps=T.tolist()),
                        window_size=0.5, **KSG)
        assert other.estimate == plain.estimate


class TestLabels:
    @pytest.mark.parametrize('labels', [
        np.array([10, 700, 3]), np.array([0.5, 1.5, -2.0]), np.array(['b', 'c', 'a']),
        np.array(['2026-01-02', '2026-01-03', '2026-01-01'], dtype='datetime64[D]')],
        ids=['whole numbers', 'numbers', 'words', 'dates'])
    def test_each_distinct_label_is_one_category(self, labels):
        code = np.random.default_rng(0).integers(0, 3, 300)
        rows = nmi.data.create_dataset(nmi.Categorical(labels[code]), window_size=1).x_data
        assert rows.shape == (300, 1, 3)
        np.testing.assert_array_equal(np.asarray(rows)[:, 0].argmax(axis=1), np.array([1, 2, 0])[code])
