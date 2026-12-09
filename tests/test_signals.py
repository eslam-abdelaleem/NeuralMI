# tests/test_signals.py
"""The signals of a call carry their description (step A-15 of the plan).

A signal is a plain array or a record of its kind: ``nmi.Continuous``, ``nmi.Spikes`` or ``nmi.Categorical``. A record
keeps the data and the settings and checks nothing when it is built. The function that receives it reads it. The
window of a call is an argument of the functions that cut windows. A function over time reads each signal at its
time step. ``mi(x, y, window_size=1)`` is the instantaneous MI and ``mi(x, y, window_size=10)`` the block MI of two
recordings. The snapshot records both numbers (tests/characterisation, named_instantaneous_mi and named_block_mi).
"""
import warnings

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.data import create_dataset
from neural_mi.data.plan import RowPlan
from neural_mi.exceptions import DataShapeError

FAST = dict(model=nmi.Model(embedding_dim=4, hidden_dim=16, n_layers=1), training=nmi.Training(n_epochs=3, batch_size=64),
            show_progress=False, seed=0, verbose=False)


def _quietly(call):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return call()


def _spikes(n_neurons=3, duration=60.0, n_spikes=600, seed=0):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.uniform(0, duration, n_spikes)) for _ in range(n_neurons)]


def _pair(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2)).astype(np.float32)
    return x, (x + rng.standard_normal((n, 2))).astype(np.float32)


def _rows_read(monkeypatch, call):
    """The rows of the first plan that ``call`` builds, by the name of each signal."""
    seen, rows = [], RowPlan.rows

    def spy(plan):
        built = rows(plan)
        seen.append(built['windows'])
        return built
    monkeypatch.setattr(RowPlan, 'rows', spy)
    _quietly(call)
    return seen[0]


class TestARecord:
    def test_it_holds_its_data_and_its_settings(self):
        spike_times = _spikes()
        spikes = nmi.Spikes(spike_times, bin_size=0.01)
        assert spikes.data is spike_times and spikes.bin_size == 0.01 and spikes.n_seconds is None
        assert spikes.settings() == {'bin_size': 0.01}

    def test_it_prints_its_kind_its_size_and_the_settings_that_are_set(self):
        assert repr(nmi.Spikes(_spikes(), bin_size=0.01)) == 'nmi.Spikes(3 neurons, bin_size=0.01)'
        t = np.arange(1000) / 100
        assert repr(nmi.Continuous(np.zeros((1000, 2)), timestamps=t)) == \
            'nmi.Continuous(1000 samples × 2 channels, timestamps=<1000 values>)'
        assert repr(nmi.Categorical(np.zeros(50, dtype=int))) == 'nmi.Categorical(50 samples)'

    def test_a_wrong_value_is_built_and_the_call_stops(self):
        spikes = nmi.Spikes(_spikes(), bin_size=-1)
        assert spikes.bin_size == -1
        t = np.arange(0, 60, 0.01)
        with pytest.raises(ValueError, match=r"bin_size in nmi.Spikes\(\) of `x` must be a positive number"):
            nmi.mi(spikes, nmi.Continuous(np.sin(t)[:, None], timestamps=t), window_size=0.1, **FAST)

    def test_a_name_that_the_class_does_not_have_names_where_it_belongs(self):
        with pytest.raises(TypeError, match=r"^nmi.Spikes\(\) has no setting `window_size`\. It is an argument of mi\(\)"):
            nmi.Spikes(_spikes(), window_size=0.1)
        with pytest.raises(TypeError, match=r"^mi\(\) takes no `bin_size`\. It is a setting of nmi.Spikes\(\), as in "
                                            r"nmi.Spikes\(data, bin_size=\.\.\.\)\."):
            nmi.mi(*_pair(), bin_size=0.01)


class TestTheWindowOfACall:
    def test_spikes_beside_a_position_give_the_rows_of_today(self):
        """The form of the call with processing= built 598 windows of these signals before this step removed it."""
        spike_times = _spikes()
        t = np.arange(0, 60, 0.02)
        position = np.sin(t)[:, None]
        result = _quietly(lambda: nmi.mi(nmi.Spikes(spike_times, bin_size=0.01),
                                         nmi.Continuous(position, timestamps=t), window_size=0.1, **FAST))
        assert result.runs['n_windows_built'].tolist() == [598]

    def test_one_record_gives_other_rows_in_another_call(self):
        """One description of spike times cannot know its rows, because the window of a call cuts them
        (plan/part2/established/rows_of_a_record.py). The plan printed 595 rows for the window of 0.1 s at its
        commit of 7 Dec 2026. The form of processing= gives 594 since then, and so does the record."""
        rng = np.random.default_rng(0)
        spike_times = [np.sort(rng.uniform(0, 60, size=600)) for _ in range(5)]
        t = np.arange(0, 60, 0.01)
        position = nmi.Continuous(np.cumsum(rng.normal(size=(t.size, 2)), axis=0), timestamps=t)
        spikes = nmi.Spikes(spike_times, bin_size=0.01)
        rows = {window: _quietly(lambda: create_dataset(spikes, position, window_size=window)).x_data.shape
                for window in (0.1, 0.5)}
        assert rows == {0.1: (594, 5, 10), 0.5: (119, 5, 50)}

    def test_a_record_without_a_window_stops_and_names_window_size(self):
        with pytest.raises(ValueError, match=r"the call has no window_size\. Pass window_size=\.\.\. to the function"):
            nmi.mi(nmi.Spikes(_spikes(), bin_size=0.01), _pair()[1], **FAST)

    def test_a_window_with_no_signal_to_cut_stops(self):
        rows = np.random.default_rng(0).standard_normal((300, 2, 4)).astype(np.float32)
        with pytest.raises(ValueError, match="the window has no signal to cut"):
            nmi.mi(rows, rows, window_size=2, **FAST)

    def test_a_list_of_spike_times_with_different_lengths_stops(self):
        spike_times = [np.sort(np.random.default_rng(k).uniform(0, 10, 50 + k)) for k in range(5)]
        with pytest.raises(DataShapeError) as caught:
            nmi.mi(spike_times, spike_times, window_size=0.1, **FAST)
        assert str(caught.value) == ("`x` is a list of 5 arrays with different lengths, so it has no rows. If each "
                                     "array contains the spike times of one neuron, pass nmi.Spikes(x, bin_size=...).")

    def test_the_channel_names_of_a_record_label_the_result(self):
        x, _ = _pair(600)
        x = np.hstack([x, x[:, :1]])
        result = _quietly(lambda: nmi.mi(nmi.Continuous(x, channel_names=['a', 'b', 'c']), pairwise=True,
                                         window_size=1, **FAST))
        assert result.details[0]['variable_names_x'] == ['a', 'b', 'c']


class TestAFunctionOverTime:
    """A function over time reads each signal at its time step. Its rows are the windows of one step of each signal.
    The form of the call with processing= wrote that step as the window_size of each stream, and it gave the same
    estimates as the records before this step removed it."""

    @staticmethod
    def _assert_rows_of_one_step(monkeypatch, source, target, step):
        read = _rows_read(monkeypatch, lambda: nmi.transfer_entropy(source=source, target=target, history_window=2,
                                                                    **FAST))
        windows = create_dataset(source, target, window_size=step, validate_windows=False)
        assert read['x'].shape == windows.x_data.shape and read['y'].shape == windows.y_data.shape
        assert torch.equal(read['x'], windows.x_data)
        assert torch.allclose(read['y'], windows.y_data, equal_nan=True)

    def test_it_reads_spikes_at_their_bin(self, monkeypatch):
        s1, s2 = _spikes(2, 30, 300, seed=1), _spikes(2, 30, 300, seed=2)
        self._assert_rows_of_one_step(monkeypatch, nmi.Spikes(s1, bin_size=0.05), nmi.Spikes(s2, bin_size=0.05), 0.05)

    def test_it_reads_spikes_beside_a_continuous_signal_with_a_period_of_one_bin(self, monkeypatch):
        spikes = _spikes(2, 30, 300, seed=3)
        t = np.arange(0, 30, 0.05)
        self._assert_rows_of_one_step(monkeypatch, nmi.Spikes(spikes, bin_size=0.05),
                                      nmi.Continuous(np.sin(t)[:, None], timestamps=t), 0.05)

    def test_spikes_without_a_bin_stop(self):
        with pytest.raises(ValueError, match=r"The signal `source` is a nmi.Spikes\(\) signal without bin_size"):
            nmi.transfer_entropy(source=nmi.Spikes(_spikes()), target=nmi.Spikes(_spikes(seed=1), bin_size=0.05),
                                 history_window=2, **FAST)

    def test_a_categorical_signal_stops(self):
        labels = np.random.default_rng(0).integers(0, 3, 600)
        with pytest.raises(ValueError, match=r"The signal `target` is a nmi.Categorical\(\) signal\. A function over "
                                             r"time reads one row for each time step"):
            nmi.transfer_entropy(source=nmi.Continuous(_pair(600)[0]), target=nmi.Categorical(labels),
                                 history_window=2, **FAST)
