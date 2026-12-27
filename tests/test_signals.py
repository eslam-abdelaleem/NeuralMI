# tests/test_signals.py
"""The signals of a call carry their description.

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

FAST = dict(model=nmi.Model(embedding_dim=4, hidden_dim=16, n_layers=1), training=nmi.Training(max_epochs=3, batch_size=64),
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
        assert spikes.data is spike_times and spikes.bin_size == 0.01 and spikes.duration is None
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
        with pytest.raises(ValueError, match=r"nmi.Spikes\(bin_size=...\) of `x` must be a number above 0.0. It is -1."):
            nmi.mi(spikes, nmi.Continuous(np.sin(t)[:, None], timestamps=t), window_size=0.1, **FAST)

    def test_a_name_that_the_class_does_not_have_names_where_it_belongs(self):
        with pytest.raises(TypeError, match=r"^nmi.Spikes\(\) has no setting `window_size`\. It is an argument of mi\(\)"):
            nmi.Spikes(_spikes(), window_size=0.1)
        with pytest.raises(TypeError, match=r"^mi\(\) takes no `bin_size`\. It is a setting of nmi.Spikes\(\), as in "
                                            r"nmi.Spikes\(data, bin_size=\.\.\.\)\."):
            nmi.mi(*_pair(), bin_size=0.01)


class TestTheWindowOfACall:
    def test_spikes_beside_a_position_give_the_rows_of_today(self):
        """The form of the call with processing= built 598 windows of these signals."""
        spike_times = _spikes()
        t = np.arange(0, 60, 0.02)
        position = np.sin(t)[:, None]
        result = _quietly(lambda: nmi.mi(nmi.Spikes(spike_times, bin_size=0.01),
                                         nmi.Continuous(position, timestamps=t), window_size=0.1, **FAST))
        assert result.repeats['n_windows_built'].tolist() == [598]

    def test_one_record_gives_other_rows_in_another_call(self):
        """One description of spike times cannot know its rows, because the window of a call cuts them. The
        form of the call with processing= gave 594 rows for the window of 0.1 s without the step that a default call
        keeps at its end for the offset of the windows. create_dataset builds the rows of a default call, so the
        record gives 593 rows for 0.1 s and 118 rows for 0.5 s."""
        rng = np.random.default_rng(0)
        spike_times = [np.sort(rng.uniform(0, 60, size=600)) for _ in range(5)]
        t = np.arange(0, 60, 0.01)
        position = nmi.Continuous(np.cumsum(rng.normal(size=(t.size, 2)), axis=0), timestamps=t)
        spikes = nmi.Spikes(spike_times, bin_size=0.01)
        rows = {window: _quietly(lambda: create_dataset(spikes, position, window_size=window)).x_data.shape
                for window in (0.1, 0.5)}
        assert rows == {0.1: (593, 5, 10), 0.5: (118, 5, 50)}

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
        assert result.details[0]['channel_names_x'] == ['a', 'b', 'c']

    def test_the_names_of_the_rows_and_of_the_columns_follow_the_axes_of_the_matrix(self):
        """The rows of the matrix are the channels of X and its columns those of Y. A function with a direction
        names them after its source and its target."""
        x, y = _pair(600)
        x2, y3 = np.hstack([x, x[:, :1]])[:, :2], np.hstack([y, y[:, :1], y[:, :1]])[:, :3]
        result = _quietly(lambda: nmi.mi(nmi.Continuous(x2, channel_names=['xa0', 'xa1']),
                                         nmi.Continuous(y3, channel_names=['yb0', 'yb1', 'yb2']), pairwise=True,
                                         window_size=1, **FAST))
        entry = result.details[0]
        assert entry['estimate_matrix'].shape == (2, 3)
        assert entry['channel_names_x'] == ['xa0', 'xa1'] and entry['channel_names_y'] == ['yb0', 'yb1', 'yb2']
        directed = _quietly(lambda: nmi.transfer_entropy(source=nmi.Continuous(x2, channel_names=['xa0', 'xa1']),
                                                         target=nmi.Continuous(y3, channel_names=['yb0', 'yb1', 'yb2']),
                                                         history_window=2, pairwise=True, **FAST))
        names = directed.details[0]
        assert names['channel_names_source'] == ['xa0', 'xa1'] and names['channel_names_target'] == ['yb0', 'yb1', 'yb2']


class TestAFunctionOverTime:
    """A function over time reads each signal at its time step. Its rows are the windows of one step of each signal.
    The form of the call with processing= wrote that step as the window_size of each stream, and it gave the same
    estimates as the records. The function reads a continuous signal in the precision of the caller, and
    create_dataset gives floats of 32 bits, so the comparison rounds the rows of the function to 32 bits."""

    @staticmethod
    def _assert_rows_of_one_step(monkeypatch, source, target, step):
        read = _rows_read(monkeypatch, lambda: nmi.transfer_entropy(source=source, target=target, history_window=2,
                                                                    **FAST))
        windows = create_dataset(source, target, window_size=step, keep_every_window=True)
        assert read['x'].shape == windows.x_data.shape and read['y'].shape == windows.y_data.shape
        assert torch.equal(read['x'], windows.x_data)
        assert torch.allclose(read['y'].float(), windows.y_data, equal_nan=True)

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


_RNG = np.random.default_rng(0)
_SPIKES = [np.sort(_RNG.uniform(0, 60, 600)) for _ in range(2)]
_T = np.arange(0, 60, 0.01)
_C = np.sin(_T)[:, None] + 0.1 * _RNG.normal(size=(len(_T), 1))
_GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)


def _warned(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        call()
    return [str(w.message) for w in caught]


def test_a_function_over_time_refuses_a_signal_without_a_clock_beside_one_with_a_clock():
    """A plain array counts samples, so it has no time on the grid of a record with a clock."""
    with pytest.raises(ValueError, match="The signal `source` has a clock. The signal `target` has none"):
        nmi.transfer_entropy(source=nmi.Spikes(_SPIKES, bin_size=0.01), target=_C, history_window=1, **_GAUSSIAN)
    # Beside a record without a clock a plain array is read as the record is, one row for each sample.
    nmi.transfer_entropy(source=nmi.Continuous(_C), target=_C[::-1].copy(), history_window=1, **_GAUSSIAN)


def test_a_function_that_cuts_windows_warns_about_a_signal_without_a_clock_beside_one_with_a_clock():
    caught = _warned(lambda: create_dataset(nmi.Continuous(_C, timestamps=_T), _C, window_size=0.5))
    assert any("The signal `x` has a clock. The signal `y` has none, so its window counts samples" in w
               for w in caught)
    caught = _warned(lambda: nmi.mi(nmi.Spikes(_SPIKES, bin_size=0.1), _C, window_size=0.5, **_GAUSSIAN))
    assert any("The signal `x` has a clock. The signal `y` has none" in w for w in caught)


@pytest.mark.parametrize('record, match', [
    (nmi.Spikes(_SPIKES, bin_size=0), "nmi.Spikes\\(bin_size=...\\) of `x` must be a number above 0.0. It is 0."),
    (nmi.Continuous(_C, sample_rate=0), "nmi.Continuous\\(sample_rate=...\\) of `x` must be a number above 0.0. It is 0."),
    (nmi.Continuous(_C, timestamps=_T[::-1].copy()), "must increase from each sample to the next"),
    (nmi.Continuous(_C, timestamps=_T[:-5]), "has 6000 samples and 5995 time stamps"),
    (nmi.Continuous(_C, timestamps=np.where(_T > 30, np.nan, _T)), "hold a value that is not a finite number"),
    (nmi.Continuous(None), "nmi.Continuous\\(\\) of `x` holds no data"),
    (nmi.Spikes(_SPIKES[0], bin_size=0.1), "must be a list with one 1-D array of spike times for each neuron"),
    (nmi.Continuous([_SPIKES[0], _SPIKES[1][:500]]), "a list of arrays of different lengths, so it has no samples"),
])
def test_a_record_that_a_function_over_time_cannot_read_is_refused_under_its_own_names(record, match):
    """The step of a record is checked before the call reads it, so a message names the setting that the call
    wrote. A bad bin_size was reported as window_size, and a sample_rate of 0 divided by zero."""
    with pytest.raises(ValueError, match=match):
        nmi.active_information_storage(record, history_window=1, **_GAUSSIAN)


def test_a_window_a_rate_and_a_bin_take_a_numpy_number_and_refuse_a_bool():
    """One check reads the window, the rate, the bin and the step of a stream. It reads a NumPy number as the plain
    number. It refuses a bool, as the check of the settings does."""
    rate = nmi.mi(nmi.Continuous(_C, sample_rate=100), nmi.Continuous(_C, sample_rate=100), window_size=0.25,
                  **_GAUSSIAN).estimate
    assert nmi.mi(nmi.Continuous(_C, sample_rate=np.int64(100)), nmi.Continuous(_C, sample_rate=100),
                  window_size=np.float32(0.25), **_GAUSSIAN).estimate == rate
    binned = nmi.mi(nmi.Spikes(_SPIKES, bin_size=0.125), nmi.Spikes(_SPIKES, bin_size=0.125), window_size=1.0,
                    **_GAUSSIAN).estimate
    assert nmi.mi(nmi.Spikes(_SPIKES, bin_size=np.float32(0.125)), nmi.Spikes(_SPIKES, bin_size=0.125),
                  window_size=np.float32(1.0), **_GAUSSIAN).estimate == binned
    with pytest.raises(TypeError, match="window_size=... must be a number above 0.0. It is True."):
        nmi.mi(nmi.Continuous(_C, sample_rate=100), nmi.Continuous(_C, sample_rate=100), window_size=True, **_GAUSSIAN)


def test_timestamps_of_one_column_and_data_of_one_channel_read_as_vectors():
    as_column = nmi.active_information_storage(nmi.Continuous(_C[:, 0], timestamps=_T[:, None]), history_window=1,
                                               **_GAUSSIAN).estimate
    as_given = nmi.active_information_storage(nmi.Continuous(_C, timestamps=_T), history_window=1,
                                              **_GAUSSIAN).estimate
    assert as_column == as_given
    one_channel = nmi.mi(nmi.Continuous(_C[:, 0], timestamps=_T), nmi.Continuous(_C, timestamps=_T),
                         window_size=0.1, **_GAUSSIAN).estimate
    assert one_channel == nmi.mi(nmi.Continuous(_C, timestamps=_T), nmi.Continuous(_C, timestamps=_T),
                                 window_size=0.1, **_GAUSSIAN).estimate


def test_a_record_reads_a_list_of_samples_and_of_time_stamps_as_the_array():
    """The samples and the time stamps of a record give the same numbers as a list and as an array: with two signals,
    with the pairs of the channels of one signal and in the rows of create_dataset. A column of time stamps as a list
    gives one time for each sample, as the column as an array does."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3))
    x[:, 1] += x[:, 0]
    labels, t = rng.integers(0, 3, size=(400, 3)), np.arange(400.0)
    column = t[:, None].tolist()
    as_arrays = nmi.mi(nmi.Continuous(x, timestamps=t), nmi.Continuous(x[:, :1], timestamps=t), window_size=4,
                       **_GAUSSIAN).estimate
    as_lists = nmi.mi(nmi.Continuous(x.tolist(), timestamps=column),
                      nmi.Continuous(x[:, :1].tolist(), timestamps=t.tolist()), window_size=4, **_GAUSSIAN).estimate
    assert as_lists == as_arrays
    for record, data, estimator in ((nmi.Continuous, x, 'gaussian'), (nmi.Categorical, labels, 'ksg')):
        settings = dict(pairwise=True, window_size=4, estimator=nmi.Estimator(estimator), show_progress=False, seed=0)
        of_array = nmi.mi(record(data, timestamps=t), **settings).get('estimate_matrix')
        of_list = nmi.mi(record(data.tolist(), timestamps=column), **settings).get('estimate_matrix')
        assert np.shape(of_array) == (3, 3)
        np.testing.assert_array_equal(np.asarray(of_list), np.asarray(of_array))
    rows = create_dataset(nmi.Continuous(x.tolist(), timestamps=column), nmi.Continuous(x), window_size=4)
    np.testing.assert_array_equal(
        np.asarray(rows.stream('x').data),
        np.asarray(create_dataset(nmi.Continuous(x, timestamps=t), nmi.Continuous(x), window_size=4).stream('x').data))


def test_a_spike_bin_longer_than_the_window_warns():
    caught = _warned(lambda: create_dataset(nmi.Spikes(_SPIKES, bin_size=0.05), window_size=0.01))
    assert any("bin_size=0.05 in nmi.Spikes() of `x` is longer than window_size=0.01" in w for w in caught)
    caught = _warned(lambda: nmi.transfer_entropy(source=nmi.Spikes(_SPIKES, bin_size=0.05),
                                                  target=nmi.Continuous(_C, timestamps=_T), history_window=1,
                                                  **_GAUSSIAN))
    assert any("is longer than 0.01, the shortest time step of the signals" in w for w in caught)


def test_a_plan_names_the_signals_that_its_dataset_needs():
    built = create_dataset({'spikes': nmi.Spikes(_SPIKES, bin_size=0.1), 'position': nmi.Continuous(_C, timestamps=_T)},
                           window_size=0.5)
    with pytest.raises(ValueError, match="read the signals `x` and `y`. This plan has the signals `spikes` and "
                                         "`position`"):
        built.plan.build()


def test_a_step_without_a_window_is_named():
    with pytest.raises(ValueError, match="The call gives step_size without window_size"):
        nmi.mi(_C, _C, step_size=2, **_GAUSSIAN)


def test_the_data_check_names_the_signal_as_the_function_does():
    with pytest.raises(DataShapeError, match="^`x` holds the rows of the call as given"):
        nmi.mi(_C[:, 0], _C, **_GAUSSIAN)


# ---------------------------------------------------------------------------
# What a result records of its signals, and the words of the call in the messages of the data layer
# ---------------------------------------------------------------------------

def test_a_result_records_each_signal_under_the_argument_that_took_it():
    """`settings['signals']` holds each signal under its argument, with the class of its record and every argument
    of that class with the value that the call read. A plain array has no record. The window is recorded once."""
    import inspect
    rng = np.random.default_rng(0)
    t = np.arange(2000) * 0.01
    spikes = [np.sort(rng.uniform(0, 20, 300)) for _ in range(3)]
    pos = np.sin(t)[:, None] + 0.1 * rng.standard_normal((2000, 1))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = nmi.mi(nmi.Spikes(spikes, bin_size=0.1, channel_names=['a', 'b', 'c']), nmi.Continuous(pos, timestamps=t),
                   window_size=0.5, estimator=nmi.Estimator('ksg'), show_progress=False)
        plain = nmi.transfer_entropy(source=pos, target=pos[::-1].copy(), history_window=2,
                                     estimator=nmi.Estimator('ksg'), show_progress=False)
    x, y = r.settings['signals']['x'], r.settings['signals']['y']
    assert set(x) == {'record'} | (set(inspect.signature(nmi.Spikes).parameters) - {'data'})
    assert x['record'] == 'Spikes' and x['bin_size'] == 0.1 and x['channel_names'] == ['a', 'b', 'c']
    assert y['record'] == 'Continuous' and y['gap_factor'] == 1.5 and 'window_size' not in y
    assert r.settings['window_size'] == 0.5
    assert not [k for k in r.settings if k.startswith(('processor_', 'channel_names_'))]
    assert not [k for k in r.settings if k.startswith('processor_') or k.endswith('_time')]
    assert plain.settings['signals'] == {'source': {'record': None}, 'target': {'record': None}}


def test_the_data_layer_names_a_signal_with_the_word_of_the_call():
    rng = np.random.default_rng(0)
    source = rng.standard_normal((400, 2))
    target = np.column_stack([np.roll(source[:, 0], 1), np.ones(400)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.transfer_entropy(source=source, target=target, history_window=2, estimator=nmi.Estimator('ksg'),
                             show_progress=False)
    assert any("The signal `target` has constant channel(s) [1]" in str(w.message) for w in caught)


@pytest.mark.parametrize('call, name', [
    (lambda a, bad, w, **s: nmi.mi(a, bad, pairwise=True, **s), '`y`'),
    (lambda a, bad, w, **s: nmi.mi(bad, pairwise=True, **s), '`x`'),
    (lambda a, bad, w, **s: nmi.conditional_mi(a, bad, given=w, **s), '`y`'),
    (lambda a, bad, w, **s: nmi.conditional_mi(a, bad, given=w, pairwise=True, **s), '`y`'),
    (lambda a, bad, w, **s: nmi.conditional_mi(bad, a, given=w, pairwise=True, **s), '`x`'),
    (lambda a, bad, w, **s: nmi.conditional_mi(a, a[::-1].copy(), given=bad, pairwise=True, **s), '`given`'),
    (lambda a, bad, w, **s: nmi.transfer_entropy(source=a, target=bad, pairwise=True, history_window=2, **s),
     '`target`'),
    (lambda a, bad, w, **s: nmi.transfer_entropy(bad, pairwise=True, history_window=2, **s), '`x`'),
    (lambda a, bad, w, **s: nmi.conditional_transfer_entropy(source=a, target=bad, given=w, history_window=2, **s),
     '`target`'),
    (lambda a, bad, w, **s: nmi.conditional_transfer_entropy(source=a, target=bad, given=w, pairwise=True,
                                                            history_window=2, **s), '`target`'),
], ids=['mi with pairs', 'mi of one signal with pairs', 'conditional_mi', 'conditional_mi with pairs',
        'conditional_mi with pairs, the first signal', 'conditional_mi with pairs, the third signal',
        'transfer_entropy with pairs', 'transfer_entropy of one signal with pairs', 'conditional_transfer_entropy',
        'conditional_transfer_entropy with pairs'])
def test_a_message_names_each_signal_with_the_word_of_its_argument(call, name):
    """A message names a signal with the word of the argument that took it. It does so with the pairs of the
    channels and without them, and in a call with a third signal. The pairs of the channels of one signal name the
    signal `x`."""
    rng = np.random.default_rng(0)
    a, w = rng.normal(size=(300, 2)), rng.normal(size=(300, 1))
    bad = rng.normal(size=(300, 2))
    bad[5, 1] = np.nan
    with pytest.raises(ValueError, match=rf"^{name} holds 1 value that is NaN or infinite, in channel 1\."):
        call(a, bad, w, estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)


def test_a_worker_starts_with_the_words_of_the_call():
    """The initializer of a worker of the pool sets the words. The test puts back what it changes in this process:
    the words, the threads, the levels of the log and the mark of a worker (``messages.in_worker``)."""
    from neural_mi import messages, parallel
    from neural_mi.messages import SIGNAL_WORDS, logger, signal_name
    saved, threads, was_a_worker = dict(SIGNAL_WORDS), torch.get_num_threads(), messages.in_worker()
    levels = [logger.level] + [h.level for h in logger.handlers]
    try:
        parallel._init_worker(logger.level, threads, {'x': 'source', 'y': 'target'})
        assert signal_name('y') == '`target`'
        assert messages.in_worker()
    finally:
        messages._IN_WORKER = was_a_worker
        SIGNAL_WORDS.clear()
        SIGNAL_WORDS.update(saved)
        torch.set_num_threads(threads)
        logger.setLevel(levels[0])
        for handler, level in zip(logger.handlers, levels[1:]):
            handler.setLevel(level)
