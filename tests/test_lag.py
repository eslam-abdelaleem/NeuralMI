# tests/test_lag.py
import warnings

import pytest
import numpy as np
import pandas as pd
import neural_mi as nmi
from neural_mi.data.plan import resolve_stream
from neural_mi import Model, Training, Split
import torch
from unittest.mock import patch
from neural_mi.analysis.estimate import pair_plan
from neural_mi.data.plan import PAIR, TermRows
from neural_mi.training.trainer import TrainingRun

# Window shifting disabled so the tests see fixed rows.
MODEL_TEST = Model(embedding_dim=4, hidden_dim=16, n_layers=1)
TRAINING_TEST = Training(max_epochs=2, learning_rate=1e-4, batch_size=32,
                         patience=1, use_random_window_offset=False)

@pytest.mark.parametrize("processor_type", ["continuous", "categorical", "spike"])
def test_a_lag_of_mi(processor_type):
    """
    Tests that a list of lags runs for all processor types and returns a valid
    DataFrame with the correct columns.
    """
    if processor_type == "continuous":
        x_data, y_data, _ = nmi.generators.generate_lagged_pair(n_samples=500, lag=5)
        lag_range = range(-10, 11, 5)
        processor_params = {'window_size': 10}
    elif processor_type == "categorical":
        x_data, y_data, _ = nmi.generators.generate_categorical_pair(
            n_samples=500, n_categories=3, use_torch=False, seed=0)
        lag_range = range(-10, 11, 5)
        processor_params = {'window_size': 10}
    else: # spike
        x_data, y_data, _ = nmi.generators.generate_spike_pair(
            n_channels=10, n_windows=100, window_size=0.1, seed=0)
        lag_range = np.arange(-0.05, 0.06, 0.01)
        processor_params = {'window_size': 0.1, 'max_spikes_per_window': 10} # Added max_spikes for robustness

    record = {'continuous': nmi.Continuous, 'categorical': nmi.Categorical, 'spike': nmi.Spikes}[processor_type]
    settings = {key: value for key, value in processor_params.items() if key != 'window_size'}
    results = nmi.mi(
        record(x_data, **settings), record(y_data, **settings), window_size=processor_params['window_size'],
        n_repeats=2, model=MODEL_TEST, training=TRAINING_TEST, lag=lag_range, n_workers=1,
        seed=42)

    assert isinstance(results, nmi.results.Results)
    assert isinstance(results.dataframe, pd.DataFrame)
    assert 'lag' in results.dataframe.columns
    assert 'estimate_mean' in results.dataframe.columns
    assert len(results.dataframe) == len(lag_range)


class TestLagRecoversKnownLag:
    """A list of lags must find the lag it was given, for rows given as they are and for windows of one sample.

    With rows given as they are, the data must still be shifted by each lag. A flat profile would mean that every
    lag saw the unshifted data. The recovered peak is checked in both cases.
    """

    TRUE_LAG = 20

    def _profile(self, **run_kwargs):
        x, y, exact = nmi.generators.generate_lagged_pair(
            n_samples=4000, lag=self.TRUE_LAG, dim=1, seed=0)
        results = nmi.mi(
            np.asarray(x, dtype='float32'), np.asarray(y, dtype='float32'), lag=range(0, 41, 10),
            model=Model(embedding_dim=16, hidden_dim=64),
            training=Training(max_epochs=60, batch_size=128, patience=20,
                              learning_rate=1e-3),
            split=Split(split_method='blocked'), n_workers=1, show_progress=False, seed=0, **run_kwargs)
        df = results.dataframe
        return {int(a): float(b) for a, b in zip(df['lag'], df['estimate_mean'])}, exact

    @pytest.mark.slow
    def test_recovers_known_lag_of_rows_given_as_they_are(self):
        """Rows given as they are: each lag still shifts the data."""
        prof, _ = self._profile()
        peak = max(prof, key=prof.get)
        assert peak == self.TRUE_LAG, f"peak at {peak}, expected {self.TRUE_LAG}: {prof}"
        off_peak = [v for k, v in prof.items() if k != self.TRUE_LAG]
        assert prof[peak] > 2 * max(off_peak), (
            f"profile is nearly flat, which is what the unshifted-data bug looked "
            f"like: {prof}")

    @pytest.mark.slow
    def test_recovers_known_lag_with_windows_of_one_sample(self):
        prof, _ = self._profile(window_size=1, step_size=1)
        peak = max(prof, key=prof.get)
        assert peak == self.TRUE_LAG, f"peak at {peak}, expected {self.TRUE_LAG}: {prof}"


class TestLagShiftWindows:
    """use_random_window_offset engages for a list of lags with regular-grid data, and a
    call that asks for it gets no warning that it has no effect."""

    def test_no_false_dead_warning_when_explicitly_requested(self):
        import warnings
        np.random.seed(0)
        x = np.random.randn(2000, 2).astype('float32')
        y = np.random.randn(2000, 2).astype('float32')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.mi(nmi.Continuous(x), nmi.Continuous(y), lag=range(-2, 3), window_size=10, step_size=10,
                   model=Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                   training=Training(max_epochs=1, patience=1, use_random_window_offset=True), n_workers=1, show_progress=False,
                   seed=0)
        msgs = [str(w.message) for w in caught if 'use_random_window_offset=True) has no effect' in str(w.message)]
        assert not msgs, f"Did not expect a use_random_window_offset warning; got: {msgs}"

    def test_n_windows_reflects_true_window_count_not_raw_samples(self):
        """n_windows_built counts windows, not raw samples: with
        window_size > 1 it must be strictly smaller than the sample count."""
        np.random.seed(0)
        T, window_size = 2000, 10
        x = np.random.randn(T, 2).astype('float32')
        y = np.random.randn(T, 2).astype('float32')
        results = nmi.mi(nmi.Continuous(x), nmi.Continuous(y), lag=range(0, 1), window_size=window_size,
                         step_size=window_size, model=Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                         training=Training(max_epochs=1, patience=1, use_random_window_offset=True), n_workers=1,
                         show_progress=False, seed=0)
        # Canonical column name, shared with every other mode (task.py's).
        n_windows = results.repeats['n_windows_built'].iloc[0]
        raw_sample_count = T  # lag=0 -> no truncation
        assert n_windows < raw_sample_count, (
            f"n_windows={n_windows} should be well below the raw sample count "
            f"({raw_sample_count}) once window_size={window_size} windowing is accounted for"
        )


# --- Task Routing Tests ---

def test_task_parameter_routing():
    """Proves that run_training_task correctly passes new parameters to the Trainer."""
    from neural_mi.analysis.task import Task, run_training_task
    
    # Dummy data
    x_data = torch.randn(10, 2)
    y_data = torch.randn(10, 2)
    
    # The new parameters we want to test
    params = {
        'critic': 'separable',
        'learning_rate': 0.01,
        'estimator': 'infonce',
        'max_epochs': 1,
        'batch_size': 5,
        'patience': 1,
        'hidden_dim': 8,
        'n_layers': 1,
        'embedding_dim': 4,
        'use_variational': False,
        'encoder': 'mlp',
        'max_rows_at_once': 512,
        'kernel_size': 3,
        'use_bidirectional': False,
        'n_heads': 4,
        # Our newly wired parameters:
        'max_eval_rows': 42,
        'track_embedding_spectrum': True,
    }
    
    # We patch Trainer.train to intercept the call and check the settings it receives
    with patch('neural_mi.analysis.task.Trainer.train') as mock_train:
        # Mock train to return dummy results
        mock_train.return_value = TrainingRun({'train_mi': 1.0, 'test_mi': 1.0, 'test_mi_history': [1.0]},
                                              np.arange(1), None, None)
        
        # Run the task
        # X and Y are records that the task windows (data.plan.Stream), with a window of 2 samples.
        x, y = (resolve_stream(data, None, 'continuous', {'window_size': 2}) for data in (x_data, y_data))
        run_training_task(Task(TermRows(pair_plan(x, y, params), PAIR), params))
        
        # Verify trainer.train was called exactly once
        assert mock_train.call_count == 1
        
        # The settings that the task passed to trainer.train, the second argument after the dataset
        settings = mock_train.call_args[0][1]

        # Assert the new parameters made it through the pipeline
        assert settings['max_eval_rows'] == 42
        assert settings['track_embedding_spectrum'] is True


# --- the lag follows the time settings of its call ---
#
# In the data Y is X three samples later at 100 Hz. A call that pairs X at t with Y at t + 3 samples gives about
# 1.8 nats with KSG, and every other pairing gives about 0.

KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
N, RATE = 3000, 100.0
_rng = np.random.default_rng(0)
BASE = _rng.normal(size=(N + 3, 1))
X, Y = BASE[3:], BASE[:N] + 0.3 * _rng.normal(size=(N, 1))
T = np.arange(N) / RATE
HIGH, LOW = 1.0, 0.3


def _estimates(result):
    return [float(v) for v in result.dataframe['estimate_mean']]


def _quiet(fn):
    """The result of ``fn`` and the texts of its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = fn()
    return result, [str(w.message) for w in caught]


def _high_at(estimates, expected):
    """Whether the estimates are high exactly where ``expected`` is True."""
    return [value > HIGH for value in estimates] == list(expected) and all(
        value < LOW for value, high in zip(estimates, expected) if not high)


class TestTheKindOfTheLag:
    """The lag is a time in the unit of the window, a count of rows without a window, and a count of steps of the
    grid of a function over time."""

    def test_a_lag_with_a_window_is_a_time_read_at_the_nearest_sample(self):
        """At 100 Hz a lag of 0.035 s is 3.5 samples. The start reads the earlier sample at a tie, so 0.035 reads 3
        samples. 0.0257 reads 3 and 0.0357 reads 4."""
        result = nmi.mi(nmi.Continuous(X, sample_rate=RATE), nmi.Continuous(Y, sample_rate=RATE), window_size=0.01,
                        lag=[0.025, 0.0257, 0.035, 0.0357], **KSG)
        assert _high_at(_estimates(result), [False, True, True, False]), _estimates(result)

    def test_a_lag_of_rows_given_counts_rows(self):
        assert _high_at(_estimates(nmi.mi(X, Y, lag=[2, 3, 4], **KSG)), [False, True, False])
        assert _estimates(nmi.mi(X, Y, lag=3.0, **KSG))[0] > HIGH
        with pytest.raises(TypeError, match=r"lag=\.\.\. must be a whole number\. It is 2\.6\. A call without a "
                                            r"window reads its rows as given, so its lag counts rows\."):
            nmi.mi(X, Y, lag=[2, 2.6], **KSG)

    def test_a_lag_of_a_function_over_time_counts_steps_of_its_grid(self):
        """The lag of transfer_entropy counts steps, also for signals with a sample rate. With one step of history
        the future of Y at t + 3 is X at t, so the lag of 2 steps pairs them."""
        plain = nmi.transfer_entropy(source=X, target=Y, history_window=1, lag=[1, 2, 3], **KSG)
        timed = nmi.transfer_entropy(source=nmi.Continuous(X, sample_rate=RATE),
                                     target=nmi.Continuous(Y, sample_rate=RATE), history_window=1, lag=[1, 2, 3],
                                     **KSG)
        assert _high_at(_estimates(timed), [False, True, False])
        np.testing.assert_allclose(_estimates(timed), _estimates(plain), atol=1e-6)
        with pytest.raises(TypeError, match=r"It is 0\.02\. A function over time counts its lag in steps of its grid"):
            nmi.transfer_entropy(source=nmi.Continuous(X, sample_rate=RATE), target=nmi.Continuous(Y, sample_rate=RATE),
                                 history_window=1, lag=0.02, **KSG)


class TestALagThatIsATime:
    """A lag pairs the window of X at the time t with the window of every other signal at the time t + lag, and
    each signal is read on its own clock by the rules of its window."""

    def test_time_stamps_take_the_lag_in_their_unit(self):
        result, said = _quiet(lambda: nmi.mi(nmi.Continuous(X, timestamps=T), nmi.Continuous(Y, timestamps=T),
                                             window_size=0.01, lag=[0.02, 0.03, 0.04], **KSG))
        assert _high_at(_estimates(result), [False, True, False])
        assert not [text for text in said if 'ambiguous' in text]

    def test_a_signal_without_a_clock_takes_the_lag_in_samples_without_a_warning(self):
        result, said = _quiet(lambda: nmi.mi(nmi.Continuous(X), nmi.Continuous(Y), window_size=1, lag=3, **KSG))
        assert _estimates(result)[0] > HIGH
        assert not [text for text in said if 'lag' in text]

    def test_signals_on_different_clocks_are_each_read_on_their_own(self):
        """X has 100 Hz and Y has 50 Hz, and Y is X 0.06 s later."""
        x100, y50 = BASE[6:N + 6], BASE[:N][::2]
        result = nmi.mi(nmi.Continuous(x100, sample_rate=RATE), nmi.Continuous(y50, sample_rate=RATE / 2),
                        window_size=0.02, lag=[0.03, 0.06], **KSG)
        assert _high_at(_estimates(result), [False, True])

    def test_a_lag_between_two_samples_reads_the_nearest_sample_and_says_so(self):
        result, said = _quiet(lambda: nmi.mi(X, Y, window_size=1, lag=[2.5, 2.6, 3.5, 3.6], **KSG))
        assert _high_at(_estimates(result), [False, True, True, False])
        assert [lags['y'] for lags in result.repeats['row_lags']] == [2.0, 3.0, 3.0, 4.0]
        assert "In samples of the signal `y`, lag=2.5 is 2.5. The call uses a lag of 2 samples." in said

    def test_a_signal_with_an_interpolation_is_read_between_its_samples(self):
        """A lag of 2.5 samples reads Y halfway between two samples, as a clock of Y moved by 2.5 samples does."""
        lagged = nmi.mi(nmi.Continuous(X, sample_rate=RATE),
                        nmi.Continuous(Y, sample_rate=RATE, interpolation_method='linear'), window_size=0.01,
                        lag=0.025, **KSG)
        moved = nmi.mi(nmi.Continuous(X, timestamps=T),
                       nmi.Continuous(Y, timestamps=T - 0.025, interpolation_method='linear'), window_size=0.01,
                       **KSG)
        assert LOW < _estimates(lagged)[0] < HIGH
        assert _estimates(lagged)[0] == pytest.approx(_estimates(moved)[0], abs=0.02)
        assert lagged.repeats['row_lags'][0] == {'x': 0.0, 'y': 0.025}

    def test_a_pause_drops_the_windows_that_reach_into_it(self):
        """A pause of 30 s in the time stamps: the lag keeps the windows that a clock of Y moved by the lag keeps."""
        paused = T.copy()
        paused[N // 2:] += 30.0
        lagged = nmi.mi(nmi.Continuous(X, timestamps=paused), nmi.Continuous(Y, timestamps=paused),
                        window_size=0.01, lag=0.03, **KSG)
        moved = nmi.mi(nmi.Continuous(X, timestamps=paused), nmi.Continuous(Y, timestamps=paused - 0.03),
                       window_size=0.01, **KSG)
        assert _estimates(lagged)[0] > HIGH
        assert lagged.repeats['n_windows_retained'][0] == moved.repeats['n_windows_retained'][0]

    def test_a_categorical_signal_is_read_at_the_lag(self):
        """The label is the sign of X three samples earlier."""
        label = (BASE[:N, 0] > 0).astype(int)
        result = nmi.mi(nmi.Continuous(X, timestamps=T), nmi.Categorical(label, timestamps=T), window_size=0.01,
                        lag=[0.02, 0.03], **KSG)
        estimates = _estimates(result)
        assert estimates[0] < LOW and estimates[1] > 0.9

    def test_spike_times_move_by_the_exact_lag(self):
        rng = np.random.default_rng(1)
        spikes = nmi.Spikes([np.sort(rng.uniform(0, 30, 600)) for _ in range(2)], max_spikes_per_window=10)
        result, said = _quiet(lambda: nmi.mi(nmi.Continuous(X, sample_rate=RATE), spikes, window_size=0.05,
                                             lag=0.0123, **KSG))
        assert result.repeats['row_lags'][0] == {'x': 0.0, 'y': 0.0123}
        assert not [text for text in said if text.startswith('In samples of the signal')]

    def test_the_lag_pairs_spikes_of_x_with_the_later_values_of_y(self):
        """Y has a pulse 4 s after each spike of X. Only the lag of +4 s puts a spike and a pulse into one pair of
        windows."""
        spike_times = np.array([10.0, 30.0, 50.0, 70.0, 90.0])
        stamps = np.arange(0, 100, 1.0)
        pulses = np.zeros((len(stamps), 1))
        pulses[(spike_times + 4).astype(int), 0] = 1.0
        x_stream = resolve_stream([spike_times], None, 'spike', {'window_size': 2.0, 'max_spikes_per_window': 5})
        y_stream = resolve_stream(pulses, stamps, 'continuous', {'window_size': 2.0})

        def together(lag):
            from collections import OrderedDict
            from dataclasses import replace
            from neural_mi.data.plan import RowPlan
            rows = RowPlan(OrderedDict(x=x_stream, y=replace(y_stream, lag=lag))).rows()['windows']
            spike = (rows['x'].numpy() != -1.0).any(axis=(1, 2))
            pulse = (rows['y'].numpy() > 0.5).any(axis=(1, 2))
            return int((spike & pulse).sum())

        assert together(4.0) == 4
        assert together(0.0) == 0
        assert together(-4.0) == 0

    def test_a_signal_without_a_clock_beside_one_with_a_clock_counts_samples(self):
        """The lag counts samples for the signal without a clock, as its window does, and the call says so. The
        windows of the two signals cover different times, so the test reads the lag that each signal read."""
        result, said = _quiet(lambda: nmi.mi(nmi.Continuous(X, sample_rate=RATE), Y, window_size=0.01,
                                             lag=[0.03, 3], **KSG))
        read = dict(zip(result.repeats['lag'], result.repeats['row_lags']))
        assert read == {0.03: {'x': 0.0, 'y': 0.0}, 3: {'x': 0.0, 'y': 3.0}}
        assert any('has none, so its window counts samples. Its lag counts samples as well.' in text
                   for text in said)
        assert "In samples of the signal `y`, lag=0.03 is 0.03. The call uses a lag of 0 samples." in said

    def test_a_window_that_is_no_whole_number_of_samples_warns(self):
        """The call warns once for the signals that read the window alike."""
        _, said = _quiet(lambda: nmi.mi(X, Y, window_size=2.5, **KSG))
        assert ("In samples of the signals `x` and `y`, window_size=2.5 is 2.5. Each window takes 3 samples. The "
                "windows step by 3 samples.") in said

    def test_the_conditioning_signal_moves_with_y(self):
        """W is a copy of Y with noise. At lag 3 the window of W at t + 3 explains Y at t + 3."""
        given = Y + 0.1 * np.random.default_rng(2).normal(size=(N, 1))
        result = nmi.conditional_mi(X, Y, given=given, window_size=1, lag=3, **KSG)
        assert _estimates(result)[0] < LOW


class TestNothingToRead:
    """A lag that leaves no window or no row, a lag that is not finite and an empty list stop the call before any
    work, each with its reason."""

    def test_a_lag_that_leaves_no_window_stops_before_any_training(self):
        def no_training(*args, **kwargs):
            raise AssertionError("a network trained")
        with patch('neural_mi.analysis.task.Trainer.train', no_training), pytest.raises(
                ValueError, match=r"The signals hold no window of 1 with a step of 1 with lag=5000\. At this lag the "
                                  r"windows of `y` start at its sample 5000\. The signal holds 3000 samples\."):
            nmi.mi(X, Y, window_size=1, lag=[0, 5000], model=MODEL_TEST, training=TRAINING_TEST, n_workers=1,
                   show_progress=False)

    def test_a_lag_that_leaves_no_window_on_the_grid_in_time(self):
        """Y starts 0.0073 s after X, more than half a period, so the plan reads both on the grid in time."""
        with pytest.raises(ValueError, match=r"The signals share no stretch of time with lag=40\."):
            nmi.mi(nmi.Continuous(X, timestamps=T), nmi.Continuous(Y, timestamps=T + 0.0073), window_size=0.01,
                   lag=40, **KSG)

    def test_a_lag_that_leaves_no_row(self):
        with pytest.raises(ValueError, match=r"The signals hold no row with lag=-5000\. A lag of rows given pairs row i "
                                             r"of `x` with row i - 5000 of `y`\. The signals hold 3000 rows\."):
            nmi.mi(X, Y, lag=-5000, **KSG)

    @pytest.mark.parametrize('lag', [float('nan'), float('inf')])
    def test_a_lag_that_is_not_finite(self, lag):
        with pytest.raises(ValueError, match=r"lag=\.\.\. must be a finite number"):
            nmi.mi(X, Y, window_size=1, lag=lag, **KSG)

    def test_an_empty_list_of_lags(self):
        with pytest.raises(ValueError, match=r"lag is an empty list\. It needs one value at least\."):
            nmi.mi(X, Y, window_size=1, lag=[], **KSG)

    @pytest.mark.parametrize('function', ['dimensionality', 'coding_precision'])
    def test_a_function_without_a_lag_refuses_the_key_of_a_grid(self, function):
        with pytest.raises(TypeError, match=rf"sweep_grid of {function}\(\) takes no key `lag`"):
            if function == 'dimensionality':
                nmi.dimensionality(np.hstack([X, Y, X, Y]), sweep_grid={'lag': [0, 5]}, **KSG)
            else:
                nmi.coding_precision(X, Y, corruption_levels=[0.1], sweep_grid={'lag': [0, 5]}, **KSG)


class TestTheWindowsOfALag:
    """A lag changes which windows meet. A call with a lag builds the windows of the same call at lag 0, less the
    windows that the lag pushes off the ends, on both routes of the plan."""

    @staticmethod
    def _starts(lag, time=None, y_time=None):
        from collections import OrderedDict
        from dataclasses import replace
        from neural_mi.data.plan import RowPlan
        data = np.arange(100.0).reshape(100, 1)
        x = resolve_stream(data, time, 'continuous', {'window_size': 2.0 if time is None else 0.02,
                                                      'step_size': 1.0 if time is None else 0.01})
        y = resolve_stream(data + 1000, y_time if y_time is not None else time, 'continuous',
                           dict(x.params))
        plan = RowPlan(OrderedDict(x=x, y=replace(y, lag=lag)))
        rows = plan.rows()
        return np.round(rows['times'], 9), rows['windows']['y'][:, 0, 0].numpy(), plan.route

    @pytest.mark.parametrize('lag', [3, -3, 2.6])
    def test_the_windows_cut_by_sample_number(self, lag):
        at_zero, _, _ = self._starts(0)
        starts, first_of_y, route = self._starts(lag)
        assert route == 'unfold'
        reads = 3 if lag > 0 else -3
        kept = at_zero[(at_zero + reads >= 0) & (at_zero + reads <= 98)]
        np.testing.assert_array_equal(starts, kept)
        np.testing.assert_array_equal(first_of_y, 1000 + kept + reads)

    @pytest.mark.parametrize('lag', [0.03, -0.03])
    def test_the_windows_on_the_grid_in_time(self, lag):
        """Y starts 0.0073 s after X, more than half a period, so the plan reads both on the grid in time."""
        stamps = np.arange(100) / RATE
        at_zero, _, _ = self._starts(0, stamps, stamps + 0.0073)
        starts, first_of_y, route = self._starts(lag, stamps, stamps + 0.0073)
        assert route == 'grid'
        assert len(starts) < len(at_zero)
        assert set(starts) <= set(at_zero)
        np.testing.assert_allclose(np.diff(starts), 0.01)
        # Y reads the sample nearest to t + lag on its own clock, 0.0073 s late.
        np.testing.assert_array_equal(first_of_y, 1000 + np.round((starts + lag - 0.0073) * RATE + 1e-9))


class TestWhatTheCallSaysAndRecords:
    """The result records the lag that each signal read beside the lag of the call, and the log says what a lag
    pairs."""

    def test_the_result_records_the_lag_that_each_signal_read(self):
        result = nmi.mi(X, Y, window_size=1, lag=[0, 2.6], **KSG)
        assert result.repeats['row_lags'].tolist() == [{'x': 0.0, 'y': 0.0}, {'x': 0.0, 'y': 3.0}]
        assert 'row_lags' not in nmi.mi(X, Y, window_size=1, **KSG).repeats

    @pytest.mark.parametrize('lag', [2, [1, 2]])
    @pytest.mark.parametrize('function', ['mi', 'conditional_mi', 'transfer_entropy', 'conditional_transfer_entropy'])
    def test_every_function_with_a_lag_records_the_lag_that_each_signal_read(self, function, lag):
        """repeats records the lag of each signal for every repeat, also where a repeat combines several networks.
        settings holds the value that every configuration read, or each value once in the order of the call."""
        given = np.random.default_rng(5).normal(size=(len(Y), 1))
        signals = {'mi': dict(x=X, y=Y, window_size=1), 'conditional_mi': dict(x=X, y=Y, given=given, window_size=1),
                   'transfer_entropy': dict(source=X, target=Y, history_window=1),
                   'conditional_transfer_entropy': dict(source=X, target=Y, given=given, history_window=1)}[function]
        result = getattr(nmi, function)(**signals, lag=lag, **GAUSSIAN)
        read = result.repeats['row_lags'].tolist()
        assert len(read) == (1 if lag == 2 else 2) and all(isinstance(lags, dict) for lags in read)
        assert result.settings['row_lags'] == (read[0] if lag == 2 else read)

    @pytest.mark.parametrize('function', ['mi', 'conditional_mi'])
    def test_a_rigorous_fit_records_the_lag_that_each_signal_read(self, function):
        given = {'given': np.random.default_rng(5).normal(size=(len(Y), 1))} if function == 'conditional_mi' else {}
        result = getattr(nmi, function)(X, Y, **given, window_size=1, lag=2, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]),
                                        **GAUSSIAN)
        assert result.repeats['row_lags'].tolist() == [result.settings['row_lags']]
        assert result.settings['row_lags']['y'] == 2.0

    def test_the_pairs_of_one_recording_name_the_recording(self):
        result, said = _quiet(lambda: nmi.mi(np.hstack([X, Y]), pairwise=True, window_size=1, lag=[2.5], **KSG))
        assert "In samples of the signal `x`, lag=2.5 is 2.5. The call uses a lag of 2 samples." in said
        assert result.repeats['row_lags'][0] == {'x': 0.0, 'y': 2.0}

    @pytest.mark.parametrize('call, line', [
        (lambda: nmi.mi(nmi.Continuous(X, sample_rate=RATE), nmi.Continuous(Y, sample_rate=RATE), window_size=0.01,
                        lag=0.03, **KSG),
         "At lag=0.03 the window of `x` at the time t pairs with the window of `y` at the time t + 0.03. The lag is "
         "in the unit of the window of each signal."),
        (lambda: nmi.mi(X, Y, lag=-2, **KSG), "At lag=-2 row i of `x` pairs with row i - 2 of `y`."),
        (lambda: nmi.transfer_entropy(source=X, target=Y, history_window=1, lag=2, **KSG),
         "At lag=2 step t of `source` pairs with step t + 2 of `target`. The lag counts steps of the grid of the "
         "function."),
    ])
    def test_the_log_says_what_a_lag_pairs(self, caplog, call, line):
        import logging
        with caplog.at_level(logging.INFO, logger='neural_mi'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            call()
        assert line in [record.getMessage() for record in caplog.records]
