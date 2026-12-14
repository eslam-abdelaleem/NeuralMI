# tests/test_lag.py
import warnings

import pytest
import numpy as np
import pandas as pd
import neural_mi as nmi
from neural_mi.analysis.lag import shift_streams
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
        msgs = [str(w.message) for w in caught if 'use_random_window_offset' in str(w.message)]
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


# --- the shift of a lag: mixed-modality lag (spike paired with non-spike) ---

def _shifted(x, y, lag, kind_x, kind_y):
    """X and Y with X moved against Y by ``lag``, as a call moves them (lag.shift_streams)."""
    shifted = shift_streams({'x': x, 'y': y}, {'x': kind_x, 'y': kind_y}, lag)
    return shifted['x'], shifted['y']


class TestShiftDataMixedModality:
    """The sign convention of the shift of a lag: for lag > 0, Y is compared against its
        own future relative to X, in every modality-pairing branch.
    """

    def test_both_continuous_unaffected(self):
        """Existing continuous-continuous behavior must be unchanged."""
        x = np.arange(10.0).reshape(10, 1)
        y = np.arange(100.0, 110.0).reshape(10, 1)
        x_sh, y_sh = _shifted(x, y, 3, 'continuous', 'continuous')
        assert x_sh.shape[0] == 7 and y_sh.shape[0] == 7
        # x's early indices paired with y's later indices (y "in the future")
        np.testing.assert_array_equal(x_sh[:, 0], np.arange(0.0, 7.0))
        np.testing.assert_array_equal(y_sh[:, 0], np.arange(103.0, 110.0))

    def test_both_spike_unaffected(self):
        """Existing spike-spike behavior (shift Y only) must be unchanged."""
        x_spikes = [np.array([1.0, 5.0])]
        y_spikes = [np.array([2.0, 6.0])]
        x_sh, y_sh = _shifted(x_spikes, y_spikes, 1.5, 'spike', 'spike')
        assert x_sh is x_spikes  # untouched
        np.testing.assert_allclose(y_sh[0], [0.5, 4.5])

    def test_continuous_x_spike_y_shifts_y_only(self):
        """X=continuous, Y=spike: dispatch is already correct today (keyed
        off Y); must keep working identically after accepting x_processor_type."""
        x = np.arange(10.0).reshape(10, 1)
        y_spikes = [np.array([2.0, 6.0])]
        x_sh, y_sh = _shifted(x, y_spikes, 1.5, 'continuous', 'spike')
        np.testing.assert_array_equal(x_sh, x)
        np.testing.assert_allclose(y_sh[0], [0.5, 4.5])

    def test_spike_x_continuous_y_does_not_crash(self):
        """X=spike, Y=continuous: the dispatch reads both sides' types, so X's
                spike-time list does not take the continuous branch.
        """
        x_spikes = [np.array([1.0, 5.0])]
        y = np.arange(10.0).reshape(10, 1)
        x_sh, y_sh = _shifted(x_spikes, y, 2.0, 'spike', 'continuous')
        np.testing.assert_array_equal(y_sh, y)  # y untouched
        np.testing.assert_allclose(x_sh[0], [3.0, 7.0])  # x shifted by +lag

    def test_spike_x_continuous_y_sign_convention_matches_true_delay(self):
        """End-to-end (through create_dataset) sign-convention check: when Y's
        real activity trails X's spikes by `true_delay` seconds, only
        lag=+true_delay must align them into the same window (matching the
        lag>0='Y in the future' convention already used for continuous-
        continuous and spike-spike)."""
        from neural_mi.data import create_dataset

        true_delay = 4.0
        x_spike_times = np.array([10.0, 30.0, 50.0, 70.0, 90.0])
        x_spikes = [x_spike_times]
        t = np.arange(0, 100, 1.0)
        y_continuous = np.zeros((len(t), 1))
        for st in x_spike_times:
            idx = int(round(st + true_delay))
            if idx < len(t):
                y_continuous[idx, 0] = 1.0

        def n_co_occurring(lag):
            x_sh, y_sh = _shifted(x_spikes, y_continuous, lag, 'spike', 'continuous')
            ds = create_dataset(nmi.Spikes(x_sh, max_spikes_per_window=5), nmi.Continuous(y_sh, timestamps=t.copy()), window_size=2.0)
            x_has_spike = (ds.x_data.numpy() != -1.0).any(axis=(1, 2))
            y_has_pulse = (ds.y_data.numpy() > 0.5).any(axis=(1, 2))
            return int((x_has_spike & y_has_pulse).sum())

        # 4 of the 5 X-spike windows have a valid paired Y window (the spike
        # at t=90 shifts its window past the end of the 100-sample series);
        # the key check is that only the correctly-signed lag co-occurs at all.
        assert n_co_occurring(true_delay) == 4
        assert n_co_occurring(0.0) == 0
        assert n_co_occurring(-true_delay) == 0

    def test_mixed_modality_logs_informational_not_warning(self, caplog, recwarn):
        """Per maintainer decision: mixed-modality shifting is surfaced as
        plain info, not a UserWarning."""
        import logging
        x_spikes = [np.array([1.0, 5.0])]
        y = np.arange(10.0).reshape(10, 1)
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            _shifted(x_spikes, y, 2.0, 'spike', 'continuous')
        assert any('The lag moves the spike times of' in r.message for r in caplog.records)
        assert len(recwarn) == 0

    @pytest.mark.parametrize('spikes_first', [True, False])
    def test_the_lines_about_a_lag_of_spike_times_give_one_unit(self, caplog, spikes_first):
        """A lag of spike times beside a signal without a sample_rate moves only the spike times, in seconds. Both
        lines of the log say seconds and name the signals with the arguments of the call."""
        import logging
        rng = np.random.default_rng(0)
        spikes = nmi.Spikes([np.sort(rng.uniform(0, 100, 300)) for _ in range(2)])
        series = nmi.Continuous(rng.normal(size=(100, 2)))
        x, y = (spikes, series) if spikes_first else (series, spikes)
        with caplog.at_level(logging.INFO, logger='neural_mi'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            nmi.mi(x, y, window_size=2.0, lag=1, estimator=nmi.Estimator('ksg'), show_progress=False)
        lines = [r.getMessage() for r in caplog.records]
        assert 'Lag units: seconds (the lag moves only spike times).' in lines
        moved = '`x` by +1 s and leaves `y`' if spikes_first else '`y` by -1 s and leaves `x`'
        assert any(f'The lag moves the spike times of {moved} at its times.' in line for line in lines)
        assert not any('samples' in line for line in lines if line.startswith('Lag units'))
