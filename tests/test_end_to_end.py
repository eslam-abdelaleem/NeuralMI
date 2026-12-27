import logging
import warnings

import pytest
import torch
import numpy as np
import pandas as pd
import neural_mi as nmi
from neural_mi import Model, Training, Output, Rigorous
from neural_mi.results import Results
from unittest.mock import patch

# Base model/training config used across multiple tests (was the BASE_PARAMS dict).
MODEL = Model(embedding_dim=8, hidden_dim=32, n_layers=1)
TRAINING = Training(max_epochs=1, learning_rate=1e-4, batch_size=64, patience=1)
NATS = Output(units='nats')

@pytest.fixture
def gaussian_data():
    """Generate pre-processed 3D correlated Gaussian data."""
    x_data, y_data, _ = nmi.generators.generate_correlated_gaussians(
        n_samples=200, n_channels=5, mi=2.0
    )
    # Shape: (n_samples, n_features, n_channels)
    x_data_3d = x_data.reshape(200, 1, 5)
    y_data_3d = y_data.reshape(200, 1, 5)
    return x_data_3d, y_data_3d

@pytest.fixture
def raw_gaussian_data():
    """Generate raw 2D correlated Gaussian data."""
    x_data, y_data, _ = nmi.generators.generate_correlated_gaussians(
        n_samples=500, n_channels=5, mi=2.0
    )
    # The call expects (time, channels) for continuous data.
    return x_data, y_data

def test_mi_returns_results_with_float(gaussian_data):
    """
    Verifies that mi() returns a Results object with a float estimate.
    """
    x_data, y_data = gaussian_data
    result = nmi.mi(x_data, y_data, model=MODEL, training=TRAINING, output=NATS, n_workers=1)
    assert isinstance(result, Results)
    assert isinstance(result.estimate, float)
    # One configuration, one repeat: one dataframe row, whose mean is the estimate.
    assert len(result.dataframe) == 1
    assert result.estimate == result.dataframe['estimate_mean'].iloc[0]
    assert len(result.repeats) == 1

def test_mi_with_a_grid_returns_results_with_dataframe(gaussian_data):
    """
    Verifies that a grid returns a Results object with a DataFrame.
    """
    x_data, y_data = gaussian_data
    sweep_grid = {'embedding_dim': [4, 8]}
    result = nmi.mi(
        x_data, y_data, model=MODEL, training=TRAINING, sweep_grid=sweep_grid, output=NATS, n_workers=1)
    assert isinstance(result, Results)
    assert isinstance(result.dataframe, pd.DataFrame)
    assert 'embedding_dim' in result.dataframe.columns
    assert len(result.dataframe) == 2


def test_a_grid_tolerates_unhashable_values(gaussian_data):
    """sweep_grid values that are themselves lists (per-layer hidden_dim)
        group correctly and come back as tuples.
    """
    x_data, y_data = gaussian_data
    sweep_grid = {'hidden_dim': [[8, 8], [16]]}
    result = nmi.mi(
        x_data, y_data, model=MODEL, training=TRAINING, sweep_grid=sweep_grid, output=NATS, n_workers=1)
    assert isinstance(result.dataframe, pd.DataFrame)
    assert len(result.dataframe) == 2
    assert set(result.dataframe['hidden_dim']) == {(8, 8), (16,)}
    assert result.estimate is None

def test_rigorous_returns_results_with_details(gaussian_data):
    """
    Verifies that rigorous=True returns a Results object with mi_estimate, dataframe, and details.
    """
    x_data, y_data = gaussian_data

    # A fixed fit of the ladder, so that the test checks how the call reports it and trains nothing.
    with patch('neural_mi.analysis.runner.run_tasks', side_effect=lambda tasks, *a, **kw: [{'train_mi': 2.0}] * len(tasks)), \
            patch('neural_mi.analysis.estimate.fit_ladders') as mock_fits:
        mock_fits.return_value = [{'estimate': 2.5, 'estimate_error': 0.1, 'slope': -0.05, 'is_reliable': True,
                                   'rungs': pd.DataFrame([{'gamma': 1, 'chunk': 0, 'train_mi': 2.0}])}]

        result = nmi.mi(x_data, y_data, rigorous=True, model=MODEL, training=TRAINING, output=NATS, n_workers=1)

    assert isinstance(result, Results)
    assert result.estimate == 2.5
    assert isinstance(result.dataframe, pd.DataFrame)
    # One repeat: the fit's own half-width is reported with the estimate.
    assert result.get('estimate_error') == 0.1
    assert result.repeats['slope'].iloc[0] == -0.05
    assert 'trainings' in result.details[0]

def test_dimensionality_returns_results_with_dataframe(raw_gaussian_data):
    """dimensionality() on X alone returns the curve over embedding dimensions,
    one dataframe row per split and embedding dimension, and the reading."""
    x_data, _ = raw_gaussian_data

    result = nmi.dimensionality(
        x_data, channel_split_method='random', n_channel_splits=2, n_restarts=1, reference_dim=4,
        embedding_dims=[1, 2], model=MODEL, training=TRAINING, output=NATS, n_workers=1, device='cpu')

    assert isinstance(result, Results)
    assert isinstance(result.dataframe, pd.DataFrame)
    df = result.dataframe
    assert sorted(set(df['channel_split_id'])) == [0, 1]
    assert sorted(set(df['embedding_dim'])) == [1, 2, 4]
    assert {'best_restart_mi', 'mi_running_max', 'participation_ratio_eig_mean', 'participation_ratio_singular_mean'} <= set(df.columns)
    # Many rows, so no single estimate.
    assert result.estimate is None
    assert len(result.repeats) == 6
    details = result.details[0]
    assert set(details['dimension_at_most_per_split']) == {0, 1}
    assert details['reference_dim'] == 4
    # The halves of these X channels are independent, so there may be no reading.
    assert 'dimension_at_most' in details and 'plateau_mi' in details

def test_run_with_continuous_processor_returns_results(raw_gaussian_data):
    """
    Tests that the raw data pipeline returns a correct Results object.
    """
    x_raw, y_raw = raw_gaussian_data
    result = nmi.mi(nmi.Continuous(x_raw), nmi.Continuous(y_raw), window_size=10, model=MODEL, training=TRAINING, output=NATS, n_workers=1)
    assert isinstance(result, Results)
    assert isinstance(result.estimate, float)

# Define the custom critic class at the module level (outside the test function)
class MyCustomCritic(nmi.models.BaseCritic):
    def __init__(self):
        super().__init__()
        # This layer's parameters will be used to connect to the graph
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, y):
        batch_size = x.shape[0]
        # Create the base tensor
        scores = torch.ones(batch_size, batch_size, device=x.device)
        # Multiply by a parameter to ensure it's part of the computation graph
        # This doesn't change the value but fixes the gradient issue.
        scores = scores + self.dummy_param * 0
        return scores, torch.tensor(0.0, device=x.device)

def test_run_with_custom_critic(gaussian_data):
    """
    Tests that the `run` function builds a custom critic from its class.
    """
    x_data, y_data = gaussian_data

    result = nmi.mi(
        x_data, y_data, model=Model(custom_critic=MyCustomCritic), training=TRAINING, n_workers=1,
        output=NATS)  # Use nats for direct comparison with np.log
    assert isinstance(result, nmi.results.Results)
    assert isinstance(result.estimate, float)

    # For a score matrix of all 1s, the InfoNCE bound is log(N) + E[diag - logsumexp]
    # which calculates to log(N) + 1 - (log(exp(1)*N)) = log(N) + 1 - (1 + log(N)) = 0.
    assert np.isclose(result.estimate, 0.0, atol=1e-6)

@patch('neural_mi.analysis.precision.run_precision_analysis')
def test_coding_precision_returns_results_with_dataframe_and_estimate(mock_precision, gaussian_data):
    """
    Verifies that coding_precision() routes correctly and formats the Results object.
    """
    x_data, y_data = gaussian_data

    # Mock the return value of the precision engine
    mock_precision.return_value = {
        'samples': [{'corruption_level': 0.0, 'mi': 2.0}, {'corruption_level': 1.0, 'mi': 0.5}],
        'dataframe': pd.DataFrame([{'corruption_level': 0.0, 'train_mi': 2.0}, {'corruption_level': 1.0, 'train_mi': 0.5}]),
        'details': {
            'baseline_mi': 2.0,
            'coding_precision': 1.0,
            'threshold_fraction': 0.9,
            'threshold_mi': 1.8,
            'corruption_method': 'rounding',
            'corrupted_signal': 'x'
        },
        'windows': {'retained_window_fraction': 1.0, 'n_windows_built': None, 'n_windows_retained': None},
    }

    result = nmi.coding_precision(
        x_data, y_data, corruption_levels=[0.5, 1.0, 2.0], corrupted_signal='x', model=MODEL, training=TRAINING,
        output=NATS, n_workers=1, device='cpu')

    # Verify the routing successfully called the engine
    mock_precision.assert_called_once()

    # Verify the final Results object formatting
    assert isinstance(result, Results)
    assert result.settings['function'] == 'coding_precision'
    assert isinstance(result.dataframe, pd.DataFrame)

    # One row per tau, so there is no single estimate; the baseline and the
    # threshold tau are read from details.
    assert result.estimate is None
    assert list(result.dataframe['corruption_level']) == [0.0, 1.0]
    assert result.get('baseline_mi') == 2.0
    assert result.get('coding_precision') == 1.0

    # The configuration's details hold the precision read; each evaluation is a row of runs.
    assert {'baseline_mi', 'coding_precision', 'corruption_method'} <= set(result.details[0])
    assert len(result.repeats) == 2


# --- Processor-level sweep and spike integration ---

MODEL_INTEGRATION = Model(embedding_dim=4, hidden_dim=16, n_layers=1)
TRAINING_INTEGRATION = Training(max_epochs=2, learning_rate=1e-4, batch_size=32, patience=1)


def test_a_grid_over_a_setting_of_a_record(raw_gaussian_data):
    """Tests a sweep over a processor parameter (window_size), distinct from model param sweeps."""
    x, y = raw_gaussian_data
    results = nmi.mi(nmi.Continuous(x), nmi.Continuous(y), model=MODEL_INTEGRATION, training=TRAINING_INTEGRATION, sweep_grid={'window_size': [5, 10]}, seed=42, n_workers=1)
    assert isinstance(results.dataframe, pd.DataFrame)
    assert len(results.dataframe) == 2


def test_rigorous_with_spike_data():
    """Full end-to-end pipeline: rigorous analysis on synthetic spike data. The fit leaves out the
    rungs whose held-out curves do not resolve, so the networks train long enough
    for every rung to resolve."""
    x_spikes, y_spikes, _ = nmi.generators.generate_spike_pair(
            n_channels=5, n_windows=1000, window_size=1.0, seed=0)
    results = nmi.mi(nmi.Spikes(x_spikes), nmi.Spikes(y_spikes), window_size=1.0, model=Model(embedding_dim=8, hidden_dim=16, n_layers=1), training=Training(max_epochs=30, learning_rate=3e-3, batch_size=32, patience=10,
                          use_random_window_offset=False), rigorous=Rigorous(n_chunks=range(1, 3)), n_workers=1, seed=42)
    assert isinstance(results, nmi.results.Results)
    assert isinstance(results.estimate, float)
    assert results.dataframe is not None and not results.dataframe.empty
    assert results.get('estimate_error') is not None
    assert 'trainings' in results.details[0]


# --- Where warnings point ---

def _run_from_a_helper(x, y):
    return nmi.mi(x, y, model=MODEL, training=Training(max_epochs=1, batch_size=512), show_progress=False)


def test_warnings_point_at_the_callers_line(raw_gaussian_data):
    """A warning names the line in the caller's code, however deep it was raised."""
    import inspect
    import warnings
    x, y = raw_gaussian_data
    x, y = x[:100], y[:100]
    call_line = inspect.getsourcelines(_run_from_a_helper)[1] + 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _run_from_a_helper(x, y)
    ours = [w for w in caught if 'reach the estimator' in str(w.message)
            or 'exceeds the' in str(w.message)]
    # One raised in the call itself, one raised inside the trainer.
    assert len(ours) == 2
    for w in ours:
        assert (w.filename, w.lineno) == (__file__, call_line), str(w.message)


def test_a_warning_in_a_worker_names_the_task_entry_point():
    """A worker has no caller's code above the library, so its task's entry point is named."""
    import multiprocessing
    import os
    import neural_mi.messages as nmi_messages
    package_file = os.path.join(os.path.dirname(nmi_messages.__file__), 'worker_entry.py')
    runner_file = os.path.join(os.path.dirname(multiprocessing.__file__), 'pool.py')
    entry, runner = {}, {}
    exec(compile("def entry():\n    return user_stacklevel()\n", package_file, 'exec'),
         {'user_stacklevel': nmi_messages.user_stacklevel}, entry)
    exec(compile("def run(fn):\n    return fn()\n", runner_file, 'exec'), {}, runner)
    # Called from a worker's task runner, the warning stays on the library's entry point.
    assert runner['run'](entry['entry']) == 1
    # Called from the caller's own code, it moves out to that code.
    assert entry['entry']() == 2


def test_every_library_warning_uses_user_stacklevel():
    """A hardcoded stacklevel breaks whenever the call depth changes."""
    import ast
    import pathlib
    package = pathlib.Path(nmi.__file__).parent
    hardcoded = []
    for path in package.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'warn' and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in ('warnings', '_warnings')):
                level = {k.arg: ast.unparse(k.value) for k in node.keywords}.get('stacklevel')
                if level != 'user_stacklevel()':
                    hardcoded.append(f"{path.relative_to(package)}:{node.lineno} stacklevel={level}")
    assert not hardcoded, hardcoded


@pytest.mark.parametrize('route', ['arrays', 'windows'])
def test_one_small_data_warning_for_both_routes(route):
    """Arrays passed in and windows the library builds get the same warning,
    below the same count, naming the scaling and the check."""
    import warnings
    rng = np.random.default_rng(0)
    n = 150 if route == 'arrays' else 150 * 10
    x = rng.standard_normal((n, 2)).astype(np.float32)
    y = (x + rng.standard_normal((n, 2))).astype(np.float32)
    window = {} if route == 'arrays' else {'window_size': 10}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(x, y, **window, model=MODEL, training=TRAINING, show_progress=False)
    small = [str(w.message) for w in caught if 'reach the estimator' in str(w.message)]
    unit = 'rows' if route == 'arrays' else 'windows'
    # Shifted windows keep a one-window margin, so 1,500 samples give 149.
    assert len(small) == 1 and small[0].startswith(f"Only {150 if route == 'arrays' else 149} {unit} reach")
    assert "N ~ d^2/I" in small[0] and "rigorous=True" in small[0]


def test_no_small_data_warning_from_two_hundred_up():
    import warnings
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2)).astype(np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(x, x + rng.standard_normal((300, 2)).astype(np.float32), model=MODEL, training=TRAINING,
               show_progress=False)
    assert not any('reach the estimator' in str(w.message) for w in caught)


def _small_data_messages(*args, **kwargs):
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(*args, model=MODEL, training=TRAINING, show_progress=False, **kwargs)
    return [str(w.message) for w in caught if 'reach the estimator' in str(w.message)]


def test_small_data_warning_on_the_spike_route():
    """Spike windows are built inside each task. The count comes from the time span."""
    rng = np.random.default_rng(0)
    spikes = [np.sort(rng.uniform(0, 10.0, 80)) for _ in range(3)]      # 10 s of spikes
    messages = _small_data_messages(nmi.Spikes(spikes), nmi.Spikes(spikes), window_size=0.1)
    assert len(messages) == 1 and messages[0].startswith("Only 9")   # about 99 windows


@pytest.mark.parametrize('lags, warns', [(range(-5, 6), False), (range(-1200, 1201, 600), True)])
def test_small_data_warning_on_the_lag_route_counts_the_largest_lag(lags, warns):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3000, 2)).astype(np.float32)
    y = (x + rng.standard_normal((3000, 2))).astype(np.float32)
    messages = _small_data_messages(x, y, lag=lags, window_size=10)
    assert bool(messages) == warns


@pytest.mark.parametrize('critic, suggested', [('separable', True), ('hybrid', True)])
def test_small_data_warning_suggests_layer_norm_only_where_it_is_off(critic, suggested):
    """norm_layer='auto' is no normalisation outside dimensionality()."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((100, 3)).astype(np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(x, x + rng.standard_normal((100, 3)).astype(np.float32),
               model=Model(embedding_dim=8, hidden_dim=32, n_layers=1, critic=critic), training=TRAINING,
               show_progress=False)
    messages = [str(w.message) for w in caught if 'reach the estimator' in str(w.message)]
    assert len(messages) == 1
    assert ("Model(norm_layer='layer')" in messages[0]) == suggested


def test_a_list_of_lags_is_the_lag_as_a_key_of_the_grid():
    """lag=[...] and sweep_grid={'lag': [...]} are one request: the lag is a key of the grid that shifts X against
    the other streams."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 2)).astype(np.float32)
    y = (np.roll(x, 1, axis=0) + 0.5 * rng.standard_normal((400, 2))).astype(np.float32)
    fast = dict(model=Model(embedding_dim=4, hidden_dim=8), training=Training(max_epochs=2, batch_size=64),
                seed=0, show_progress=False, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        by_argument = nmi.mi(x, y, lag=[0, 1, 2], **fast)
        by_grid = nmi.mi(x, y, sweep_grid={'lag': [0, 1, 2]}, **fast)
    assert by_grid.settings['config_keys'] == by_argument.settings['config_keys'] == ['lag']
    assert by_grid.repeats['estimate'].tolist() == pytest.approx(by_argument.repeats['estimate'].tolist(), rel=1e-9)


def test_equalize_rows_gives_every_point_of_a_window_grid_the_same_rows():
    """With equalize_rows=True every point of a grid that changes the number of rows keeps as many rows as the
    point with the fewest has: its first ones. The point with the fewest keeps its rows, so its estimate stays."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 2)).astype(np.float32)
    y = (np.roll(x, 1, axis=0) + 0.5 * rng.standard_normal((400, 2))).astype(np.float32)
    fast = dict(model=Model(embedding_dim=4, hidden_dim=8), training=Training(max_epochs=2, batch_size=64),
                seed=0, show_progress=False, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        whole = nmi.mi(x, y, sweep_grid={'window_size': [2, 8]}, **fast)
        cut = nmi.mi(x, y, sweep_grid={'window_size': [2, 8]}, equalize_rows=True, **fast)
    rows = {name: (result.repeats['train_eval_rows'] + result.repeats['test_eval_rows']).tolist()
            for name, result in (('whole', whole), ('cut', cut))}
    assert rows['whole'][0] > rows['whole'][1] and rows['cut'] == [rows['whole'][1]] * 2
    # The windows of each point are those of the whole recording.
    assert whole.repeats['n_windows_built'].tolist() == cut.repeats['n_windows_built'].tolist() == [199, 49]
    assert cut.repeats['estimate'].iloc[1] == pytest.approx(whole.repeats['estimate'].iloc[1], rel=1e-9)


class TestEqualizeRowsCountsTheRowsOfEveryKindOfCall:
    """equalize_rows=True gives every point of a grid that changes the rows as many rows as the point with the fewest
    has. The items of a spike signal are its neurons, so a spike signal keeps every neuron. The pairs of a function
    over time build their rows from their own two channels, so their rows are counted as the pairs build them."""

    GAUSSIAN = nmi.Estimator('gaussian')

    @staticmethod
    def _trains(n_neurons, seed):
        rng = np.random.default_rng(seed)
        return [np.sort(rng.uniform(0, 20.0, 400)) for _ in range(n_neurons)]

    @staticmethod
    def _rows(result):
        """The rows that each configuration of a result estimates on."""
        counts = []
        for cid in sorted(result.details):
            repeats = result.repeats[result.repeats['config_id'] == cid]
            trainings = result.details[cid].get('trainings')
            if 'train_eval_rows' in repeats.columns:
                counts.append(int(repeats['train_eval_rows'].iloc[0]))
            elif trainings is not None:
                counts.append(int(trainings['train_eval_rows'].max()))
            else:
                counts.append(result.details[cid].get('n_rows'))
        return counts

    @pytest.mark.parametrize('equalize', [False, True])
    def test_a_list_of_lags_on_two_spike_signals_keeps_every_pair(self, equalize):
        result = nmi.mi(nmi.Spikes(self._trains(2, 0), bin_size=0.25), nmi.Spikes(self._trains(3, 1), bin_size=0.25),
                        pairwise=True, window_size=0.5, lag=[0.0, 0.1], equalize_rows=equalize,
                        estimator=self.GAUSSIAN, show_progress=False, verbose=False)
        assert np.shape(result.details[0]['estimate_matrix']) == (2, 3)
        assert len(result.dataframe[['channel_x', 'channel_y']].drop_duplicates()) == 6

    @pytest.mark.parametrize('spikes_first', [True, False])
    def test_a_spike_signal_beside_a_continuous_signal_gives_every_lag_the_same_rows(self, spikes_first):
        spikes = nmi.Spikes(self._trains(2, 0), bin_size=0.25)
        values = nmi.Continuous(np.random.default_rng(2).standard_normal((400, 1)), sample_rate=20.0)
        signals = (spikes, values) if spikes_first else (values, spikes)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.mi(*signals, window_size=0.5, lag=[0.0, 0.1], equalize_rows=True, estimator=self.GAUSSIAN,
                            show_progress=False, verbose=False)
        rows = self._rows(result)
        assert len(rows) == 2 and rows[0] == rows[1]

    def test_every_history_window_of_a_pairwise_call_reads_the_same_rows(self, caplog):
        x = np.random.default_rng(1).standard_normal((400, 3))
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            result = nmi.transfer_entropy(x, history_window=[1, 4], pairwise=True, equalize_rows=True,
                                          estimator=self.GAUSSIAN, show_progress=False, verbose=True)
        assert self._rows(result) == [396, 396]
        assert any('every point of the grid keeps its first 396 rows' in r.getMessage() for r in caplog.records)


class TestAFunctionOverTimeReadsItsStepFromTheGrid:
    """A function over time reads one row for each time step: the bin of a spike signal or one sample of a
    continuous signal. A grid over bin_size or sample_rate gives each configuration the step of its own value, so
    each configuration computes what a separate call with its settings computes."""

    GAUSSIAN = nmi.Estimator('gaussian')

    @staticmethod
    def _spikes(**settings):
        rng = np.random.default_rng(2)
        trains = [[np.sort(rng.uniform(0, 4.2, 168))] for _ in range(2)]
        return [nmi.Spikes(train, drop_empty_windows=False, duration=4.2, **settings) for train in trains]

    @staticmethod
    def _rows(result):
        return [int(result.details[cid].get('n_rows') or 0) for cid in sorted(result.details)]

    @pytest.mark.parametrize('in_the_records', [True, False])
    def test_a_grid_over_bin_size_gives_the_rows_and_the_estimate_of_one_call_for_each_value(self, in_the_records):
        separate = []
        for size in (0.01, 0.02):
            source, target = self._spikes(bin_size=size)
            separate.append(nmi.transfer_entropy(source=source, target=target, history_window=1,
                                                 estimator=self.GAUSSIAN, show_progress=False, verbose=False))
        source, target = self._spikes(**({'bin_size': 0.01} if in_the_records else {}))
        grid = nmi.transfer_entropy(source=source, target=target, history_window=1, sweep_grid={'bin_size': [0.01, 0.02]},
                                    estimator=self.GAUSSIAN, show_progress=False, verbose=False)
        assert self._rows(grid) == [self._rows(one)[0] for one in separate]
        assert grid.repeats['estimate'].tolist() == pytest.approx([one.estimate for one in separate], rel=1e-9)

    def test_a_grid_over_sample_rate_gives_the_rows_of_one_call_for_each_value(self):
        rng = np.random.default_rng(3)
        x, y = rng.standard_normal((400, 1)), rng.standard_normal((400, 1))
        grid = nmi.transfer_entropy(source=nmi.Continuous(x), target=nmi.Continuous(y), history_window=2,
                                    sweep_grid={'sample_rate': [100.0, 50.0]}, estimator=self.GAUSSIAN,
                                    show_progress=False, verbose=False)
        separate = [nmi.transfer_entropy(source=nmi.Continuous(x, sample_rate=rate), target=nmi.Continuous(y, sample_rate=rate),
                                         history_window=2, estimator=self.GAUSSIAN, show_progress=False, verbose=False)
                    for rate in (100.0, 50.0)]
        assert self._rows(grid) == [self._rows(one)[0] for one in separate]
        assert grid.repeats['estimate'].tolist() == pytest.approx([one.estimate for one in separate], rel=1e-9)


class TestAGridOfEstimatorsIsJudgedForEachValue:
    """dimensionality() and coding_precision() read the embeddings of a trained critic. A grid over estimator gives
    each configuration the estimator of its value, so a value that trains no network stops the call, as the same
    estimator does as a fixed setting."""

    @staticmethod
    def _data():
        rng = np.random.default_rng(5)
        z = rng.standard_normal((300, 2))
        return (z @ rng.standard_normal((2, 4)) + 0.3 * rng.standard_normal((300, 4)),
                z @ rng.standard_normal((2, 4)) + 0.3 * rng.standard_normal((300, 4)))

    @pytest.mark.parametrize('function', ['dimensionality', 'coding_precision'])
    def test_a_grid_with_an_estimator_that_trains_no_network_stops_with_the_text_of_the_fixed_setting(self, function):
        x, y = self._data()
        extra = {'corruption_levels': [0.1, 1.0]} if function == 'coding_precision' else {}
        with pytest.raises(ValueError, match=rf"{function}\(\) reads the embeddings of a trained critic. "
                                             rf"nmi.Estimator\('gaussian'\) trains none"):
            getattr(nmi, function)(x, y, sweep_grid={'estimator': ['gaussian', 'ksg']}, show_progress=False,
                                   verbose=False, **extra)

    def test_a_grid_over_two_critic_estimators_runs(self):
        x, y = self._data()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.dimensionality(x, y, embedding_dims=[1, 2], sweep_grid={'estimator': ['infonce', 'smile']},
                                        model=Model(embedding_dim=4, hidden_dim=8),
                                        training=Training(max_epochs=1, batch_size=64), seed=0, show_progress=False,
                                        verbose=False)
        assert set(result.dataframe['estimator']) == {'infonce', 'smile'}


def test_equalize_rows_measures_a_signal_at_another_rate_in_its_own_samples():
    """A third signal W at twice the rate of X keeps every row of a list of lags under equalize_rows=True. Each lag
    keeps as many rows as the lag with the fewest has without the setting."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 2))
    y = np.roll(x, 2, axis=0) + 0.5 * rng.standard_normal((400, 2))
    w = nmi.Continuous(np.random.default_rng(3).standard_normal((800, 1)), sample_rate=40.0)
    rows = {}
    for equalize in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.conditional_mi(nmi.Continuous(x, sample_rate=20.0), nmi.Continuous(y, sample_rate=20.0),
                                        given=w, window_size=0.2, lag=[0.0, 0.1], equalize_rows=equalize,
                                        estimator=nmi.Estimator('gaussian'), show_progress=False, verbose=False)
        rows[equalize] = [int(result.details[cid]['trainings']['train_eval_rows'].max()) for cid in sorted(result.details)]
    assert rows[True] == [min(rows[False])] * 2


class TestEachStreamIsDescribedOnce:
    """The call describes each signal once, by its record (data.plan.Stream). The settings of the call hold no key of
    a stream, a grid varies the settings of the records and of the groups, and the arguments of every function are
    no keys of a grid. The names of the keys that described a stream before are built from their parts below, so
    that no file names them."""

    EARLIER = ['_'.join(('processor', part, side)) for part in ('type', 'params') for side in ('x', 'y')] + [
        f"{side}_time" for side in ('x', 'y')]

    @staticmethod
    def _xy():
        rng = np.random.default_rng(0)
        x = rng.standard_normal((300, 2))
        return x, x + rng.standard_normal((300, 2))

    @pytest.mark.parametrize('key', EARLIER + ['gamma'])
    def test_a_grid_refuses_a_key_that_no_place_has(self, key):
        x, y = self._xy()
        with pytest.raises(TypeError, match=rf"sweep_grid of mi\(\) takes no key `{key}`\. No other part of the "
                                            rf"library has it"):
            nmi.mi(x, y, window_size=5, sweep_grid={key: [None]}, estimator=nmi.Estimator('gaussian'),
                   show_progress=False, verbose=False)

    @pytest.mark.parametrize('key', ['verbose', 'show_progress', 'device', 'warn_networks_above'])
    def test_a_grid_answers_an_argument_of_every_function_as_it_answers_n_workers(self, key):
        x, y = self._xy()
        with pytest.raises(TypeError, match=rf"takes no key `{key}`\. It is an argument of every function"):
            nmi.mi(x, y, sweep_grid={key: [None]}, show_progress=False, verbose=False)

    def test_a_record_suggests_no_key_of_a_grid_for_a_setting_that_it_does_not_have(self):
        x, _ = self._xy()
        with pytest.raises(TypeError) as refused:
            nmi.Continuous(x, time=np.arange(300) / 100.0)
        assert not any(key in str(refused.value) for key in self.EARLIER)

    def test_a_result_records_no_key_of_a_stream(self):
        x, y = self._xy()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.mi(x, y, window_size=[2, 4], estimator=nmi.Estimator('gaussian'), show_progress=False,
                            verbose=False)
        assert not set(self.EARLIER) & set(result.settings)

    def test_the_scale_of_each_stream_is_read_from_its_own_record(self):
        # Counts divided by the bin width are far from unit scale, so the data check describes the rows of each.
        rng = np.random.default_rng(1)
        spikes = [nmi.Spikes([np.sort(rng.uniform(0, 30, 3000)) for _ in range(2)], bin_size=0.01,
                             convert_counts_to_rates=True) for _ in range(3)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.conditional_mi(spikes[0], spikes[1], given=spikes[2], window_size=0.5,
                               model=nmi.Model(embedding_dim=2, hidden_dim=8, use_input_scaling=False),
                               training=nmi.Training(max_epochs=2), seed=0, show_progress=False, verbose=False)
        said = [str(w.message) for w in caught if 'The rows of the spike signal' in str(w.message)]
        assert said and all('spike counts per bin' in text for text in said)
        assert not any('spike times within each window' in text for text in said)

    def test_a_function_over_time_resolves_the_settings_of_a_record_once(self):
        rng = np.random.default_rng(2)
        a, b = ([np.sort(rng.uniform(0, 20, 400))] for _ in range(2))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.transfer_entropy(source=nmi.Spikes(a, bin_size=0.1, burst_factor=3.0), target=nmi.Spikes(b, bin_size=0.1),
                                 history_window=2, estimator=nmi.Estimator('gaussian'), show_progress=False,
                                 verbose=False)
        said = [str(w.message) for w in caught if 'burst_factor' in str(w.message)]
        assert len(said) == 1 and 'raised' not in said[0]


class TestTheRecordHoldsWhatTheCallRan:
    """`result.settings` is the record of what a call ran. A setting that a grid or a list varies holds the values of
    the grid, at its own name and in the entry of its signal. The record has `n_repeats`, `equalize_rows` and the
    settings of a permutation test."""

    @staticmethod
    def _xy(n=300):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((n, 2))
        return x, x + rng.standard_normal((n, 2))

    @staticmethod
    def _quietly(call):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return call()

    def test_a_grid_of_estimators_is_recorded_as_the_grid(self):
        x, y = self._xy()
        result = self._quietly(lambda: nmi.mi(x, y, sweep_grid={'estimator': ['gaussian', 'ksg']}, show_progress=False))
        assert result.settings['estimator'] == ['gaussian', 'ksg']
        assert not [k for k in result.settings if k.startswith('_')]

    @pytest.mark.parametrize('windows', [[2, 4], [4, 2]])
    def test_a_list_of_history_windows_is_recorded_in_its_order(self, windows):
        x, y = self._xy()
        result = self._quietly(lambda: nmi.transfer_entropy(source=x, target=y, history_window=windows,
                                                            estimator=nmi.Estimator('gaussian'), show_progress=False))
        assert result.settings['history_window'] == windows

    def test_a_list_of_windows_is_recorded_as_the_list(self):
        x, y = self._xy()
        result = self._quietly(lambda: nmi.mi(x, y, window_size=[2, 4], estimator=nmi.Estimator('gaussian'),
                                              show_progress=False))
        assert result.settings['window_size'] == [2, 4]

    def test_a_grid_over_a_setting_of_a_record_is_recorded_in_the_entry_of_its_signal(self):
        rng = np.random.default_rng(4)
        trains = [[np.sort(rng.uniform(0, 30, 200)) for _ in range(2)] for _ in range(2)]
        result = self._quietly(lambda: nmi.mi(nmi.Spikes(trains[0]), nmi.Spikes(trains[1]), window_size=0.5,
                                              sweep_grid={'bin_size': [0.05, 0.1]},
                                              estimator=nmi.Estimator('gaussian'), show_progress=False))
        assert result.settings['signals']['x']['bin_size'] == [0.05, 0.1]
        assert result.settings['signals']['y']['bin_size'] == [0.05, 0.1]

    def test_the_repeats_the_rows_and_the_permutation_test_are_recorded(self):
        x, y = self._xy()
        result = self._quietly(lambda: nmi.mi(
            x, y, window_size=[2, 4], equalize_rows=True, n_repeats=2, estimator=nmi.Estimator('gaussian'),
            permutation=nmi.Permutation(n_permutations=5, shuffle_method='block', min_shift_fraction=0.2),
            show_progress=False))
        recorded = result.settings
        assert (recorded['equalize_rows'], recorded['n_repeats']) == (True, 2)
        assert (recorded['n_permutations'], recorded['shuffle_method'], recorded['min_shift_fraction']) == (5, 'block', 0.2)
        assert recorded['permutation'] is True and 'warn_permutations_below' in recorded
