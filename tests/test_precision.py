# tests/test_precision.py

import numpy as np
import pytest
import torch
import pandas as pd

import neural_mi.analysis.precision as precision_module
from neural_mi.analysis.analyses import analysis_settings
from neural_mi.defaults import base_settings


def run_precision_analysis(x, y, params, record=None, time=None, **given):
    """The analysis with its settings resolved from ``params`` and ``given``, as a call resolves them. ``record``
    gives X and Y the processor and the settings of a record that the call windows (data.plan.Stream), and ``time``
    their clock. Without it X and Y are rows built already. The empty value and the pad of each side come from the
    records, as a call reads them (precision.side_padding)."""
    if record is not None:
        processor, settings = record
        x, y = resolve_stream(x, time, processor, settings), resolve_stream(y, time, processor, settings)
    else:
        x, y = Stream(x), Stream(y)
    window = x.params.get('window_size') if x.processor is not None else None
    padding = {'empty_values': (precision_module._empty_value(x),
                                precision_module._empty_value(y if y.processor is not None else x)),
               'pads': (precision_module._pad(x, window), precision_module._pad(y, window))}
    settings = base_settings(params)
    return precision_module.run_precision_analysis(pair_plan(x, y, settings), settings,
                                                   **analysis_settings('coding_precision', given), **padding)
from neural_mi.data.corruption import corrupt
from neural_mi.data.shifters import BundleShifter
from neural_mi.training.trainer import Trainer
import neural_mi.training.split as split_module
from neural_mi.analysis.estimate import pair_plan
from neural_mi.data.plan import Stream, resolve_stream


def test_rounding_moves_values_to_bin_centres():
    data = torch.tensor([0.2, 0.8, 1.2, 1.8, 2.1, -0.3])
    corrupted = corrupt(data, 1.0, 'rounding')
    assert torch.allclose(corrupted, torch.tensor([0.5, 0.5, 1.5, 1.5, 2.5, -0.5]))


def test_rounding_is_idempotent():
    data = torch.rand(500) * 3
    once = corrupt(data, 0.25, 'rounding')
    assert torch.allclose(corrupt(once, 0.25, 'rounding'), once)


def test_noise_is_bounded_by_half_tau():
    data = torch.full((1000,), 5.0)
    corrupted = corrupt(data, 2.0, 'noise')
    assert torch.all((corrupted >= 4.0) & (corrupted <= 6.0))
    assert torch.abs(torch.mean(corrupted) - 5.0) < 0.1


@pytest.mark.parametrize('method', ['rounding', 'noise'])
@pytest.mark.parametrize('empty', [0.0, -1.0])
def test_entries_without_a_measurement_are_never_corrupted(method, empty):
    """No method creates a spike in an unused slot or moves a spike onto one."""
    data = torch.full((200, 3, 8), empty)
    data[:, :, :3] = torch.rand(200, 3, 3) * 0.2      # spikes early in the window
    corrupted = corrupt(data, 0.3, method, empty)
    held = data != empty
    assert torch.all(corrupted[~held] == empty)
    assert torch.all(corrupted[held] != empty)


def test_tau_zero_leaves_the_data_unchanged():
    data = torch.rand(10)
    for method in ('rounding', 'noise'):
        assert torch.equal(corrupt(data, 0.0, method), data)


def test_unknown_method_raises():
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2))
    with pytest.raises(ValueError, match=r"coding_precision\(corruption_method=...\) must be one of 'rounding' or 'noise'. It is 'jitter'."):
        nmi.coding_precision(x, x + 0.5 * rng.standard_normal((300, 2)), corruption_levels=[0.5],
                             corruption_method='jitter', model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                             training=nmi.Training(max_epochs=1, batch_size=64), show_progress=False, seed=0,
                             device='cpu')


def test_empty_value_follows_each_sides_processor():
    from types import SimpleNamespace
    empty = precision_module._empty_value
    trains = [np.array([0.1, 0.4])]
    def spikes(**settings):
        return resolve_stream(trains, None, 'spike', {'window_size': 1.0, **settings})
    assert empty(spikes()) == 0.0
    assert empty(spikes(padding_value=-1.0)) == -1.0
    # Binned spikes mark an empty bin with zero, whatever padding_value says.
    assert empty(spikes(bin_size=0.1, padding_value=-1.0)) == 0.0
    # Y reads with X's record when it has no processor of its own, and where the call has no Y.
    x = spikes(padding_value=-1.0)
    for streams in ({'x': x, 'y': Stream(np.zeros((5, 1)))}, {'x': x}):
        call = SimpleNamespace(x_stream=lambda: x, streams=streams)
        assert precision_module.side_padding(call)['empty_values'] == (-1.0, -1.0)
    # A label that a window does not contain has a zero in its column.
    assert empty(resolve_stream(np.array([0, 1, 1, 0, 1]), None, 'categorical', {'window_size': 1.0})) == 0.0
    # In a continuous signal and in an array a value of 0 is a measurement like every other value.
    assert empty(resolve_stream(np.zeros((5, 1)), None, 'continuous', {'window_size': 1.0})) is None
    assert empty(Stream(np.zeros((5, 1)))) is None


@pytest.mark.parametrize('method', ['rounding', 'noise'])
@pytest.mark.parametrize('form', ['rows', 'array', 'record'])
def test_a_value_of_zero_of_a_continuous_signal_is_corrupted(monkeypatch, method, form):
    """A speed of 0 is a measurement, so the function corrupts it as it corrupts every other value. The curve
    therefore changes little when a very small number is added to the signal."""
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(600, 1))
    x = np.maximum(latent + 0.2 * rng.normal(size=(600, 1)), 0)
    y = latent + 0.2 * rng.normal(size=(600, 1))
    read, window = {'rows': (lambda a: a, {}), 'array': (lambda a: a, {'window_size': 1}),
                    'record': (lambda a: nmi.Continuous(a, sample_rate=10.0), {'window_size': 0.1})}[form]
    corrupted = []

    def spy(data, tau, *args, **kwargs):
        out = corrupt(data, tau, *args, **kwargs)
        if tau > 0:
            corrupted.append((data.detach().clone(), out.detach().clone()))
        return out

    monkeypatch.setattr(precision_module, 'corrupt', spy)
    curves = [nmi.coding_precision(read(signal), read(y), corruption_levels=[0.5, 1.0], corruption_method=method,
                                   n_noise_draws=2, model=nmi.Model(embedding_dim=4, hidden_dim=16, n_layers=1),
                                   training=nmi.Training(max_epochs=30, batch_size=64, learning_rate=5e-3),
                                   show_progress=False, seed=0, device='cpu', **window).dataframe['estimate_mean']
              for signal in (x, x + 1e-6)]
    for before, after in corrupted:
        assert not torch.any(after == before)
    assert (corrupted[0][0] == 0).float().mean() > 0.4
    assert curves[0][0] > 0.5
    np.testing.assert_allclose(curves[0], curves[1], atol=0.01)


def test_coding_precision_never_corrupts_unused_spike_slots(monkeypatch):
    """Every tensor the frozen critic is scored on keeps the unused slots empty."""
    import neural_mi as nmi
    from neural_mi import generators
    x, y, _ = generators.generate_spike_pair(n_windows=300, window_size=1.0, coding='timing', seed=0)
    seen = []
    original = Trainer.evaluate

    def spy(self, x_eval, y_eval, max_eval, **kwargs):
        seen.append(x_eval.detach().cpu())
        return original(self, x_eval, y_eval, max_eval, **kwargs)

    monkeypatch.setattr(Trainer, 'evaluate', spy)
    nmi.coding_precision(nmi.Spikes(x), nmi.Spikes(y), corruption_levels=[0.05, 0.3], corruption_method='noise', n_noise_draws=2, window_size=1.0, model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1), training=nmi.Training(max_epochs=1, batch_size=64, use_random_window_offset=False), show_progress=False, seed=0, device='cpu')
    # The sweep scores the training partition, clean data first; the other calls are
    # the held-out evaluations made during training.
    sweep = [t for t in seen if t.shape == seen[-1].shape]
    clean = sweep[0]
    empty = clean == 0.0
    assert empty.any() and len(sweep) >= 5   # tau=0, then 2 draws at each of 2 taus
    for corrupted in sweep[1:]:
        assert torch.all(corrupted[empty] == 0.0)
        assert torch.all(corrupted[~empty] != 0.0)


def test_threshold_fraction_accepts_a_list():
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2))
    result = nmi.coding_precision(x, x + 0.5 * rng.standard_normal((300, 2)), corruption_levels=[0.5, 1.0],
                                  threshold_fraction=[0.9, 0.5],
                                  model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                                  training=nmi.Training(max_epochs=1, batch_size=64), show_progress=False, seed=0,
                                  device='cpu')
    assert set(result.get('coding_precision_by_threshold')) == {0.9, 0.5}


def test_coding_precision_uses_the_callers_split(monkeypatch):
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2))
    train, test = np.arange(0, 240), np.arange(240, 300)
    received = {}
    original = Trainer.train

    def spy(self, dataset, settings):
        received['train'], received['test'] = settings.get('train_indices'), settings.get('test_indices')
        return original(self, dataset, settings)

    monkeypatch.setattr(Trainer, 'train', spy)
    nmi.coding_precision(x, x + 0.5 * rng.standard_normal((300, 2)), corruption_levels=[0.5],
                         model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                         training=nmi.Training(max_epochs=1, batch_size=64),
                         split=nmi.Split(train_indices=train, test_indices=test), show_progress=False, seed=0,
                         device='cpu')
    assert np.array_equal(received['train'], train) and np.array_equal(received['test'], test)


def test_a_split_the_library_chooses_raises_no_split_warning():
    import warnings
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.coding_precision(x, x + 0.5 * rng.standard_normal((300, 2)), corruption_levels=[0.5],
                             model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                             training=nmi.Training(max_epochs=1, batch_size=64), show_progress=False, seed=0,
                             device='cpu')
    assert not any('replace the split' in str(w.message) for w in caught)


def test_run_precision_analysis_end_to_end():
    """Tests that the precision sweep trains a model and evaluates the tau grid."""
    x_data = torch.randn(100, 2)
    y_data = torch.randn(100, 2)
    
    base_params = {
        'critic': 'separable',
        'max_epochs': 1,       # Keep training lightning fast for the test
        'batch_size': 10,
        'learning_rate': 5e-4,
        'device': 'cpu',
        'input_dim_x': 2,
        'input_dim_y': 2,
        'hidden_dim': 8,
        'embedding_dim': 4,
        'n_layers': 1,
        'use_variational': False,
        'encoder': 'mlp',
        'max_rows_at_once': 512,
        'kernel_size': 3,
        'use_bidirectional': False,
        'n_heads': 4
    }
    
    corruption_levels = [0.1, 0.5, 1.0, 5.0]
    
    results = run_precision_analysis(
        x_data, y_data, base_params, 
        corruption_levels=corruption_levels, 
        corrupted_signal='x', 
        corruption_method='rounding',
        threshold_fraction=0.9
    )
    
    # 1. Check Output Structure
    assert 'dataframe' in results
    assert 'details' in results
    
    df = results['dataframe']
    details = results['details']
    
    # 2. Check DataFrame
    assert isinstance(df, pd.DataFrame)
    assert 'corruption_level' in df.columns
    assert 'train_mi' in df.columns
    assert len(df) == 5 # 4 tau values + the 0.0 baseline
    
    # 3. Check Details
    assert 'baseline_mi' in details
    assert 'coding_precision' in details
    assert details['corrupted_signal'] == 'x'


def test_run_precision_analysis_corrupted_signal_both():
    """corrupted_signal='both' should run without error and tag results correctly."""
    x_data = torch.randn(100, 2)
    y_data = torch.randn(100, 2)
    base_params = {
        'critic': 'separable',
        'max_epochs': 1,
        'batch_size': 10,
        'learning_rate': 5e-4,
        'device': 'cpu',
        'input_dim_x': 2,
        'input_dim_y': 2,
        'hidden_dim': 8,
        'embedding_dim': 4,
        'n_layers': 1,
        'use_variational': False,
        'encoder': 'mlp',
        'max_rows_at_once': 512,
        'kernel_size': 3,
        'use_bidirectional': False,
        'n_heads': 4,
    }
    results = run_precision_analysis(
        x_data, y_data, base_params,
        corruption_levels=[0.5, 1.0],
        corrupted_signal='both',
        corruption_method='rounding',
        threshold_fraction=0.9,
    )
    assert results['details']['corrupted_signal'] == 'both'
    assert 'dataframe' in results


def test_run_precision_analysis_with_a_random_window_offset_reaches_reachable_pair():
    """use_random_window_offset=True with a real continuous processor + window_size
    must engage (build a shift-capable dataset) rather than being silently
    dropped -- no crash, finite results."""
    np.random.seed(0)
    torch.manual_seed(0)
    T, C, window_size = 3000, 2, 20
    x_data = np.random.randn(T, C).astype('float32')
    y_data = np.random.randn(T, C).astype('float32')
    base_params = {
        'critic': 'separable', 'max_epochs': 2, 'batch_size': 16,
        'learning_rate': 5e-4, 'device': 'cpu', 'hidden_dim': 8,
        'embedding_dim': 4, 'n_layers': 1, 'use_variational': False,
        'encoder': 'mlp', 'max_rows_at_once': 512, 'kernel_size': 3,
        'use_bidirectional': False, 'n_heads': 4,
        'use_random_window_offset': True,
    }
    results = run_precision_analysis(
        x_data, y_data, base_params, record=('continuous', {'window_size': window_size, 'step_size': window_size}),
        corruption_levels=[0.1, 0.5], corrupted_signal='x', corruption_method='rounding', threshold_fraction=0.9,
    )
    assert np.isfinite(results['details']['baseline_mi'])
    assert np.all(np.isfinite(results['dataframe']['train_mi'].values))


def test_run_precision_analysis_corruption_sweep_uses_frozen_snapshot_not_live_shift_state(monkeypatch):
    """The corruption sweep must corrupt the frozen, canonical (pre-shift)
    view -- not whatever shift state the live dataset happens to be in
    when training ends. Forces every drawn shift to a large, fixed,
    non-zero value so the dataset's live .data is guaranteed to differ
    from the canonical shift=0 view by the time training completes, then
    checks the tau=0.0 corruption call (a no-op, so it receives
    x_train_raw/y_train_raw unchanged) against an independently
    reconstructed canonical view."""
    np.random.seed(0)
    torch.manual_seed(0)
    T, C, window_size = 3000, 2, 20
    x_data = np.random.randn(T, C).astype('float32')
    y_data = np.random.randn(T, C).astype('float32')

    drawn = []
    monkeypatch.setattr(BundleShifter, 'random_shift',
                        lambda self, generator=None: drawn.append(window_size - 1) or drawn[-1])

    _captured_split = {}
    _real_create_blocked_split = split_module.create_blocked_split

    def _capture_split(*args, **kwargs):
        result = _real_create_blocked_split(*args, **kwargs)
        _captured_split['train_idx'], _captured_split['test_idx'] = result
        return result
    monkeypatch.setattr(split_module, 'create_blocked_split', _capture_split)

    _captured_tau0 = []
    _real_corrupt = precision_module.corrupt

    def _capture_corruption(data, tau, method, empty_value=0.0, generator=None, offset=0.0):
        if tau == 0.0:
            _captured_tau0.append(data.clone())
        return _real_corrupt(data, tau, method, empty_value, generator=generator, offset=offset)
    monkeypatch.setattr(precision_module, 'corrupt', _capture_corruption)

    base_params = {
        'critic': 'separable', 'max_epochs': 3, 'batch_size': 16,
        'learning_rate': 5e-4, 'device': 'cpu', 'hidden_dim': 8,
        'embedding_dim': 4, 'n_layers': 1, 'use_variational': False,
        'encoder': 'mlp', 'max_rows_at_once': 512, 'kernel_size': 3,
        'use_bidirectional': False, 'n_heads': 4,
        'use_random_window_offset': True,
    }
    run_precision_analysis(
        x_data, y_data, base_params, record=('continuous', {'window_size': window_size, 'step_size': window_size}),
        corruption_levels=[0.5], corrupted_signal='both', corruption_method='rounding', threshold_fraction=0.9,
    )

    assert drawn
    assert len(_captured_tau0) == 2, "Expected one tau=0.0 corruption call each for x and y"
    train_idx = _captured_split['train_idx']

    # Independently reconstruct the canonical (shift=0) view from the same
    # raw arrays -- deterministic regardless of what shift the live dataset
    # ended training at.
    settings = {'window_size': window_size, 'step_size': window_size}
    windows = pair_plan(resolve_stream(x_data, None, 'continuous', settings),
                        resolve_stream(y_data, None, 'continuous', settings), base_params).rows()['windows']
    x0, y0 = windows['x'], windows['y']

    torch.testing.assert_close(_captured_tau0[0], x0[train_idx])
    torch.testing.assert_close(_captured_tau0[1], y0[train_idx])

def test_precision_windows_on_the_timestamps_like_every_other_analysis(monkeypatch):
    """coding_precision() trains its baseline through the shared training task,
        whose rows come from the pair's plan, windowed on the caller's timestamps
        as in every other analysis: a 25 Hz recording with window_size=1.0 gives
        80 windows 25 samples wide. Rows that do not shift are built before the
        task, so the plan that the task builds holds them. The spy stops the run
        at that build, which is the only part under test.
    """
    from neural_mi.data.plan import RowPlan

    class Built(Exception):
        pass

    seen = {}

    def spy(self, *args, **kwargs):
        seen['plan'] = self
        raise Built

    monkeypatch.setattr(RowPlan, 'build', spy)

    t = np.arange(0, 80, 1 / 25.0)
    x = np.sin(2 * np.pi * 0.3 * t)[:, None]
    y = np.cos(2 * np.pi * 0.3 * t)[:, None]
    base_params = {'use_random_window_offset': False}
    with pytest.raises(Built):
        run_precision_analysis(x, y, base_params, record=('continuous', {'window_size': 1.0, 'step_size': 1.0}),
                               time=t, corruption_levels=[0.1])

    plan = seen['plan']
    windows = plan.rows()['windows']
    assert windows['x'].shape[2] == 25
    assert len(plan) == 80


def test_precision_baseline_trains_with_every_setting_other_analyses_honour(monkeypatch):
    """The baseline trains through the shared training task, so the settings every
    other analysis passes to training reach it: the split's gap, the epoch selection,
    track_train_mi and the decoders."""
    import neural_mi as nmi
    from neural_mi import Model, Training, Split
    from neural_mi.training.trainer import Trainer
    seen = {}
    real_init, real_train = Trainer.__init__, Trainer.train

    def init(self, *args, **kwargs):
        seen['init'] = kwargs
        return real_init(self, *args, **kwargs)

    def train(self, dataset, settings):
        seen['train'] = settings
        return real_train(self, dataset, settings)

    monkeypatch.setattr(Trainer, '__init__', init)
    monkeypatch.setattr(Trainer, 'train', train)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 2))
    y = x + 0.5 * rng.standard_normal((400, 2))
    nmi.coding_precision(x, y, corruption_levels=[0.5],
                         model=Model(embedding_dim=4, hidden_dim=8, n_layers=1, use_decoder=True),
                         training=Training(max_epochs=2, batch_size=32), split=Split(split_gap_fraction=0.3),
                         show_progress=False, seed=0, evaluation=nmi.Evaluation(curve_smoothing_sigma=2.0),
                         output=nmi.Output(track_train_mi=True))
    assert seen['train']['split_gap_fraction'] == 0.3
    assert seen['train']['curve_smoothing_sigma'] == 2.0
    assert seen['train']['track_train_mi'] is True
    assert seen['init']['shift_seed'] is not None
    assert seen['init']['decoder_x'] is not None


def test_a_baseline_that_fails_to_train_leaves_its_configuration_without_a_curve(monkeypatch):
    """A baseline network that stops with TrainingError is recorded as failed, as every network is. Its
    configuration has NaN at every tau and no threshold, and the call warns with the cause instead of stopping."""
    import warnings
    import neural_mi as nmi
    from neural_mi.exceptions import TrainingError

    def train(self, dataset, settings):
        raise TrainingError("Training aborted: the test stops this network.")

    monkeypatch.setattr(Trainer, 'train', train)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.coding_precision(x, x + 0.5 * rng.standard_normal((300, 2)), corruption_levels=[0.5, 1.0],
                                      model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                                      training=nmi.Training(max_epochs=1, batch_size=64), n_workers=1,
                                      show_progress=False)
    assert any('failed to train' in str(w.message) and 'the test stops this network' in str(w.message)
               for w in caught)
    assert result.dataframe['estimate_mean'].isna().all()
    assert result.details[0]['training_error'] == "Training aborted: the test stops this network."


def test_every_tau_scores_the_rows_behind_the_reported_estimate():
    """With more training rows than max_eval_rows, every tau scores the training rows behind the reported
    estimate, in the blocks of the baseline. A corruption that changes no value then gives the baseline at every
    tau."""
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.standard_normal((600, 2))
    result = nmi.coding_precision(x, x + 0.7 * rng.standard_normal((600, 2)), corruption_levels=[1e-9, 2e-9],
                                  model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                                  training=nmi.Training(max_epochs=2, batch_size=64), n_workers=1,
                                  show_progress=False, seed=0, evaluation=nmi.Evaluation(max_eval_rows=100))
    baseline = result.details[0]['baseline_mi']
    assert result.dataframe['estimate_mean'].to_numpy() == pytest.approx([baseline] * 3, rel=1e-12)


def test_the_configurations_are_one_list_of_the_runner(monkeypatch):
    """The configurations of a grid are one batch of the runner, so a call with workers runs them in a pool. The
    spy runs the list in this process and records what the call asked for."""
    import neural_mi.analysis.runner as runner_module
    seen = []
    real = runner_module.run_tasks

    def spy(tasks, worker=None, **kwargs):
        tasks = list(tasks)
        seen.append((len(tasks), worker is not None, kwargs.get('n_workers')))
        return real(tasks, worker, **{**kwargs, 'n_workers': 1})

    monkeypatch.setattr(runner_module, 'run_tasks', spy)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 2))
    import neural_mi as nmi
    nmi.coding_precision(x, x + rng.normal(size=(400, 2)), corruption_levels=[0.0, 0.5],
                         sweep_grid={'learning_rate': [1e-3, 1e-2]}, n_workers=2, show_progress=False, seed=0,
                         model=nmi.Model(hidden_dim=8, embedding_dim=4, n_layers=1),
                         training=nmi.Training(max_epochs=1))
    assert seen[0] == (2, True, 2)
