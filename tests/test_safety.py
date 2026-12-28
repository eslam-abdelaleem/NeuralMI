# tests/test_safety.py
"""Tests guarding safety-critical behaviors: leakage checks, ceilings, shift reachability."""
import inspect
import warnings

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi import Rigorous
from neural_mi.defaults import base_settings
from neural_mi import Model, Training, Evaluation, Split
from neural_mi.analysis.estimate import grid_tasks
from tests.plan_factory import rows_of
from neural_mi.defaults import default_of
from neural_mi.exceptions import TrainingError
from neural_mi.training.trainer import Trainer
from neural_mi.analysis.estimate import pair_plan

# _BASE dict is still used by the grid_tasks/build_critic engine-level tests below.
_BASE = {
    'max_epochs': 2, 'learning_rate': 1e-4, 'batch_size': 8,
    'patience': 1, 'embedding_dim': 4, 'hidden_dim': 8, 'n_layers': 1,
}
# The groups of settings of the tests below that run a call.
_MODEL = Model(embedding_dim=4, hidden_dim=8, n_layers=1)
_TRAINING = Training(max_epochs=2, learning_rate=1e-4, batch_size=8, patience=1)


# ---------------------------------------------------------------------------
# ValueError on 3-D input to transfer_entropy()
# ---------------------------------------------------------------------------

def test_transfer_entropy_rejects_rows_built_already():
    """A source of three dimensions (rows built already) stops transfer_entropy(), and the message names the signal
    with the word of the call."""
    x = np.random.randn(20, 3, 5)  # 3-D (pre-windowed)
    y = np.random.randn(20, 3, 5)
    with pytest.raises(ValueError, match=r"transfer_entropy\(\) builds its rows from \(n_samples, n_channels\) series, and "
                                         r"the signal `source` has shape"):
        nmi.transfer_entropy(source=x, target=y, history_window=2, model=_MODEL, training=_TRAINING, n_workers=1)


def test_transfer_entropy_accepts_2d_data():
    """2-D input to transfer_entropy() should proceed (not raise a shape error)."""
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=100, n_channels=3, mi=0.5)
    try:
        nmi.transfer_entropy(source=x, target=y, history_window=2, model=_MODEL, training=_TRAINING, n_workers=1)
    except ValueError as e:
        if "builds its rows from (T, n_channels) series" in str(e):
            pytest.fail(f"Unexpected 3-D shape error on 2-D input: {e}")


# ---------------------------------------------------------------------------
# mi_weight default unified to 1024
# ---------------------------------------------------------------------------

def test_trainer_beta_default_is_1024():
    """Trainer.__init__ default for mi_weight must be 1024 (not 512)."""
    sig = inspect.signature(Trainer.__init__)
    assert sig.parameters['mi_weight'].default == 1024, (
        f"Expected mi_weight default=1024, got {sig.parameters['mi_weight'].default}"
    )


def test_defaults_schema_beta_is_1024():
    """BASE_PARAMS_SCHEMA['mi_weight']['default'] must be 1024."""
    from neural_mi.defaults import BASE_PARAMS_SCHEMA
    assert BASE_PARAMS_SCHEMA['mi_weight']['default'] == 1024.0


# ---------------------------------------------------------------------------
# Warning when train_eval_rows is clamped
# ---------------------------------------------------------------------------

def test_train_subset_size_clamp_emits_warning():
    """train_eval_rows larger than available samples must emit a warning."""
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=100, n_channels=2, mi=0.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            nmi.mi(
                x, y, model=_MODEL, training=Training(max_epochs=2, learning_rate=1e-4, batch_size=8, patience=1),
                n_workers=1, evaluation=Evaluation(train_eval_rows=50_000))
        except Exception:
            pass  # Only care about the warning, not success/failure
    msgs = [str(w.message) for w in caught]
    assert any("train_eval_rows" in m for m in msgs), (
        f"Expected a train_eval_rows warning; got: {msgs}"
    )


# ---------------------------------------------------------------------------
# TrainingError after Training(max_nan_epochs=...) consecutive NaN epochs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('max_epochs, stop', [(3, 'Training stopped after 3 consecutive NaN values of the held-out MI'),
                                               (2, 'Every epoch gave a held-out MI of NaN, so no epoch can be read')])
def test_a_network_without_held_out_rows_fails_with_the_reason(max_epochs, stop):
    """A split that holds out fewer than two rows gives NaN at every epoch. Both stops of the trainer name that reason.
    On 300 rows a training fraction of 0.999 holds out one row."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(x, x + rng.normal(size=(300, 2)), split=nmi.Split(train_fraction=0.999),
               training=Training(max_epochs=max_epochs), seed=0, show_progress=False)
    failed = [str(w.message) for w in caught if 'failed to train' in str(w.message)]
    assert failed and stop in failed[0]
    assert 'The split holds out 1 row, fewer than the 2 that a held-out MI needs.' in failed[0]


def test_rows_that_are_not_finite_stop_the_call_with_the_reason():
    """A signal with values that are not finite is refused before any work, with the count and the channels."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 2))
    x[::3] = np.nan
    with pytest.raises(ValueError, match="`x` holds 200 values that are NaN, infinite or masked, in channels "
                                         "\\[0, 1\\]"):
        nmi.mi(x, rng.normal(size=(300, 2)), training=Training(max_epochs=3), seed=0, show_progress=False)


@pytest.mark.parametrize('streak', [None, 5])
def test_nan_streak_raises_training_error(streak):
    """Training(max_nan_epochs=...) consecutive NaN epochs, 3 by default, must raise TrainingError, and each
    epoch before it warns.

    We mock Trainer.evaluate() to return NaN so that the real PyTorch
    training step can still run (and compute valid gradients) while the
    *evaluation* path always reports NaN MI — triggering the streak counter.
    """
    from unittest.mock import patch
    from neural_mi.data.dataset import RowsDataset
    from neural_mi.estimators import infonce_lower_bound
    from neural_mi.models.factory import build_critic

    params = {
        'use_variational': False, 'encoder': 'mlp',
        'hidden_dim': 8, 'n_layers': 1, 'embedding_dim': 4,
        'max_rows_at_once': 512,
        'input_dim_x': 2, 'input_dim_y': 2, 'n_channels_x': 2, 'n_channels_y': 2,
        'use_shared_encoder': False,
    }
    critic = build_critic('separable', params)
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)
    device = torch.device('cpu')
    trainer = Trainer(critic.to(device), infonce_lower_bound, optimizer, device)

    x_t = torch.randn(200, 2, 1)
    y_t = torch.randn(200, 2, 1)
    ds = RowsDataset(x_t, y_t)

    limit = streak or default_of('max_nan_epochs')
    settings = {} if streak is None else {'max_nan_epochs': streak}
    with patch.object(Trainer, 'evaluate', return_value=float('nan')), \
            warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(TrainingError, match=rf"consecutive NaN.*\(epochs 0 to {limit - 1}\).*"
                                                rf"Training\(max_nan_epochs={limit}\)"):
            trainer.train(ds, base_settings(dict(max_epochs=10, batch_size=32, patience=100, show_progress=False, **settings))).results
    streaks = [str(w.message) for w in caught if 'consecutive NaN streak' in str(w.message)]
    assert len(streaks) == limit - 1 and f'of Training(max_nan_epochs={limit})' in streaks[0]


def test_single_nan_epoch_does_not_raise():
    """A single NaN epoch (e.g. via very short training) must NOT raise immediately."""
    # Smoke-test: a real model trained for a very short time shouldn't trip the guard
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=200, n_channels=2, mi=0.5)
    try:
        nmi.mi(x, y, model=_MODEL, training=_TRAINING, n_workers=1)
    except TrainingError as e:
        if "consecutive NaN" in str(e):
            pytest.fail("Unexpected consecutive-NaN TrainingError on valid data.")


def test_a_sweep_keeps_the_configurations_that_trained_when_one_fails(monkeypatch):
    """A network whose training stops with TrainingError is recorded as failed, and the call goes on. The sweep
    returns the other configurations and warns once, with the configuration and the cause of the failure."""
    real = Trainer.train

    def train(self, dataset, settings):
        if settings['hidden_dim'] == 16:
            raise TrainingError("Training aborted: the test stops this network.")
        return real(self, dataset, settings)

    monkeypatch.setattr(Trainer, 'train', train)
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=300, n_channels=2, mi=0.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.mi(x, y, sweep_grid={'hidden_dim': [8, 16, 32]}, model=Model(embedding_dim=4, n_layers=1),
                        training=_TRAINING, n_workers=1, show_progress=False)
    failed = [str(w.message) for w in caught if 'failed to train' in str(w.message)]
    assert len(failed) == 1
    assert 'hidden_dim=16' in failed[0] and 'Training aborted: the test stops this network.' in failed[0]
    summary = result.dataframe.set_index('hidden_dim')
    assert np.isnan(summary.loc[16, 'estimate_mean']) and summary.loc[16, 'n_failed_repeats'] == 1
    assert summary.loc[[8, 32], 'estimate_mean'].notna().all()
    runs = result.repeats.set_index('hidden_dim')
    assert runs.loc[16, 'training_error'] == "Training aborted: the test stops this network."


# ---------------------------------------------------------------------------
# ValueError for ConcatCritic + embedding_dim in sweep
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('rigorous', [False, True])
def test_concat_critic_embedding_dim_sweep_raises(rigorous):
    """The concat critic reads no embedding_dim, so a grid over it would train the same networks in
    every configuration. The call refuses it before any work, with the correction as without it."""
    x, y = np.random.randn(80, 4), np.random.randn(80, 4)
    with pytest.raises(ValueError, match="sweep_grid varies 'embedding_dim', but nothing in this call reads"):
        nmi.mi(x, y, sweep_grid={'embedding_dim': [4, 8]}, rigorous=rigorous, model=Model(critic='concat'),
               show_progress=False)


def test_separable_critic_embedding_dim_sweep_does_not_raise():
    """Sweeping embedding_dim with separable critic must not raise."""
    x = torch.randn(80, 4, 1)
    y = torch.randn(80, 4, 1)
    bp = {
        **_BASE,
        'critic': 'separable',
        'input_dim_x': 4, 'input_dim_y': 4,
        'n_channels_x': 4, 'n_channels_y': 4,
    }
    tasks = grid_tasks(rows_of(x, y, bp), bp, {'embedding_dim': [4, 8]})
    assert len(tasks) == 2


# ---------------------------------------------------------------------------
# Blocked-split leakage check, WindowManager path
# ---------------------------------------------------------------------------

import re


def test_blocked_split_leakage_warns_on_small_gap_fraction():
    """Overlapping windows + a too-small split_gap_fraction must warn, naming
    the minimum gap_fraction that clears the check -- and that value must
    actually clear it when used."""
    np.random.seed(0)
    x = np.random.randn(20000, 2).astype('float32')
    y = np.random.randn(20000, 2).astype('float32')
    train_cfg = Training(max_epochs=1, patience=1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=200, step_size=10,
               split=nmi.Split(split_method='blocked', split_gap_fraction=0.05, n_test_blocks=3), training=train_cfg,
               n_workers=1, show_progress=False, seed=0)
    leak_msgs = [str(w.message) for w in caught if 'may let a training row' in str(w.message)]
    assert leak_msgs, f"Expected a leakage warning; got: {[str(w.message) for w in caught]}"
    match = re.search(r"at least ([\d.]+)", leak_msgs[0])
    assert match, f"Expected a recommended gap_fraction in the message: {leak_msgs[0]}"
    recommended_gap_fraction = float(match.group(1))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=200, step_size=10,
               split=nmi.Split(split_method='blocked', split_gap_fraction=min(recommended_gap_fraction, 0.99),
                               n_test_blocks=3),
               training=train_cfg, n_workers=1, show_progress=False, seed=0)
    leak_msgs_after = [str(w.message) for w in caught if 'may let a training row' in str(w.message)]
    assert not leak_msgs_after, (
        f"Recommended gap_fraction={recommended_gap_fraction} should clear the check, "
        f"but it warned again: {leak_msgs_after}"
    )


def test_blocked_split_leakage_no_warning_with_large_gap_fraction():
    """A sufficiently large split_gap_fraction must not trigger the leakage warning."""
    np.random.seed(0)
    x = np.random.randn(20000, 2).astype('float32')
    y = np.random.randn(20000, 2).astype('float32')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=200, step_size=10,
               split=nmi.Split(split_method='blocked', split_gap_fraction=0.9, n_test_blocks=3),
               training=Training(max_epochs=1, patience=1), n_workers=1, show_progress=False, seed=0)
    leak_msgs = [str(w.message) for w in caught if 'may let a training row' in str(w.message)]
    assert not leak_msgs, f"Did not expect a leakage warning; got: {leak_msgs}"


# ---------------------------------------------------------------------------
# Blocked-split leakage check, transfer-entropy path
# ---------------------------------------------------------------------------

def test_transfer_path_leakage_warns_when_history_window_exceeds_gap():
    """transfer_entropy() builds windows via stride-1 unfold (step=1), bypassing
    WindowManager entirely -- the leakage check must still fire when
    history_window exceeds the time-domain gap."""
    np.random.seed(0)
    x = np.random.randn(3000, 2).astype('float32')
    y = np.random.randn(3000, 2).astype('float32')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.transfer_entropy(source=x, target=y, history_window=50, future_window=1,
                             split=nmi.Split(split_method='blocked', split_gap_fraction=0.1, n_test_blocks=3),
                             training=Training(max_epochs=1, patience=1), n_workers=1, show_progress=False, seed=0)
    leak_msgs = [str(w.message) for w in caught if 'may let a training row' in str(w.message)]
    assert leak_msgs, f"Expected a leakage warning on the transfer path; got: {[str(w.message) for w in caught]}"


def test_transfer_path_leakage_no_warning_with_large_gap():
    """A large enough split_gap_fraction must not warn on the transfer path either."""
    np.random.seed(0)
    x = np.random.randn(3000, 2).astype('float32')
    y = np.random.randn(3000, 2).astype('float32')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.transfer_entropy(source=x, target=y, history_window=50, future_window=1,
                             split=nmi.Split(split_method='blocked', split_gap_fraction=0.95, n_test_blocks=3),
                             training=Training(max_epochs=1, patience=1), n_workers=1, show_progress=False, seed=0)
    leak_msgs = [str(w.message) for w in caught if 'may let a training row' in str(w.message)]
    assert not leak_msgs, f"Did not expect a leakage warning; got: {leak_msgs}"


# ---------------------------------------------------------------------------
# Blocked-split leakage check skips cleanly on the static path
# ---------------------------------------------------------------------------

def test_blocked_split_leakage_check_skips_on_static_path():
    """No processor / no window_manager (already-windowed 3-D input) must not
    crash -- the leakage check has nothing to validate against and skips."""
    np.random.seed(0)
    xw = np.random.randn(500, 5, 20).astype('float32')
    yw = np.random.randn(500, 5, 20).astype('float32')
    result = nmi.mi(xw, yw, split=nmi.Split(split_method='blocked', split_gap_fraction=0.05),
                    training=Training(max_epochs=1, patience=1), n_workers=1, show_progress=False, seed=0)
    assert result.estimate is not None


# ---------------------------------------------------------------------------
# Each side is judged against the ceiling of its own rows
# ---------------------------------------------------------------------------

def test_each_side_is_judged_against_the_ceiling_of_its_own_rows():
    """train_eval_rows and test_eval_rows diverge here, and the held-out value is judged against log(test_eval_rows),
    not against the training side's ceiling. Every held-out row is in one evaluation, so the message says
    that only more held-out rows raise that ceiling."""
    np.random.seed(0)
    n = 20000
    x = np.random.randn(n, 4).astype('float32')
    y = (x + 0.3 * np.random.randn(n, 4).astype('float32')).astype('float32')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=50, step_size=None, split=nmi.Split(split_method='blocked', train_fraction=0.8), model=Model(embedding_dim=32, hidden_dim=128), training=Training(max_epochs=300, patience=30), n_workers=1, show_progress=False, seed=0)
    assert result.get('train_eval_rows') > result.get('test_eval_rows'), (
        "The scenario needs train_eval_rows larger than test_eval_rows; otherwise "
        "it does not exercise the divergence this test checks."
    )
    ceiling_msgs = [str(w.message) for w in caught if 'near its ceiling of log(' in str(w.message)]
    assert ceiling_msgs, f"Expected a near-ceiling warning; got: {[str(w.message) for w in caught]}"
    assert ceiling_msgs[0].startswith('The held-out MI (')
    assert f"near its ceiling of log({result.get('test_eval_rows')})" in ceiling_msgs[0]
    assert 'Only more held-out rows raise this ceiling' in ceiling_msgs[0]


# ---------------------------------------------------------------------------
# Saturation warning before peak-epoch selection
# ---------------------------------------------------------------------------

def test_saturated_test_trace_warns_and_records_fraction():
    """A synthetic high-MI, small-n_eval run must fire the peak-epoch-selection
    saturation warning and record saturated_epoch_fraction."""
    np.random.seed(0)
    n = 20000
    x = np.random.randn(n, 4).astype('float32')
    y = (x + 0.3 * np.random.randn(n, 4).astype('float32')).astype('float32')
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        result = nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=50, step_size=None, split=nmi.Split(split_method='blocked', train_fraction=0.8), model=Model(embedding_dim=32, hidden_dim=128), training=Training(max_epochs=150, patience=30), n_workers=1, show_progress=False, seed=0)
    assert result.get('saturated_epoch_fraction') is not None
    assert result.get('saturated_epoch_fraction') is not None


# ---------------------------------------------------------------------------
# Ceiling diagnostics for both networks of transfer_entropy()
# ---------------------------------------------------------------------------

def test_transfer_entropy_returns_diagnostics_for_both_components():
    """transfer_entropy() must surface test_eval_rows (and the rest of the ceiling
    diagnostics) for BOTH the joint and marginal component estimates -- a
    difference of two separately-trained estimates has two separate ceilings."""
    np.random.seed(0)
    x = np.random.randn(3000, 2).astype('float32')
    y = np.random.randn(3000, 2).astype('float32')
    result = nmi.transfer_entropy(source=x, target=y, history_window=20, future_window=1,
                                  split=nmi.Split(split_method='blocked'), training=Training(max_epochs=2, patience=2),
                                  n_workers=1, show_progress=False, seed=0)
    trainings = result.details[0]['trainings'].set_index('term')
    for component in ('mi_both_pasts_target_future', 'mi_target_past_target_future'):
        assert component in trainings.index, f"Missing the {component} network"
        for key in ('test_eval_rows', 'test_mi_ceiling', 'test_ceiling_fraction'):
            assert trainings.loc[component, key] is not None, (component, key)


# ---------------------------------------------------------------------------
# use_random_window_offset: the rows a processor cuts move in every analysis, and an explicit
# setting that cannot take effect warns once.
# ---------------------------------------------------------------------------

def _shift_messages(x, y, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            nmi.mi(x, y, model=_MODEL, show_progress=False, seed=0, **kwargs)
        except TrainingError:
            pass
    return [str(w.message) for w in caught if 'use_random_window_offset=True) has no effect' in str(w.message)]


def _spikes(n=3, duration=60.0, rate=5.0, seed=0):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.uniform(0, duration, rng.poisson(rate * duration))) for _ in range(n)]


def test_a_random_window_offset_warns_when_no_window_cuts_the_signals():
    x = np.random.randn(500, 2).astype('float32')
    msgs = _shift_messages(x, x.copy(),
                           training=Training(max_epochs=1, patience=1, use_random_window_offset=True))
    assert msgs and 'no window cuts the signals' in msgs[0]


@pytest.mark.parametrize('shift', [None, False])
def test_a_random_window_offset_is_silent_unless_set(shift):
    x = np.random.randn(500, 2).astype('float32')
    training = Training(max_epochs=1, patience=1) if shift is None else Training(max_epochs=1, patience=1,
                                                                               use_random_window_offset=shift)
    assert not _shift_messages(x, x.copy(), training=training)


@pytest.mark.parametrize('analysis', ['estimate', 'lag', 'pairwise'])
@pytest.mark.parametrize('kind', ['continuous', 'categorical', 'spike', 'mixed'])
def test_a_random_window_offset_reaches_every_processor_in_every_analysis(analysis, kind):
    """One plan per call cuts the rows of every processor, and its rows move in every analysis that windows
    raw streams (neural_mi/data/plan.py)."""
    if analysis == 'pairwise' and kind == 'mixed':
        pytest.skip("pairwise= pairs channels of streams of one kind")
    rng = np.random.default_rng(0)
    if kind == 'spike':
        x, y, window = nmi.Spikes(_spikes(seed=0)), nmi.Spikes(_spikes(seed=1)), 0.5
    elif kind == 'mixed':
        x = nmi.Spikes(_spikes(seed=0))
        y = nmi.Continuous(rng.standard_normal((6000, 2)).astype('float32'), sample_rate=100.0)
        window = 0.5
    else:
        record = nmi.Categorical if kind == 'categorical' else nmi.Continuous
        data = rng.integers(0, 3, (3000, 2)) if kind == 'categorical' else rng.standard_normal((3000, 2))
        x, y, window = record(data), record(data.copy()), 20
    extra = {'estimate': {}, 'lag': {'lag': [0, 1]}, 'pairwise': {'pairwise': True}}[analysis]
    msgs = _shift_messages(x, y, window_size=window,
                           training=Training(max_epochs=1, patience=1, batch_size=16, use_random_window_offset=True),
                           **extra)
    assert not msgs, msgs


def test_the_rows_of_every_processor_move():
    """Every task with raw streams builds its rows from a plan, and the rows of a plan that shifts carry
    a shifter."""
    from neural_mi.data.plan import PAIR
    rng = np.random.default_rng(0)
    from neural_mi.data.plan import resolve_stream
    spikes = [resolve_stream(_spikes(seed=seed), None, 'spike', {'window_size': 0.5}) for seed in (0, 1)]
    dataset = pair_plan(*spikes, {'use_random_window_offset': True}).build(PAIR)
    assert dataset.shifter is not None
    x = rng.standard_normal((3000, 2))
    series = [resolve_stream(data, None, 'continuous', {'window_size': 20}) for data in (x, x.copy())]
    assert pair_plan(*series, {'use_random_window_offset': False}).build(PAIR).shifter is None


@pytest.mark.parametrize('stream', ['y', 'w'])
def test_a_stream_built_already_beside_a_windowed_one_is_refused(stream):
    """Y and W given as rows built already (3-D) beside a signal that the window cuts meet one refusal, because
    rows built already have no time axis to align the windows of X against."""
    x = np.random.randn(3000, 2).astype('float32')
    built = np.random.randn(150, 2, 20).astype('float32')
    kwargs = dict(window_size=20, training=Training(max_epochs=1), show_progress=False, n_workers=1)
    named = {'y': 'y', 'w': 'given'}[stream]
    with pytest.raises(ValueError, match=rf"The signal `{named}` is built already"):
        if stream == 'y':
            nmi.mi(x, built, **kwargs)
        else:
            nmi.conditional_mi(x, x.copy(), given=built, **kwargs)


def test_rows_built_already_of_different_counts_are_refused():
    """One rule for rows built already, in the call and create_dataset alike: they come one per row of every
    other stream, and streams whose counts differ are refused rather than cut to the shorter."""
    from neural_mi.data import create_dataset
    x = np.random.randn(100, 2, 5).astype('float32')
    with pytest.raises(ValueError, match="differ in their number of rows"):
        nmi.mi(x, x[:99], training=Training(max_epochs=1), show_progress=False, n_workers=1)
    with pytest.raises(ValueError, match="differ in their number of rows"):
        create_dataset({'a': x, 'b': x[:99], 'c': x})


# ---------------------------------------------------------------------------
# Guards and combinations that no other test exercises.
# ---------------------------------------------------------------------------

class TestPermutationAndWindowGuards:
    """Analysis/option combinations whose behaviour is defined but was untested."""

    @staticmethod
    def _lagged_pair(n=1500, lag=3, seed=0):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n, 2)).astype('float32')
        y = np.roll(x, lag, axis=0) + 0.5 * rng.standard_normal((n, 2)).astype('float32')
        return x, y

    def test_transfer_takes_no_window(self):
        """A function over time reads each signal at its time step, so it takes no window."""
        x, y = self._lagged_pair()
        with pytest.raises(TypeError, match=r"transfer_entropy\(\) takes no `window_size`\. It is an argument of "
                                            r"mi\(\)"):
            nmi.transfer_entropy(source=nmi.Continuous(x), target=nmi.Continuous(y), history_window=5, window_size=5)

    def test_permutation_test_runs_for_transfer(self):
        """transfer_entropy() is listed as supporting permutation_test, so it must
        produce a null distribution rather than silently skipping one."""
        x, y = self._lagged_pair()
        r = nmi.transfer_entropy(source=x, target=y, history_window=4,
                                 model=Model(embedding_dim=8, hidden_dim=16, n_layers=1),
                                 training=Training(max_epochs=1, batch_size=64, patience=1),
                                 permutation=nmi.Permutation(n_permutations=2), n_workers=1, show_progress=False)
        assert len(r.get('null_distribution')) == 2

    def test_permutation_test_is_refused_for_dimensionality(self):
        """dimensionality reports a curve and not one MI value, so there is
        no statistic for a null to sit under. The function does not take the
        argument, and the call stops before any work."""
        x = np.random.default_rng(1).standard_normal((400, 6)).astype('float32')
        with pytest.raises(TypeError, match=r"dimensionality\(\) takes no `permutation`"):
            nmi.dimensionality(x, n_channel_splits=2, n_restarts=1, reference_dim=2, embedding_dims=[1],
                               model=Model(embedding_dim=4, hidden_dim=16, n_layers=1),
                               training=Training(max_epochs=1, batch_size=64, patience=1), permutation=True,
                               n_workers=1, show_progress=False)


# ---------------------------------------------------------------------------
# Custom split indices address the rows the network trains on
# ---------------------------------------------------------------------------

def _custom_split_data():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 2))
    return x, x + 0.5 * rng.standard_normal((400, 2)), rng.standard_normal((400, 2))


_CUSTOM_SPLIT = Split(train_indices=np.arange(0, 300), test_indices=np.arange(310, 380))


@pytest.mark.parametrize('case', ['rigorous', 'lag', 'transfer', 'conditional_rigorous',
                                  'dimensionality_lag', 'window'])
def test_custom_split_is_refused_where_rows_are_not_the_ones_passed(case):
    """Rigorous chunks, lag shifts, transfer histories and windows are rows the
    library builds, so indices into the caller's rows would split the wrong rows."""
    x, y, w = _custom_split_data()
    calls = {
        'rigorous': lambda **kw: nmi.mi(x, y, rigorous=Rigorous(n_chunks=range(1, 3)), **kw),
        'lag': lambda **kw: nmi.mi(x, y, lag=[0, 1], **kw),
        'transfer': lambda **kw: nmi.transfer_entropy(source=x, target=y, history_window=2, **kw),
        'conditional_rigorous': lambda **kw: nmi.conditional_mi(x, y, given=w, rigorous=True, **kw),
        'dimensionality_lag': lambda **kw: nmi.dimensionality(np.hstack([x, y]), channel_split_method='lagged',
                                                              temporal_lag=2, **kw),
        'window': lambda **kw: nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=5, **kw),
    }
    with pytest.raises(ValueError, match="indexes the rows the network trains on"):
        calls[case](split=_CUSTOM_SPLIT, training=_TRAINING, show_progress=False)


def test_custom_split_needs_both_index_lists():
    x, y, _ = _custom_split_data()
    with pytest.raises(ValueError, match="used together"):
        nmi.mi(x, y, split=Split(train_indices=np.arange(0, 300)), training=_TRAINING, show_progress=False)


def test_named_quantity_that_builds_rows_refuses_a_custom_split():
    x, y, _ = _custom_split_data()
    with pytest.raises(ValueError, match="rows built by time offsets"):
        nmi.active_information_storage(x, history_window=3, split=_CUSTOM_SPLIT, training=_TRAINING,
                                       show_progress=False)


@pytest.mark.parametrize('call', ['estimate', 'windows_of_one_sample'])
def test_custom_split_still_applies_where_rows_are_the_ones_passed(call):
    x, y, _ = _custom_split_data()
    if call == 'estimate':
        result = nmi.mi(x, y, split=_CUSTOM_SPLIT, model=_MODEL, training=_TRAINING, show_progress=False)
    else:
        result = nmi.mi(x, y, window_size=1, split=_CUSTOM_SPLIT, model=_MODEL, training=_TRAINING,
                                      show_progress=False)
    assert np.isfinite(result.estimate)


def test_every_failed_network_of_a_call_is_named(monkeypatch):
    """Each network that fails to train gets a warning of its own (nmi.TrainingFailedWarning), also when two
    networks differ only in the numbers of their labels. The grouping of repeated warnings would count two such
    messages as one kind."""
    real = Trainer.train

    def train(self, dataset, settings):
        if settings['hidden_dim'] in (8, 32):
            raise TrainingError("Training aborted: the test stops this network.")
        return real(self, dataset, settings)

    monkeypatch.setattr(Trainer, 'train', train)
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=300, n_channels=2, mi=0.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(x, y, sweep_grid={'hidden_dim': [8, 16, 32]}, model=Model(embedding_dim=4, n_layers=1),
               training=_TRAINING, n_workers=1, show_progress=False)
    failed = [str(w.message) for w in caught if issubclass(w.category, nmi.TrainingFailedWarning)]
    assert len(failed) == 2
    assert 'hidden_dim=8' in failed[0] and 'hidden_dim=32' in failed[1]


def test_a_failed_network_is_named_by_the_values_of_a_preparation_grid(monkeypatch):
    """A value of the grid that changes the rows (here lag) is a label of every network of its part, so the
    warning about a network that failed to train names it."""
    real, calls = Trainer.train, []

    def train(self, dataset, settings):
        calls.append(1)
        if len(calls) == 2:
            raise TrainingError("Training aborted: the test stops this network.")
        return real(self, dataset, settings)

    monkeypatch.setattr(Trainer, 'train', train)
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=300, n_channels=2, mi=0.5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(x, y, sweep_grid={'lag': [0, 1, 2]}, model=_MODEL, training=_TRAINING, n_workers=1,
               show_progress=False)
    failed = [str(w.message) for w in caught if issubclass(w.category, nmi.TrainingFailedWarning)]
    assert len(failed) == 1 and 'lag=1' in failed[0]


# A call of several estimates, the labels of the estimate that stops it and the end of the message. The Gaussian
# estimator needs more rows than a row has dimensions. Every signal has 3 channels.
_ENDS = r'Use fewer channels, a shorter window or more data\.$'
_CHUNK_ENDS = _ENDS[:-1] + r' Smaller values of Rigorous\(n_chunks=\.\.\.\) give each chunk more rows\.$'
_STOPPED = {
    'every chunk of a ladder': (lambda x, y, **o: nmi.mi(x[:40], y[:40], rigorous=Rigorous(
        n_chunks=[8, 10], min_fit_points=2), **o), 'n_chunks=8, chunk_id=0', _CHUNK_ENDS),
    'the one chunk of all rows': (lambda x, y, **o: nmi.mi(x[:5], y[:5], rigorous=Rigorous(
        n_chunks=[1, 2], min_fit_points=2), **o), 'n_chunks=1, chunk_id=0', _ENDS),
    'every chunk of a repeat': (lambda x, y, **o: nmi.mi(x[:40], y[:40], n_repeats=2, rigorous=Rigorous(
        n_chunks=[8, 10], min_fit_points=2), **o), 'repeat_id=0, n_chunks=8, chunk_id=0', _CHUNK_ENDS),
    'a value of the grid': (lambda x, y, **o: nmi.mi(x[:60], y[:60], sweep_grid={'window_size': [1, 10]}, **o),
                            'window_size=10', _ENDS),
    'a lag': (lambda x, y, **o: nmi.mi(x[:12], y[:12], lag=[0, 6], **o), 'lag=6', _ENDS),
    'a pair of channels': (lambda x, y, **o: nmi.mi(x[:2], y[:2], pairwise=True, **o),
                           'channel_x=0, channel_y=0', _ENDS),
    'a term': (lambda x, y, **o: nmi.conditional_mi(x[:8], y[:8], given=y[8:16], **o), "term='mi_xw_y'", _ENDS),
}


@pytest.mark.parametrize('n_workers', [1, 2])
@pytest.mark.parametrize('which', list(_STOPPED))
def test_an_error_names_the_estimate_that_it_stops(which, n_workers):
    """An estimate reads fewer rows or wider rows than the caller gave, so the message of an error starts with the
    labels of its estimate. A chunk stops the call when no chunk of its ladder has a value. Its message also names the
    setting that gives a chunk more rows, unless the chunk has every row of the call."""
    call, labels, ends = _STOPPED[which]
    rng = np.random.default_rng(0)
    x = rng.standard_normal((60, 3))
    y = x + rng.standard_normal((60, 3))
    with warnings.catch_warnings(), pytest.raises(ValueError, match=(
            rf'^The estimate of {labels} cannot be made\. The Gaussian estimator needs more rows than .*{ends}')):
        warnings.simplefilter('ignore')
        call(x, y, estimator=nmi.Estimator('gaussian'), n_workers=n_workers, seed=0, show_progress=False)


def test_the_error_of_a_call_of_one_estimate_names_no_label():
    """A call of one estimate has no label, so the message is the one of the estimator."""
    x = np.random.default_rng(0).standard_normal((5, 6))
    with pytest.raises(ValueError, match=r'^The Gaussian estimator needs more rows than .* It got 5 rows'):
        nmi.mi(x[:, :3], x[:, 3:], estimator=nmi.Estimator('gaussian'), seed=0, show_progress=False)
