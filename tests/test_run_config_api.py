"""Tests that run() reads every config into the record of the call (run.Call) that it hands the engine."""

import numpy as np
import torch
import pytest

import neural_mi as nmi
from neural_mi import Model, Training, Split, Output

# The function of each analysis that a test names. mi() runs the estimate.
FUNCTION = {'estimate': nmi.mi, 'dimensionality': nmi.dimensionality}

import neural_mi.engine as engine


class _Answer(str):
    """What the stub engine returns: the text ENGINE_CALLED, with the parameters of a result. A function of a
    quantity writes its name into them."""


@pytest.fixture
def capture_engine(monkeypatch):
    """Replace the engine with a stub that keeps the record of the call that run() hands it."""
    seen = {}

    def fake(call):
        seen['call'] = call
        answer = _Answer("ENGINE_CALLED")
        answer.params = {}
        return answer

    monkeypatch.setattr(engine, '_run', fake)
    return seen


def test_shared_configs_route_to_engine(capture_engine):
    out = nmi.mi(
        [[1]], [[1]], model=Model(embedding_dim=8, dropout=0.1), training=Training(max_epochs=5),
        split=Split(split_method='random', split_gap_fraction=0.0), estimator=nmi.Estimator(name='smile'),
        output=Output(units='nats'), n_workers=3, seed=7)
    assert out == "ENGINE_CALLED"
    call = capture_engine['call']
    settings = call.settings
    assert settings['embedding_dim'] == 8 and settings['dropout'] == 0.1
    assert settings['max_epochs'] == 5
    assert settings['split_method'] == 'random'
    assert settings['split_gap_fraction'] == 0.0
    assert settings['estimator_name'] == 'smile'
    assert settings['units'] == 'nats'
    assert call.seed == 7 and settings['random_seed'] == 7
    assert call.n_workers == 3
    assert call.mode == 'estimate'


def test_the_signals_and_the_precision_route(capture_engine):
    nmi.coding_precision(nmi.Spikes([[1]], bin_size=0.01), nmi.Spikes([[1]], bin_size=0.01), window_size=0.1,
                         corruption_levels=[0.1, 0.2], corrupted_signal='y')
    call = capture_engine['call']
    assert call.settings['processor_type_x'] == 'spike'
    assert call.settings['processor_params_x']['bin_size'] == 0.01
    assert call.streams['x'].processor == 'spike' and call.streams['x'].params['bin_size'] == 0.01
    assert call.mode_settings == {'corruption_levels': [0.1, 0.2], 'corrupted_signal': 'y',
                                  'corruption_method': 'rounding', 'n_noise_draws': 50, 'threshold_fraction': 0.9}


def test_output_track_spectral_history_routes(capture_engine):
    nmi.mi([[1]], [[1]], output=Output(track_embedding_spectrum=True))
    assert capture_engine['call'].settings['track_embedding_spectrum'] is True


def test_the_windows_of_transfer_go_to_its_quantity(capture_engine):
    nmi.transfer_entropy(source=[[1]], target=[[1]], history_window=10, bidirectional=True)
    call = capture_engine['call']
    assert call.quantity.name == 'transfer_entropy' and call.quantity_named
    assert call.quantity_parameters['history_window'] == 10
    assert call.quantity_parameters['bidirectional'] is True
    # Model(bidirectional=...) of a recurrent encoder is another setting.
    assert 'bidirectional' not in call.settings


def test_conditional_w_split(capture_engine):
    w = [[0.0]]
    nmi.conditional_mi([[1]], [[1]], given=w, rigorous=True)
    call = capture_engine['call']
    assert call.streams['w'].data == w
    # The call asks for the correction. Its settings are filled when the record is checked.
    assert call.rigorous == {}


def test_an_unknown_argument_is_answered_with_the_closest_name(capture_engine):
    with pytest.raises(TypeError, match=r"mi\(\) takes no `seeds`\. Did you mean `seed`\?") as caught:
        nmi.mi([[1]], [[1]], seeds=1)
    assert "config objects" not in str(caught.value)


def test_end_to_end_estimate_runs():
    """A real (un-mocked) estimate through the config API returns a finite MI."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 1)).astype('float32')
    y = (x + 0.3 * rng.standard_normal((400, 1))).astype('float32')
    res = nmi.mi(
        x, y, split=Split(split_method='random'), model=Model(embedding_dim=8, hidden_dim=32),
        training=Training(max_epochs=5, batch_size=64), seed=0, show_progress=False)
    assert np.isfinite(res.mi_estimate)


# ---------------------------------------------------------------------------
# Settings that would have no effect are named before any work
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('model, training, named', [
    (Model(kernel_size=5), None, "kernel_size"),
    (Model(embedding_model='gru', n_heads=2), None, "n_heads"),
    (Model(n_layers_head=3), None, "n_layers_head"),
    (Model(critic_type='separable'), Training(learning_rate_factor_head=5.0), "learning_rate_factor_head"),
    (Model(mi_weight=2.0), None, "mi_weight"),
    (Model(reconstruction_weight=2.0), None, "reconstruction_weight"),
    (Model(custom_critic=torch.nn.Linear, embedding_dim=8), None, "embedding_dim"),
])
def test_ineffective_setting_warns(capture_engine, model, training, named):
    with pytest.warns(UserWarning, match=f"no effect in this call.*{named}"):
        nmi.mi([[1]], [[1]], model=model, training=training)


def test_split_settings_that_custom_indices_replace_warn(capture_engine):
    split = Split(split_method='random', train_fraction=0.8, train_indices=np.arange(8), test_indices=np.arange(8, 10))
    with pytest.warns(UserWarning, match="no effect in this call.*split_method, train_fraction"):
        nmi.mi([[1]], [[1]], split=split)


def test_custom_indices_alone_are_quiet(capture_engine):
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message="These settings have no effect")
        nmi.mi([[1]], [[1]], split=Split(train_indices=np.arange(8), test_indices=np.arange(8, 10)))


@pytest.mark.parametrize('mode, model', [
    ('estimate', Model(embedding_model='cnn', kernel_size=5)),
    ('estimate', Model(critic_type='hybrid', n_layers_head=3)),
    ('estimate', Model(use_variational=True, mi_weight=2.0)),
    ('estimate', Model(use_decoder=True, reconstruction_weight=2.0)),
    ('estimate', Model(embedding_model='mlp', embedding_model_y='gru', bidirectional=True)),
    ('dimensionality', Model(n_layers_head=3)),     # dimensionality trains a hybrid critic
])
def test_effective_setting_is_quiet(capture_engine, mode, model):
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message="These settings have no effect")
        FUNCTION[mode]([[1]], [[1]], model=model)


def test_setting_spelled_out_at_its_default_is_quiet(capture_engine):
    import warnings
    from neural_mi.defaults import BASE_PARAMS_SCHEMA
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message="These settings have no effect")
        nmi.mi([[1]], [[1]], model=Model(kernel_size=BASE_PARAMS_SCHEMA['kernel_size']['default']))


def test_unknown_estimator_parameter_raises_before_training(capture_engine):
    with pytest.raises(TypeError, match=r"The estimator 'smile' has no option `clp`\. Did you mean `clip`\?"):
        nmi.mi([[1]], [[1]], estimator=nmi.Estimator(name='smile', params={'clp': 5.0}))
    assert 'call' not in capture_engine


def test_known_estimator_parameter_is_accepted(capture_engine):
    nmi.mi([[1]], [[1]], estimator=nmi.Estimator(name='smile', params={'clip': 5.0}))
    assert 'call' in capture_engine


# ---------------------------------------------------------------------------
# The record holds the keys that the caller gave
# ---------------------------------------------------------------------------

def test_set_by_caller_holds_exactly_the_keys_the_caller_gave(capture_engine):
    """The keys given in a config or in the grid count as set, and no default that the checks fill later does.
    The settings that only run() itself takes (show_progress, seed) and the labels of the result do not count."""
    nmi.mi(nmi.Continuous([[1]], channel_names=['a']), nmi.Continuous([[1]]), model=Model(embedding_dim=8),
           training=Training(max_epochs=5), split=Split(split_method='random'), output=Output(units='nats'), window_size=1,
           sweep_grid={'hidden_dim': [4, 8]}, seed=3, show_progress=False)
    call = capture_engine['call']
    assert call.set_by_caller == {'embedding_dim', 'max_epochs', 'split_method', 'units', 'processor_type_x',
                                  'processor_params_x', 'processor_type_y', 'processor_params_y', 'hidden_dim'}
    assert call.labels == {'channel_names_x': ['a']}
    nmi.mi([[1]], [[1]], lag=[0, 1])
    assert capture_engine['call'].set_by_caller == {'lag'}


@pytest.mark.parametrize('mode, output, named', [
    ('estimate', Output(return_rotated_embeddings=True), "return_rotated_embeddings"),
    ('estimate', Output(return_embeddings=True, return_rotated_embeddings=True,
                        rotate_each_epoch=True), "rotate_each_epoch"),
    ('estimate', Output(return_embeddings=True, return_rotation_matrices=True),
     "return_rotation_matrices"),
    ('dimensionality', Output(return_rotation_matrices=True), "return_rotation_matrices"),
    ('dimensionality', Output(track_embeddings=True, rotate_each_epoch=True),
     "rotate_each_epoch"),
])
def test_rotation_setting_nothing_reads_warns(capture_engine, mode, output, named):
    with pytest.warns(UserWarning, match=f"no effect in this call.*{named}"):
        FUNCTION[mode]([[1]], [[1]], output=output)


@pytest.mark.parametrize('mode, output', [
    ('estimate', Output(return_embeddings=True, return_rotated_embeddings=True,
                        return_rotation_matrices=True)),
    ('estimate', Output(track_embeddings=True, return_rotated_embeddings=True,
                        rotate_each_epoch=True)),
    ('dimensionality', Output(return_embeddings=True, return_rotated_embeddings=True,
                              return_rotation_matrices=True)),
    ('dimensionality', None),
])
def test_rotation_setting_something_reads_is_quiet(capture_engine, mode, output):
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message="These settings have no effect")
        FUNCTION[mode]([[1]], [[1]], output=output)
