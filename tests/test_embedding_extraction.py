# tests/test_embedding_extraction.py
"""Tests for embedding extraction (during training and from a saved model) and plot_embeddings."""
import os

import matplotlib
matplotlib.use('Agg')  # non-interactive backend for CI
import matplotlib.pyplot as plt

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi import Model, Training, Output
from neural_mi.visualize import plot_embeddings

# _BASE kept for assertions that reference embedding_dim etc.
_BASE = {
    'n_epochs': 2, 'learning_rate': 1e-4, 'batch_size': 32,
    'patience': 1, 'embedding_dim': 8, 'hidden_dim': 16, 'n_layers': 1,
}
_MODEL = Model(embedding_dim=8, hidden_dim=16, n_layers=1)
_TRAINING = Training(n_epochs=2, learning_rate=1e-4, batch_size=32, patience=1)


@pytest.fixture(scope='module')
def simple_data():
    x, y = nmi.generators.generate_correlated_gaussians(n_samples=500, dim=5, mi=1.0)
    return x, y


# ---------------------------------------------------------------------------
# return_embeddings during training (mode='estimate')
# ---------------------------------------------------------------------------

def test_return_embeddings_keys_present(simple_data):
    """return_embeddings=True must add embeddings_x/y to results.details."""
    x, y = simple_data
    results = nmi.run(
        x, y, mode='estimate',
        model=_MODEL, training=_TRAINING,
        output=Output(return_embeddings=True),
        n_workers=1,
    )
    assert results.get('embeddings_x') is not None, "embeddings_x missing from details."
    assert results.get('embeddings_y') is not None, "embeddings_y missing from details."


def test_return_embeddings_shapes(simple_data):
    """Extracted embeddings should be 2-D numpy arrays."""
    x, y = simple_data
    results = nmi.run(
        x, y, mode='estimate',
        model=_MODEL, training=_TRAINING,
        output=Output(return_embeddings=True),
        n_workers=1,
    )
    zx = results.get('embeddings_x')
    zy = results.get('embeddings_y')
    assert isinstance(zx, np.ndarray) and zx.ndim == 2
    assert isinstance(zy, np.ndarray) and zy.ndim == 2
    assert zx.shape[1] == _BASE['embedding_dim']
    assert zy.shape[1] == _BASE['embedding_dim']


def test_return_embeddings_false_no_keys(simple_data):
    """return_embeddings=False (default) must NOT add embeddings to details."""
    x, y = simple_data
    results = nmi.run(
        x, y, mode='estimate',
        model=_MODEL, training=_TRAINING,
        n_workers=1,   # return_embeddings defaults to False
    )
    assert 'embeddings_x' not in results.details
    assert 'embeddings_y' not in results.details


def test_return_embeddings_uses_frozen_snapshot_not_live_shift_state(tmp_path, monkeypatch):
    """return_embeddings=True combined with shift_windows=True must extract
    embeddings from the canonical (shift=0) view -- the same view the reported
    test_mi/train_mi are already scored against -- not whatever shift was left
    over in the dataset after the last training epoch."""
    from neural_mi.data.shift_windowing import WindowShifter, safe_n_windows

    np.random.seed(0)
    torch.manual_seed(0)
    T, C, window_size = 3000, 2, 20
    x = np.random.randn(T, C).astype('float32')
    y = np.random.randn(T, C).astype('float32')

    # Force every drawn shift to a fixed, large, non-zero value so the dataset's
    # live .data is guaranteed to differ from the canonical shift=0 view by the
    # time training ends.
    monkeypatch.setattr(WindowShifter, 'random_shift', lambda self, generator=None: window_size // 2)

    proc = nmi.Processing(x='continuous', x_params={'window_size': window_size, 'step_size': window_size},
                          y='continuous', y_params={'window_size': window_size, 'step_size': window_size})
    model_path = str(tmp_path / 'model.pt')
    results = nmi.run(
        x, y, mode='estimate', processing=proc,
        model=Model(embedding_dim=8, hidden_dim=16, n_layers=1),
        training=Training(n_epochs=5, patience=10, shift_windows=True,
                          save_best_model_path=model_path),
        output=Output(return_embeddings=True),
        n_workers=1, show_progress=False, seed=0,
    )

    # Rows that shift leave one step at the end for the shift.
    n_windows = safe_n_windows(T, window_size, window_size, window_size - 1)
    x_canonical = torch.as_tensor(x).unfold(0, window_size, window_size)[:n_windows].contiguous()
    y_canonical = torch.as_tensor(y).unfold(0, window_size, window_size)[:n_windows].contiguous()
    zx_expected, zy_expected = nmi.extract_embeddings(model_path, x_canonical, y_canonical)

    np.testing.assert_allclose(results.get('embeddings_x'), zx_expected, atol=1e-6)
    np.testing.assert_allclose(results.get('embeddings_y'), zy_expected, atol=1e-6)


def test_embeddings_full_dataset_not_capped_by_max_eval_samples(simple_data):
    """max_eval_samples must not cap embedding extraction (it only controls eval MI)."""
    x, y = simple_data  # 500 samples
    results = nmi.run(
        x, y, mode='estimate',
        model=_MODEL,
        training=Training(n_epochs=2, learning_rate=1e-4, batch_size=32,
                          patience=1, max_eval_samples=10),
        output=Output(return_embeddings=True),
        n_workers=1,
    )
    n_emb = results.get('embeddings_x').shape[0]
    # All ~500 windows must be embedded, not just the max_eval_samples=10 subset
    # used for the reported MI estimate.
    assert n_emb > 10, (
        f"Expected all dataset windows embedded, got {n_emb}. "
        "max_eval_samples must not gate embedding extraction."
    )


# ---------------------------------------------------------------------------
# extract_embeddings() from a saved model file
# ---------------------------------------------------------------------------

def test_model_saved_in_new_format(simple_data, tmp_path):
    """Saved model must use the extended format {state_dict, build_params}."""
    x, y = simple_data
    model_path = str(tmp_path / 'model.pt')
    nmi.run(
        x, y, mode='estimate',
        model=_MODEL,
        training=Training(n_epochs=2, learning_rate=1e-4, batch_size=32,
                          patience=1, save_best_model_path=model_path),
        n_workers=1,
    )
    assert os.path.exists(model_path), "Model file was not created."
    loaded = torch.load(model_path, map_location='cpu', weights_only=False)
    assert isinstance(loaded, dict), "Saved model is not a dict."
    assert 'state_dict' in loaded, "Missing 'state_dict' key."
    assert 'build_params' in loaded, "Missing 'build_params' key (new format)."


def test_extract_embeddings_returns_arrays(simple_data, tmp_path):
    """extract_embeddings() must return two 2-D numpy arrays."""
    x, y = simple_data
    model_path = str(tmp_path / 'model.pt')
    nmi.run(
        x, y, mode='estimate',
        model=_MODEL,
        training=Training(n_epochs=2, learning_rate=1e-4, batch_size=32,
                          patience=1, save_best_model_path=model_path),
        n_workers=1,
    )
    zx, zy = nmi.extract_embeddings(model_path, x, y)
    assert isinstance(zx, np.ndarray) and zx.ndim == 2
    assert isinstance(zy, np.ndarray) and zy.ndim == 2


def test_extract_embeddings_old_format_without_params_raises(tmp_path):
    """Calling extract_embeddings on old-format file without base_params must raise."""
    # Simulate an old-format save (raw state dict)
    dummy_state = {'weight': torch.ones(4, 4)}
    model_path = str(tmp_path / 'old_model.pt')
    torch.save(dummy_state, model_path)
    with pytest.raises(ValueError, match="base_params"):
        nmi.extract_embeddings(model_path, np.zeros((10, 4)), np.zeros((10, 4)))


def test_extract_embeddings_no_max_samples_param(simple_data, tmp_path):
    """extract_embeddings does not accept a max_samples argument — passing one must raise TypeError."""
    x, y = simple_data
    model_path = str(tmp_path / 'model_ms.pt')
    nmi.run(
        x, y, mode='estimate',
        model=_MODEL,
        training=Training(n_epochs=2, learning_rate=1e-4, batch_size=32,
                          patience=1, save_best_model_path=model_path),
        n_workers=1,
    )
    with pytest.raises(TypeError, match="max_samples"):
        nmi.extract_embeddings(model_path, x, y, max_samples=100)


# ---------------------------------------------------------------------------
# plot_embeddings() visualization helper
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ['pca', 'none'])
def test_plot_embeddings_basic_methods(method):
    """plot_embeddings() must return Axes for 'pca' and 'none' methods."""
    z = np.random.randn(100, 4 if method == 'pca' else 2)
    ax = plot_embeddings(z, method=method, dim=2, show=False)
    assert ax is not None
    plt.close('all')


def test_plot_embeddings_with_continuous_color():
    """plot_embeddings() with continuous color should not raise."""
    z = np.random.randn(80, 4)
    color = np.random.randn(80)
    ax = plot_embeddings(z, color=color, method='pca', dim=2, show=False)
    assert ax is not None
    plt.close('all')


def test_plot_embeddings_with_categorical_color():
    """plot_embeddings() with integer labels should produce a legend."""
    z = np.random.randn(80, 4)
    labels = np.array([0, 1, 2] * 26 + [0, 1])
    ax = plot_embeddings(z, color=labels, method='pca', dim=2, show=False)
    assert ax is not None
    assert ax.get_legend() is not None
    plt.close('all')


@pytest.mark.slow
def test_plot_embeddings_auto_method_pca_fallback():
    """method='auto' should fall back to pca when embedding_dim > dim (and umap missing)."""
    z = np.random.randn(100, 16)
    # With embedding_dim=16 > dim=2, auto should apply reduction
    ax = plot_embeddings(z, method='auto', dim=2, show=False)
    assert ax is not None
    plt.close('all')


def test_plot_embeddings_none_method_requires_enough_dims():
    """method='none' with embedding_dim < dim must raise ValueError."""
    z = np.random.randn(50, 1)
    with pytest.raises(ValueError, match="embedding_dim"):
        plot_embeddings(z, method='none', dim=2)


def test_plot_embeddings_invalid_method_raises():
    """Unknown method must raise ValueError."""
    z = np.random.randn(50, 4)
    with pytest.raises(ValueError, match="not recognised"):
        plot_embeddings(z, method='xyz')


def test_plot_embeddings_3d():
    """plot_embeddings() with dim=3 should create a 3-D axes."""
    z = np.random.randn(60, 8)
    ax = plot_embeddings(z, method='pca', dim=3, show=False)
    assert ax is not None
    # 3-D axes have a set_zlabel method
    assert hasattr(ax, 'set_zlabel')
    plt.close('all')


# ---------------------------------------------------------------------------
# Build params keys — norm_layer / dropout / use_spectral_norm
# ---------------------------------------------------------------------------

def test_build_params_keys_include_norm_and_dropout():
    """_BUILD_PARAMS_KEYS must include dropout, norm_layer, and use_spectral_norm.

    Without these keys, models saved with BatchNorm/LayerNorm/dropout cannot
    be correctly reconstructed by extract_embeddings().
    """
    from neural_mi.analysis.task import _BUILD_PARAMS_KEYS
    for key in ('dropout', 'norm_layer', 'use_spectral_norm'):
        assert key in _BUILD_PARAMS_KEYS, (
            f"'{key}' is missing from _BUILD_PARAMS_KEYS. "
            f"Models using this setting cannot be reloaded via extract_embeddings()."
        )


# ---------------------------------------------------------------------------
# Saving every network a call trains
# ---------------------------------------------------------------------------

def _save_call(tmp_path, **kwargs):
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2))
    y = 0.8 * x + 0.5 * rng.standard_normal((300, 2))
    base = dict(model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                split=nmi.Split(mode='random'), show_progress=False, seed=0, device='cpu')
    base.update(kwargs)
    return nmi.run(x, y, **base)


def test_one_network_is_saved_to_the_path_as_given(tmp_path):
    import neural_mi as nmi
    path = tmp_path / 'best.pt'
    result = _save_call(tmp_path, mode='estimate',
                        training=nmi.Training(n_epochs=1, batch_size=64, save_best_model_path=str(path)))
    assert path.exists()
    assert result.get('model_path') == str(path.resolve())


def test_every_network_of_a_grid_is_saved_under_its_labels(tmp_path, caplog):
    import logging
    import neural_mi as nmi
    path = tmp_path / 'best.pt'
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        result = _save_call(tmp_path, mode='sweep', sweep_grid={'embedding_dim': [4, 8], 'run_id': [0, 1]},
                            training=nmi.Training(n_epochs=1, batch_size=64,
                                                  save_best_model_path=str(path)))
    assert 'saves every one' in caplog.text
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ['best_embedding_dim-4_run_id-0.pt', 'best_embedding_dim-4_run_id-1.pt',
                     'best_embedding_dim-8_run_id-0.pt', 'best_embedding_dim-8_run_id-1.pt']
    assert sorted(result.runs['model_path'].map(lambda p: p.split('/')[-1])) == names


def test_components_of_a_difference_are_saved_apart(tmp_path):
    import neural_mi as nmi
    rng = np.random.default_rng(1)
    w = rng.standard_normal((300, 2))
    result = _save_call(tmp_path, mode='conditional', conditional=nmi.Conditional(w_data=w),
                        training=nmi.Training(n_epochs=1, batch_size=64,
                                              save_best_model_path=str(tmp_path / 'm.pt')))
    assert sorted(p.name for p in tmp_path.iterdir()) == ['m_component-mi_w_y.pt', 'm_component-mi_xw_y.pt']
    assert result.details[0]['trainings']['model_path'].notna().all()


def test_a_directory_gets_generated_names(tmp_path):
    import neural_mi as nmi
    result = _save_call(tmp_path, mode='estimate',
                        training=nmi.Training(n_epochs=1, batch_size=64, save_best_model_path=str(tmp_path)))
    (saved,) = list(tmp_path.iterdir())
    assert saved.name.startswith('neuralmi_estimate_') and saved.suffix == '.pt'
    assert result.get('model_path') == str(saved.resolve())


def test_permutation_trials_save_nothing(tmp_path):
    import neural_mi as nmi
    _save_call(tmp_path, mode='estimate', permutation_test=True, n_permutations=2,
               training=nmi.Training(n_epochs=1, batch_size=64,
                                     save_best_model_path=str(tmp_path / 'm.pt')))
    assert [p.name for p in tmp_path.iterdir()] == ['m.pt']


def test_a_saved_network_reloads(tmp_path):
    import neural_mi as nmi
    path = tmp_path / 'm.pt'
    _save_call(tmp_path, mode='estimate',
               training=nmi.Training(n_epochs=1, batch_size=64, save_best_model_path=str(path)))
    zx, zy = nmi.extract_embeddings(str(path), np.zeros((5, 2)), np.zeros((5, 2)))
    assert zx.shape == (5, 4) and zy.shape == (5, 4)


@pytest.mark.parametrize("dim", [2, 3])
def test_plot_embeddings_without_color_raises_no_colormap_warning(dim):
    """Without values there is nothing for a colormap to map, and passing one
    anyway makes matplotlib warn that it was ignored."""
    import warnings
    z = np.random.randn(60, 4)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message="No data for colormapping")
        plot_embeddings(z, method='pca', dim=dim, show=False)
    plt.close('all')
