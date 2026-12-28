# tests/test_embedding_extraction.py
"""Tests for embedding extraction (during training and from a saved model) and plot_embeddings."""
import os
import re
import warnings

import matplotlib
matplotlib.use('Agg')  # non-interactive backend for CI
import matplotlib.pyplot as plt

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi import Model, Training, Evaluation, Output
from neural_mi.visualize import plot_embeddings

# _BASE kept for assertions that reference embedding_dim etc.
_BASE = {
    'max_epochs': 2, 'learning_rate': 1e-4, 'batch_size': 32,
    'patience': 1, 'embedding_dim': 8, 'hidden_dim': 16, 'n_layers': 1,
}
_MODEL = Model(embedding_dim=8, hidden_dim=16, n_layers=1)
_TRAINING = Training(max_epochs=2, learning_rate=1e-4, batch_size=32, patience=1)


@pytest.fixture(scope='module')
def simple_data():
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=500, n_channels=5, mi=1.0)
    return x, y


# ---------------------------------------------------------------------------
# return_embeddings during training (mi())
# ---------------------------------------------------------------------------

def test_return_embeddings_keys_present(simple_data):
    """return_embeddings=True must add embeddings_x/y to results.details."""
    x, y = simple_data
    results = nmi.mi(x, y, model=_MODEL, training=_TRAINING, output=Output(return_embeddings=True), n_workers=1)
    assert results.get('embeddings_x') is not None, "embeddings_x missing from details."
    assert results.get('embeddings_y') is not None, "embeddings_y missing from details."


def test_return_embeddings_shapes(simple_data):
    """Extracted embeddings should be 2-D numpy arrays."""
    x, y = simple_data
    results = nmi.mi(x, y, model=_MODEL, training=_TRAINING, output=Output(return_embeddings=True), n_workers=1)
    zx = results.get('embeddings_x')
    zy = results.get('embeddings_y')
    assert isinstance(zx, np.ndarray) and zx.ndim == 2
    assert isinstance(zy, np.ndarray) and zy.ndim == 2
    assert zx.shape[1] == _BASE['embedding_dim']
    assert zy.shape[1] == _BASE['embedding_dim']


def test_whitening_none_leaves_the_embeddings_as_they_are(simple_data):
    """embedding_whitening_method='none' takes the rotation from the cross-covariance of the embeddings as they
    are. Its singular values are those of that matrix, and the default 'std' gives others for the same network."""
    x, y = simple_data

    def rotation(method):
        output = Output(return_embeddings=True, return_rotated_embeddings=True, embedding_whitening_method=method)
        results = nmi.mi(x, y, model=_MODEL, training=_TRAINING, output=output, seed=0, n_workers=1)
        zx, zy = (np.asarray(results.get(f'embeddings_{side}'), dtype=np.float64) for side in 'xy')
        return results.get('embeddings_rotation_singular_values'), zx - zx.mean(axis=0), zy - zy.mean(axis=0)

    singular, zx, zy = rotation('none')
    expected = np.linalg.svd(zx.T @ zy / (len(zx) - 1), compute_uv=False)
    np.testing.assert_allclose(singular, expected, rtol=1e-6)
    assert not np.allclose(rotation('std')[0], singular)


@pytest.mark.parametrize('each_epoch', [True, False])
def test_the_rotation_of_the_tracked_embeddings(simple_data, each_epoch):
    """``rotate_each_epoch=True`` rotates the embeddings of each epoch with a matrix of their own. The default rotates
    every epoch with one matrix, so that the axes stay the same over the history."""
    x, y = simple_data
    output = Output(track_embeddings=50, return_rotated_embeddings=True, rotate_each_epoch=each_epoch,
                    return_rotation_matrices=True)
    result = nmi.mi(x, y, model=_MODEL, training=Training(max_epochs=3, batch_size=32), output=output, seed=0,
                    n_workers=1, show_progress=False)
    for side in 'xy':
        history, rotated = result.get(f'embedding_history_{side}'), result.get(f'embedding_history_{side}_rotated')
        matrices = (result.get(f'embedding_rotation_history_{side}') if each_epoch else
                    [result.get(f'embedding_rotation_{side}')] * len(history))
        assert len(history) == len(rotated) == len(matrices) == 3
        for embeddings, turned, matrix in zip(history, rotated, matrices):
            assert embeddings.shape == (50, _BASE['embedding_dim'])
            np.testing.assert_allclose(turned, (embeddings - embeddings.mean(axis=0)) @ matrix, atol=1e-5)
    # A rotation has one singular value for each column of the embeddings.
    values = result.get('embedding_rotation_singular_values')
    assert np.shape(values) == ((3, _BASE['embedding_dim']) if each_epoch else (_BASE['embedding_dim'],))


def test_return_embeddings_false_no_keys(simple_data):
    """return_embeddings=False (default) must NOT add embeddings to details."""
    x, y = simple_data
    results = nmi.mi(x, y, model=_MODEL, training=_TRAINING,
                     n_workers=1)   # return_embeddings defaults to False
    assert 'embeddings_x' not in results.details
    assert 'embeddings_y' not in results.details


def test_return_embeddings_uses_frozen_snapshot_not_live_shift_state(tmp_path, monkeypatch):
    """return_embeddings=True combined with use_random_window_offset=True must extract
    embeddings from the canonical (shift=0) view -- the same view the reported
    test_mi/train_mi are already scored against -- not whatever shift was left
    over in the dataset after the last training epoch."""
    from neural_mi.data.shifters import BundleShifter, safe_n_windows

    np.random.seed(0)
    torch.manual_seed(0)
    T, C, window_size = 3000, 2, 20
    x = np.random.randn(T, C).astype('float32')
    y = np.random.randn(T, C).astype('float32')

    # Force every drawn shift to a fixed, large, non-zero value so the dataset's
    # live .data is guaranteed to differ from the canonical shift=0 view by the
    # time training ends.
    drawn = []
    monkeypatch.setattr(BundleShifter, 'random_shift',
                        lambda self, generator=None: drawn.append(window_size // 2) or drawn[-1])

    model_path = str(tmp_path / 'model.pt')
    results = nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=window_size, step_size=window_size,
                     model=Model(embedding_dim=8, hidden_dim=16, n_layers=1),
                     training=Training(max_epochs=5, patience=10, use_random_window_offset=True),
                     output=Output(return_embeddings=True, save_best_model_path=model_path), n_workers=1,
                     show_progress=False, seed=0)
    assert drawn

    # Rows that shift leave one step at the end for the shift.
    n_windows = safe_n_windows(T, window_size, window_size, window_size - 1)
    x_canonical = torch.as_tensor(x).unfold(0, window_size, window_size)[:n_windows].contiguous()
    y_canonical = torch.as_tensor(y).unfold(0, window_size, window_size)[:n_windows].contiguous()
    zx_expected, zy_expected = nmi.extract_embeddings(model_path, x_canonical, y_canonical)

    np.testing.assert_allclose(results.get('embeddings_x'), zx_expected, atol=1e-6)
    np.testing.assert_allclose(results.get('embeddings_y'), zy_expected, atol=1e-6)


def test_embeddings_full_dataset_not_capped_by_max_eval_samples(simple_data):
    """max_eval_rows must not cap embedding extraction (it only controls eval MI)."""
    x, y = simple_data  # 500 samples
    results = nmi.mi(
        x, y, model=_MODEL, training=Training(max_epochs=2, learning_rate=1e-4, batch_size=32, patience=1),
        output=Output(return_embeddings=True), n_workers=1, evaluation=Evaluation(max_eval_rows=10))
    n_emb = results.get('embeddings_x').shape[0]
    # All ~500 windows must be embedded, not just the max_eval_rows=10 subset
    # used for the reported MI estimate.
    assert n_emb > 10, (
        f"Expected all dataset windows embedded, got {n_emb}. "
        "max_eval_rows must not gate embedding extraction."
    )


# ---------------------------------------------------------------------------
# extract_embeddings() from a saved model file
# ---------------------------------------------------------------------------

def test_model_saved_in_new_format(simple_data, tmp_path):
    """Saved model must use the extended format {state_dict, build_params}."""
    x, y = simple_data
    model_path = str(tmp_path / 'model.pt')
    nmi.mi(
        x, y, model=_MODEL, training=Training(max_epochs=2, learning_rate=1e-4, batch_size=32, patience=1),
        n_workers=1, output=Output(save_best_model_path=model_path))
    assert os.path.exists(model_path), "Model file was not created."
    loaded = torch.load(model_path, map_location='cpu', weights_only=False)
    assert isinstance(loaded, dict), "Saved model is not a dict."
    assert 'state_dict' in loaded, "Missing 'state_dict' key."
    assert 'build_params' in loaded, "Missing 'build_params' key (new format)."


def test_extract_embeddings_returns_arrays(simple_data, tmp_path):
    """extract_embeddings() must return two 2-D numpy arrays."""
    x, y = simple_data
    model_path = str(tmp_path / 'model.pt')
    nmi.mi(
        x, y, model=_MODEL, training=Training(max_epochs=2, learning_rate=1e-4, batch_size=32, patience=1),
        n_workers=1, output=Output(save_best_model_path=model_path))
    zx, zy = nmi.extract_embeddings(model_path, x, y)
    assert isinstance(zx, np.ndarray) and zx.ndim == 2
    assert isinstance(zy, np.ndarray) and zy.ndim == 2


def test_extract_embeddings_refuses_a_bare_state_dict(tmp_path):
    """A file that is not in the bundled format is refused with a message."""
    model_path = str(tmp_path / 'bare.pt')
    torch.save({'weight': torch.ones(4, 4)}, model_path)
    with pytest.raises(ValueError, match="not a network saved"):
        nmi.extract_embeddings(model_path, np.zeros((10, 4)), np.zeros((10, 4)))


def test_extract_embeddings_takes_its_settings_as_a_model():
    """The settings that a saved network could not store come as a group of settings, as in every call."""
    with pytest.raises(TypeError, match=r"extract_embeddings\(\) takes `model` as nmi.Model\(...\). "
                                        r"Write model=nmi.Model\(custom_encoder="):
        nmi.extract_embeddings('net.pt', np.zeros((5, 2)), np.zeros((5, 2)), model={'custom_encoder': object})


class TestTheSettingsOfASavedNetwork:
    """`model` gives what the file could not store. A setting that the file has with another value would describe the
    network a second time, so the call stops."""

    @pytest.fixture(scope='class')
    def rows(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(120, 3, 4)).astype(np.float32)
        return x, x + rng.normal(size=x.shape).astype(np.float32)

    @staticmethod
    def _saved(rows, folder, **model):
        path = str(folder / 'net.pt')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            nmi.mi(*rows, model=nmi.Model(**model), training=Training(max_epochs=1), seed=0, device='cpu',
                   show_progress=False, output=Output(save_best_model_path=path))
        return path

    @pytest.mark.parametrize('setting, saved, given', [
        ('activation', "'leaky_relu'", 'tanh'), ('hidden_dim', '64', 8), ('norm_layer', "'auto'", 'layer'),
        ('encoder_y', "'mlp'", 'gru'), ('embedding_dim_y', '64', 5), ('custom_encoder', 'None', torch.nn.Linear)])
    def test_another_value_stops_the_call_with_both(self, rows, tmp_path, setting, saved, given):
        path = self._saved(rows, tmp_path)
        written = getattr(given, '__name__', repr(given))
        with pytest.raises(ValueError, match=re.escape(
                f"The network of '{path}' was trained with {setting}={saved}. The call gives "
                f"model=nmi.Model({setting}={written}). A trained network keeps its settings")):
            nmi.extract_embeddings(path, *rows, model=nmi.Model(**{setting: given}))

    @pytest.mark.parametrize('trained, given', [
        ({}, {}), ({}, {'norm_layer': 'none', 'encoder_y': 'mlp', 'hidden_dim_y': 64}),
        ({'hidden_dim': [16, 8]}, {'hidden_dim': [16, 8], 'hidden_dim_y': [16, 8]}),
        ({'critic': 'hybrid', 'embedding_dim_y': 5}, {'critic': 'hybrid', 'embedding_dim_y': 5})])
    def test_the_same_value_changes_nothing(self, rows, tmp_path, trained, given):
        path = self._saved(rows, tmp_path, **trained)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            found = nmi.extract_embeddings(path, *rows, model=nmi.Model(**given))
        for ours, theirs in zip(found, nmi.extract_embeddings(path, *rows)):
            np.testing.assert_array_equal(ours, theirs)

    def test_a_setting_of_the_call_is_read(self, rows, tmp_path):
        """The rows that an encoder embeds at once bound the memory of the call and do not describe the network."""
        path, seen = self._saved(rows, tmp_path), []
        with pytest.MonkeyPatch.context() as patch:
            embed = nmi.models.embeddings.MLP.forward
            patch.setattr(nmi.models.embeddings.MLP, 'forward', lambda self, x: seen.append(len(x)) or embed(self, x))
            few = nmi.extract_embeddings(path, *rows, model=nmi.Model(max_rows_at_once=50))
        assert max(seen) == 50
        np.testing.assert_allclose(few[0], nmi.extract_embeddings(path, *rows)[0], atol=1e-5)

    def test_a_setting_of_the_training_is_named_as_unread(self, rows, tmp_path):
        path = self._saved(rows, tmp_path)
        with pytest.warns(UserWarning, match=re.escape(
                "These settings have no effect in this call and are ignored: nmi.Model(mi_weight=...) and "
                "nmi.Model(use_decoder=...) (extract_embeddings() trains no network and uses no decoder).")):
            nmi.extract_embeddings(path, *rows, model=nmi.Model(mi_weight=2.0, use_decoder=True))


def test_extract_embeddings_no_max_samples_param(simple_data, tmp_path):
    """extract_embeddings does not accept a max_samples argument — passing one must raise TypeError."""
    x, y = simple_data
    model_path = str(tmp_path / 'model_ms.pt')
    nmi.mi(
        x, y, model=_MODEL, training=Training(max_epochs=2, learning_rate=1e-4, batch_size=32, patience=1),
        n_workers=1, output=Output(save_best_model_path=model_path))
    with pytest.raises(TypeError, match="max_samples"):
        nmi.extract_embeddings(model_path, x, y, max_samples=100)


# ---------------------------------------------------------------------------
# plot_embeddings() visualization helper
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ['pca', 'none'])
def test_plot_embeddings_basic_methods(method):
    """plot_embeddings() must return Axes for 'pca' and 'none' methods."""
    z = np.random.randn(100, 4 if method == 'pca' else 2)
    ax = plot_embeddings(z, reduction_method=method, n_components=2, show=False)
    assert ax is not None
    plt.close('all')


def test_plot_embeddings_with_continuous_color():
    """plot_embeddings() with continuous color should not raise."""
    z = np.random.randn(80, 4)
    color = np.random.randn(80)
    ax = plot_embeddings(z, color=color, reduction_method='pca', n_components=2, show=False)
    assert ax is not None
    plt.close('all')


def test_plot_embeddings_with_categorical_color():
    """plot_embeddings() with integer labels should produce a legend."""
    z = np.random.randn(80, 4)
    labels = np.array([0, 1, 2] * 26 + [0, 1])
    ax = plot_embeddings(z, color=labels, reduction_method='pca', n_components=2, show=False)
    assert ax is not None
    assert ax.get_legend() is not None
    plt.close('all')


@pytest.mark.slow
def test_plot_embeddings_auto_method_pca_fallback():
    """method='auto' should fall back to pca when embedding_dim > dim (and umap missing)."""
    z = np.random.randn(100, 16)
    # With embedding_dim=16 > dim=2, auto should apply reduction
    ax = plot_embeddings(z, reduction_method='auto', n_components=2, show=False)
    assert ax is not None
    plt.close('all')


def test_plot_embeddings_none_method_requires_enough_dims():
    """reduction_method='none' with embedding_dim < n_components must raise ValueError."""
    z = np.random.randn(50, 1)
    with pytest.raises(ValueError, match="draws the first 2 embedding dimensions"):
        plot_embeddings(z, reduction_method='none', n_components=2)


def test_plot_embeddings_invalid_method_raises():
    """Unknown method must raise ValueError."""
    z = np.random.randn(50, 4)
    with pytest.raises(ValueError, match="must be one of 'auto'"):
        plot_embeddings(z, reduction_method='xyz')


def test_plot_embeddings_3d():
    """plot_embeddings() with n_components=3 should create a 3-D axes."""
    z = np.random.randn(60, 8)
    ax = plot_embeddings(z, reduction_method='pca', n_components=3, show=False)
    assert ax is not None
    # 3-D axes have a set_zlabel method
    assert hasattr(ax, 'set_zlabel')
    plt.close('all')


# ---------------------------------------------------------------------------
# Build params keys — norm_layer / dropout / use_spectral_norm
# ---------------------------------------------------------------------------

def test_build_params_keys_include_norm_and_dropout():
    """The settings that a saved network carries (models.factory.ARCHITECTURE_KEYS) include dropout, norm_layer
    and use_spectral_norm.

    Without these keys, models saved with BatchNorm/LayerNorm/dropout cannot
    be correctly reconstructed by extract_embeddings().
    """
    from neural_mi.models.factory import ARCHITECTURE_KEYS
    for key in ('dropout', 'norm_layer', 'use_spectral_norm'):
        assert key in ARCHITECTURE_KEYS, (
            f"'{key}' is missing from ARCHITECTURE_KEYS. "
            f"Models using this setting cannot be reloaded via extract_embeddings()."
        )


# ---------------------------------------------------------------------------
# Saving every network a call trains
# ---------------------------------------------------------------------------

def _save_call(tmp_path, function=None, **kwargs):
    """A call of ``function`` (MI by default) on a small pair, with the settings of ``kwargs``."""
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2))
    y = 0.8 * x + 0.5 * rng.standard_normal((300, 2))
    base = dict(model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                split=nmi.Split(split_method='random'), show_progress=False, seed=0, device='cpu')
    base.update(kwargs)
    return (function or nmi.mi)(x, y, **base)


def test_one_network_is_saved_to_the_path_as_given(tmp_path):
    import neural_mi as nmi
    path = tmp_path / 'best.pt'
    result = _save_call(tmp_path, training=nmi.Training(max_epochs=1, batch_size=64),
                        output=nmi.Output(save_best_model_path=str(path)))
    assert path.exists()
    assert result.get('model_path') == str(path.resolve())


def test_every_network_of_a_grid_is_saved_under_its_labels(tmp_path, caplog):
    import logging
    import neural_mi as nmi
    path = tmp_path / 'best.pt'
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        result = _save_call(tmp_path, n_repeats=2, sweep_grid={'embedding_dim': [4, 8]},
                            training=nmi.Training(max_epochs=1, batch_size=64),
                            output=nmi.Output(save_best_model_path=str(path)))
    assert 'saves every one' in caplog.text
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ['best_embedding_dim-4_repeat_id-0.pt', 'best_embedding_dim-4_repeat_id-1.pt',
                     'best_embedding_dim-8_repeat_id-0.pt', 'best_embedding_dim-8_repeat_id-1.pt']
    assert sorted(result.repeats['model_path'].map(lambda p: p.split('/')[-1])) == names


def test_components_of_a_difference_are_saved_apart(tmp_path):
    import neural_mi as nmi
    rng = np.random.default_rng(1)
    w = rng.standard_normal((300, 2))
    result = _save_call(tmp_path, function=lambda x, y, **kw: nmi.conditional_mi(x, y, given=w, **kw),
                        training=nmi.Training(max_epochs=1, batch_size=64),
                        output=nmi.Output(save_best_model_path=str(tmp_path / 'm.pt')))
    assert sorted(p.name for p in tmp_path.iterdir()) == ['m_term-mi_w_y.pt', 'm_term-mi_xw_y.pt']
    assert result.details[0]['trainings']['model_path'].notna().all()


def test_a_directory_gets_generated_names(tmp_path):
    import neural_mi as nmi
    result = _save_call(tmp_path, training=nmi.Training(max_epochs=1, batch_size=64),
                        output=nmi.Output(save_best_model_path=str(tmp_path)))
    (saved,) = list(tmp_path.iterdir())
    assert saved.name.startswith('neuralmi_mi_') and saved.suffix == '.pt'
    assert result.get('model_path') == str(saved.resolve())


def test_permutation_trials_save_nothing(tmp_path):
    import neural_mi as nmi
    _save_call(tmp_path, permutation=nmi.Permutation(n_permutations=2),
               training=nmi.Training(max_epochs=1, batch_size=64),
               output=nmi.Output(save_best_model_path=str(tmp_path / 'm.pt')))
    assert [p.name for p in tmp_path.iterdir()] == ['m.pt']


def test_a_saved_network_reloads(tmp_path):
    import neural_mi as nmi
    path = tmp_path / 'm.pt'
    _save_call(tmp_path, training=nmi.Training(max_epochs=1, batch_size=64),
               output=nmi.Output(save_best_model_path=str(path)))
    zx, zy = nmi.extract_embeddings(str(path), np.zeros((5, 2)), np.zeros((5, 2)))
    assert zx.shape == (5, 4) and zy.shape == (5, 4)


@pytest.mark.parametrize("n_components", [2, 3])
def test_plot_embeddings_without_color_raises_no_colormap_warning(n_components):
    """Without values there is nothing for a colormap to map, and passing one
    anyway makes matplotlib warn that it was ignored."""
    import warnings
    z = np.random.randn(60, 4)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message="No data for colormapping")
        plot_embeddings(z, reduction_method='pca', n_components=n_components, show=False)
    plt.close('all')


def test_a_path_that_cannot_be_written_is_refused_before_any_training(simple_data, tmp_path, monkeypatch):
    from neural_mi.training.trainer import Trainer
    x, y = simple_data
    blocker = tmp_path / 'a_file'
    blocker.write_text('')
    monkeypatch.setattr(Trainer, 'train', lambda *args, **kwargs: pytest.fail('the call trained a network'))
    with pytest.raises(ValueError, match="is a file and not a folder"):
        nmi.mi(x, y, output=Output(save_best_model_path=str(blocker / 'net.pt')), show_progress=False)


def test_rows_of_another_form_are_refused_with_the_form_of_the_training(simple_data, tmp_path):
    """extract_embeddings() cuts no window. Rows of another form than the rows of the training stop the call with
    the form of both."""
    x, y = simple_data
    path = str(tmp_path / 'net.pt')
    nmi.mi(x, y, window_size=3, training=Training(max_epochs=1), model=Model(hidden_dim=8, embedding_dim=4),
           output=Output(save_best_model_path=path), show_progress=False, seed=0)
    with pytest.raises(nmi.DataShapeError, match="It was trained on rows of X with 5 channels of 3 values"):
        nmi.extract_embeddings(path, x, y)
    rows = np.zeros((7, 5, 3))
    with pytest.raises(nmi.DataShapeError, match="`x` and `y` must have the same number of rows. They have 7 and 6."):
        nmi.extract_embeddings(path, rows, rows[:6])
    with pytest.raises(nmi.DataShapeError, match="`x` is a tuple of 2 parts. .* cuts no window"):
        nmi.extract_embeddings(path, (rows, rows), rows)


@pytest.fixture(scope='module')
def network_of_rows(tmp_path_factory):
    """A saved network of X and Y with 2 channels each."""
    path = str(tmp_path_factory.mktemp('network') / 'rows.pt')
    x = np.random.default_rng(0).standard_normal((60, 2)).astype(np.float32)
    nmi.mi(x, x, training=Training(max_epochs=1), model=Model(hidden_dim=8, embedding_dim=4),
           output=Output(save_best_model_path=path), show_progress=False, seed=0)
    return path


@pytest.mark.parametrize('side', ['x', 'y'])
@pytest.mark.parametrize('kind, value, reason', [
    (TypeError, 3.0, 'must be an array of one or more rows. It is 3.0.'),
    (TypeError, None, 'must be an array of one or more rows. It is None.'),
    (TypeError, 'rows.npy', "must be an array of one or more rows. It is 'rows.npy'."),
    (TypeError, nmi.Continuous(np.zeros((30, 2))), 'must be an array of one or more rows. It is nmi.Continuous('),
    (nmi.DataShapeError, np.array(3.0), 'must be an array of one or more rows. It is array(3.).'),
    (nmi.DataShapeError, [np.zeros((30, 2)), np.zeros((30, 1))], 'is a list of parts with different shapes, such as '
                                                                 '(30, 2) and (30, 1)'),
    (nmi.InsufficientDataError, np.zeros((0, 2)), 'must be an array of one or more rows. It is array([], shape=(0, 2)'),
], ids=['a number', 'None', 'a text', 'a record', 'one value', 'parts of different shapes', 'no row'])
def test_a_value_without_rows_is_refused_as_in_a_direct_call(network_of_rows, side, kind, value, reason):
    """extract_embeddings() reads its rows as they are. A value without rows stops it with the class and the text of a
    direct call of an estimator."""
    rows = {'x': np.zeros((30, 2)), 'y': np.zeros((30, 2)), side: value}
    with pytest.raises(kind) as stopped:
        nmi.extract_embeddings(network_of_rows, **rows)
    assert type(stopped.value) is kind and str(stopped.value).startswith(f'`{side}` {reason}')


def test_a_part_of_the_x_of_a_joint_term_without_rows_is_refused(tmp_path):
    """The network of a joint term reads X as a tuple of two parts. Each part is checked."""
    rng = np.random.default_rng(0)
    x, y, w = (rng.standard_normal((60, 2)).astype(np.float32) for _ in range(3))
    path = str(tmp_path / 'net.pt')
    nmi.conditional_mi(x, y, given=w, training=Training(max_epochs=1), model=Model(hidden_dim=8, embedding_dim=4),
                       output=Output(save_best_model_path=path), show_progress=False, seed=0)
    joint = next(str(file) for file in tmp_path.iterdir() if 'mi_xw_y' in file.name)
    assert nmi.extract_embeddings(joint, (x, w), y)[0].shape == (60, 4)
    with pytest.raises(TypeError, match='`x` must be an array of one or more rows. It is None.'):
        nmi.extract_embeddings(joint, (x, None), y)
    with pytest.raises(nmi.InsufficientDataError, match='`x` must be an array of one or more rows'):
        nmi.extract_embeddings(joint, (x[:0], w), y)


def _network_of_windows(tmp_path, encoder, scaling):
    """A saved network of X with 3 channels of 6 values and of Y with 2 channels of 6 values."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 3)).astype(np.float32)
    y = (x[:, :2] + rng.standard_normal((300, 2))).astype(np.float32)
    path = str(tmp_path / f'{encoder}_{scaling}.pt')
    nmi.mi(x, y, window_size=6, training=Training(max_epochs=1),
           model=Model(encoder=encoder, hidden_dim=8, embedding_dim=4, n_layers=1, use_input_scaling=scaling),
           output=Output(save_best_model_path=path), show_progress=False, seed=0)
    return path


@pytest.mark.parametrize('scaling', [True, False])
@pytest.mark.parametrize('encoder', ['mlp', 'cnn', 'gru', 'tcn', 'transformer', 'lru'])
def test_rows_with_other_channels_than_the_rows_of_the_training_are_refused(tmp_path, encoder, scaling):
    """A network reads rows with the channels of the rows of its training. The scaling of the input repeats a
    row of one channel for each of its channels, and an MLP reads the 18 values of rows with the two axes
    exchanged as its own. Each such row stops the call with the form of both, before a row is read."""
    path = _network_of_windows(tmp_path, encoder, scaling)
    rows_x, rows_y = torch.randn(5, 3, 6), torch.randn(5, 2, 6)
    zx, zy = nmi.extract_embeddings(path, rows_x, rows_y)
    assert zx.shape == zy.shape == (5, 4)
    trained = "It was trained on rows of X with 3 channels of 6 values and rows of Y with 2 channels of 6 values"
    for other_x, other_y in ((rows_x[:, :1], rows_y), (rows_x, rows_y[:, :1]), (rows_x.transpose(1, 2), rows_y),
                             (torch.randn(5, 4, 6), rows_y), (rows_x[:, 0], rows_y),
                             (rows_x[:, 0, 0], rows_y[:, 0, 0])):
        with pytest.raises(nmi.DataShapeError, match="cannot read rows of the shapes .*" + trained):
            nmi.extract_embeddings(path, other_x, other_y)


@pytest.mark.parametrize('encoder, scaling, rows', [('mlp', True, (5, 3, 7)), ('lru', False, (5, 18))])
def test_a_row_that_stops_an_encoder_in_torch_stops_the_call_with_the_form_of_both(tmp_path, encoder, scaling, rows):
    """An encoder stops in torch on rows that it cannot read, with an error about their sizes or about their axes.
    The MLP stops on windows of 7 values with a RuntimeError, because it was trained on windows of 6. The LRU stops
    on flat rows with an IndexError. Each of them stops the call with the message of the library."""
    path = _network_of_windows(tmp_path, encoder, scaling)
    with pytest.raises(nmi.DataShapeError, match="cannot read rows of the shapes .* It was trained on rows of X with "
                                                 "3 channels of 6 values"):
        nmi.extract_embeddings(path, torch.randn(rows), torch.randn(5, 2, 6))


@pytest.mark.parametrize('encoder', ['cnn', 'gru', 'tcn', 'transformer', 'lru', 'deepsets'])
def test_a_network_with_an_encoder_of_windows_refuses_rows_of_more_than_four_axes(tmp_path, encoder):
    """The call refuses one such row as it refuses five. The LRU returns an array of another form for one row of the
    first shape, and DeepSets reads rows of the second shape as windows of 6 values."""
    path = _network_of_windows(tmp_path, encoder, True)
    for n_rows in (1, 5):
        for shape in ((3, 1, 2, 3), (3, 6, 1, 1)):
            with pytest.raises(nmi.DataShapeError, match="cannot read rows of the shapes .* It was trained on rows of "
                                                         "X with 3 channels of 6 values"):
                nmi.extract_embeddings(path, torch.randn(n_rows, *shape), torch.randn(n_rows, 2, 6))


def test_an_encoder_of_sequences_reads_an_image_as_the_windows_of_its_training(tmp_path):
    """The network was trained on windows of 6 values. An image of 2 by 3 pixels has 6 values for each channel."""
    path = _network_of_windows(tmp_path, 'lru', True)
    windows, rows_y = torch.randn(5, 3, 6), torch.randn(5, 2, 6)
    found, expected = (nmi.extract_embeddings(path, x, rows_y)[0] for x in (windows.reshape(5, 3, 2, 3), windows))
    assert np.array_equal(found, expected)


class _MeanOverTheWindow(nmi.models.BaseEncoder):
    """An encoder of the caller that reads the last axis of its rows."""
    input_style = 'channels'

    def __init__(self, input_dim, embedding_dim, **settings):
        super().__init__()
        self.layer = torch.nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.layer(x.mean(dim=2))


@pytest.mark.parametrize('encoder', ['mlp', 'cnn', 'gru', 'lstm', 'tcn', 'transformer', 'lru', 'deepsets',
                                     _MeanOverTheWindow], ids=lambda e: e if isinstance(e, str) else 'custom_encoder')
def test_a_network_reads_the_rows_without_a_window_that_trained_it(tmp_path, encoder):
    """A call reads rows without a window as windows of one sample. The saved network reads both forms of the rows,
    also as the two parts of a joint term. A refusal gives the shapes that the caller passed."""
    rng = np.random.default_rng(0)
    x, y, w = (rng.standard_normal((60, n)).astype(np.float32) for n in (3, 2, 4))
    windows = [rows[:, :, None] for rows in (x, y, w)]
    kind = 'encoder' if isinstance(encoder, str) else 'custom_encoder'
    settings = dict(training=Training(max_epochs=1), model=Model(hidden_dim=8, embedding_dim=4, n_layers=1,
                                                                 **{kind: encoder}), show_progress=False, seed=0)
    path = str(tmp_path / 'rows.pt')
    nmi.mi(x, y, output=Output(save_best_model_path=path), **settings)
    for found, expected in zip(nmi.extract_embeddings(path, x, y), nmi.extract_embeddings(path, *windows[:2])):
        assert found.shape == (60, 4) and np.array_equal(found, expected)
    with pytest.raises(nmi.DataShapeError, match=r"cannot read rows of the shapes \(60, 4\) and \(60, 2\). It was "
                                                 r"trained on rows of X with 3 channels of 1 value"):
        nmi.extract_embeddings(path, w, y)
    nmi.conditional_mi(x, y, given=w, output=Output(save_best_model_path=str(tmp_path / 'cmi.pt')), **settings)
    joint = str(tmp_path / 'cmi_term-mi_xw_y.pt')
    for found, expected in zip(nmi.extract_embeddings(joint, (x, w), y),
                               nmi.extract_embeddings(joint, (windows[0], windows[2]), windows[1])):
        assert found.shape == (60, 4) and np.array_equal(found, expected)


@pytest.mark.filterwarnings('ignore')
@pytest.mark.parametrize('of', ['one network', 'the joint term'])
def test_rows_of_one_axis_are_the_rows_of_one_channel(tmp_path, of):
    """An array of one axis is one channel in every call. A network that was trained on one channel therefore gives the
    embeddings of the column, and so does the network of a joint term for each of its two parts."""
    rng = np.random.default_rng(0)
    x, w = rng.standard_normal((2, 300)).astype(np.float32)
    y = x + w + rng.standard_normal(300).astype(np.float32)
    settings = dict(training=Training(max_epochs=1), model=Model(hidden_dim=8, embedding_dim=4, n_layers=1),
                    output=Output(save_best_model_path=str(tmp_path / 'one.pt')), show_progress=False, seed=0)
    if of == 'one network':
        nmi.mi(x, y, **settings)
        found = nmi.extract_embeddings(str(tmp_path / 'one.pt'), x, y)
        column = nmi.extract_embeddings(str(tmp_path / 'one.pt'), x[:, None], y[:, None])
    else:
        nmi.conditional_mi(x, y, given=w, **settings)
        joint = str(tmp_path / 'one_term-mi_xw_y.pt')
        found = nmi.extract_embeddings(joint, (x, w), y)
        column = nmi.extract_embeddings(joint, (x[:, None], w[:, None]), y[:, None])
    assert found[0].shape == (300, 4)
    assert all(np.array_equal(a, b) for a, b in zip(found, column))


def test_a_critic_without_an_embedding_keeps_its_refusal_for_rows_of_another_form(tmp_path):
    """Model(critic='concat') scores the pair as a whole, so its network gives no embedding of any rows. The call
    says so for rows of every form. Rows with other channels than the rows of the training get this message too."""
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((300, 3)).astype(np.float32), rng.standard_normal((300, 2)).astype(np.float32)
    path = str(tmp_path / 'concat.pt')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nmi.mi(x, y, window_size=6, model=Model(critic='concat', hidden_dim=8, n_layers=1),
               training=Training(max_epochs=1), output=Output(save_best_model_path=path), show_progress=False, seed=0)
    for rows in ((5, 3, 6), (5, 1, 6), (5, 6, 3), (5, 18)):
        with pytest.raises(ValueError, match=r"Model\(critic='concat'\) gives no embedding of either side"):
            nmi.extract_embeddings(path, torch.randn(*rows), torch.randn(5, 2, 6))


def test_a_network_of_a_joint_term_names_the_two_parts_of_its_rows(tmp_path):
    """The X of the joint term of a conditional MI is a tuple of two parts. A tuple of another length, or one
    array, is refused with the form of the rows of the training."""
    rng = np.random.default_rng(0)
    x, y, w = rng.normal(size=(400, 3)), rng.normal(size=(400, 2)), rng.normal(size=(400, 2))
    nmi.conditional_mi(x, y, given=w, window_size=4, training=Training(max_epochs=1),
                       model=Model(hidden_dim=8, embedding_dim=4, n_layers=1),
                       output=Output(save_best_model_path=str(tmp_path / 'cmi.pt')), show_progress=False, seed=0)
    joint = str(tmp_path / 'cmi_term-mi_xw_y.pt')
    rows_x, rows_w, rows_y = torch.randn(10, 3, 4), torch.randn(10, 2, 4), torch.randn(10, 2, 4)
    form = "rows of X as a tuple of two parts, one of 3 channels of 4 values and one of 2 channels of 4 values"
    with pytest.raises(ValueError, match=form + r"\. `x` is a tuple of 3 parts"):
        nmi.extract_embeddings(joint, (rows_x, rows_w, rows_w), rows_y)
    with pytest.raises(ValueError, match=form + r"\. `x` is one array"):
        nmi.extract_embeddings(joint, rows_x, rows_y)
    zx, _ = nmi.extract_embeddings(joint, (rows_x, rows_w), rows_y)
    assert zx.shape == (10, 4)
