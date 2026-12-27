"""A custom critic is a recipe the library builds in each task.

``Model(custom_critic=...)`` takes a class or function, which every task calls
under its own seed with the sizes and settings it names, as
``custom_encoder`` works. Every repeat and every term of a difference
therefore trains a critic of its own. An object is refused.

The library builds the decoders of ``Model(use_decoder=True)`` beside such a
critic, so a setting that a decoder reads has an effect and a grid can vary it.
"""
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

import neural_mi as nmi

_TRAINING = nmi.Training(max_epochs=2, batch_size=32)


class Recipe(nmi.models.BaseCritic):
    """A dot-product critic sized by what the library passes, recording every build. In the joint term of a
    difference X is the pair (rest of X, conditioning set), and its size is a pair too."""
    built = []

    def __init__(self, input_dim_x, input_dim_y, embedding_dim):
        super().__init__()
        Recipe.built.append((input_dim_x, input_dim_y, embedding_dim))
        self.fx = nn.Linear(sum(input_dim_x) if isinstance(input_dim_x, tuple) else input_dim_x, embedding_dim)
        self.fy = nn.Linear(input_dim_y, embedding_dim)

    def forward(self, x, y):
        parts = x if isinstance(x, tuple) else (x,)
        x = torch.cat([part.reshape(part.shape[0], -1) for part in parts], dim=1)
        zx, zy = self.fx(x), self.fy(y.reshape(y.shape[0], -1))
        return zx @ zy.T, torch.tensor(0.0)


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2)).astype(np.float32)
    return x, (x + rng.standard_normal((n, 2))).astype(np.float32)


def _run(*args, function=None, **kwargs):
    """A call of ``function`` (MI by default) with the small training, and the warnings that it gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = (function or nmi.mi)(*args, training=_TRAINING, show_progress=False, n_workers=1, **kwargs)
    return result, [str(w.message) for w in caught]


@pytest.mark.parametrize('value', [Recipe(2, 2, 4), object()], ids=['module', 'not_callable'])
def test_an_object_is_refused_with_the_form_of_a_recipe(value):
    x, y = _data()
    with pytest.raises(TypeError, match=r"custom_critic=MyCritic"):
        nmi.mi(x, y, model=nmi.Model(custom_critic=value), training=_TRAINING, show_progress=False)


def test_every_repeat_builds_its_own_critic_with_the_sizes_it_names():
    Recipe.built.clear()
    x, y = _data()
    _run(x, y, model=nmi.Model(custom_critic=Recipe, embedding_dim=6),
         n_repeats=3, seed=0, device='cpu')     # choosing a device would build one more
    assert Recipe.built == [(2, 2, 6)] * 3


def test_every_term_of_a_difference_builds_its_own():
    Recipe.built.clear()
    x, y = _data()
    w = x[:, :1].copy()
    result, _ = _run(x, y, function=nmi.conditional_mi, given=w,
                     model=nmi.Model(custom_critic=Recipe, embedding_dim=4), seed=0, device='cpu')
    # The terms build in the order of their kind: the pair (X, W), then the conditioning term.
    assert Recipe.built == [((2, 1), 2, 4), (1, 2, 4)]
    assert result.repeats is not None and len(result.repeats) == 1


def test_a_recipe_that_cannot_take_the_pair_is_told_why():
    class OneX(nmi.models.BaseCritic):
        def __init__(self, input_dim_x, input_dim_y, embedding_dim):
            super().__init__()
            self.fx, self.fy = nn.Linear(input_dim_x, embedding_dim), nn.Linear(input_dim_y, embedding_dim)

        def forward(self, x, y):
            return self.fx(x.reshape(x.shape[0], -1)) @ self.fy(y.reshape(y.shape[0], -1)).T, torch.tensor(0.0)

    x, y = _data()
    with pytest.raises(TypeError) as caught:
        _run(x, y, function=nmi.conditional_mi, given=x[:, :1].copy(),
             model=nmi.Model(custom_critic=OneX), seed=0, device='cpu')
    assert any('the pair (rest of X, conditioning set)' in note for note in caught.value.__notes__)


@pytest.mark.parametrize('recipe, text', [
    (dict, "Model(custom_critic=...) must build a torch.nn.Module. It built a 'dict'."),
    (max, 'max expected at least 1 argument, got 0'),
], ids=['a class', 'a function'])
def test_a_recipe_without_a_signature_stops_with_its_own_reason(recipe, text):
    """Python gives no signature for some of its built-in classes and functions, so the call builds such a recipe
    without an argument. The reason is what it builds or its own error."""
    x, y = _data()
    with pytest.raises(TypeError) as caught:
        _run(x, y, model=nmi.Model(custom_critic=recipe), seed=0, device='cpu')
    assert str(caught.value) == text


def test_the_same_seed_gives_the_same_result():
    x, y = _data()
    first, _ = _run(x, y, model=nmi.Model(custom_critic=Recipe), seed=3)
    second, _ = _run(x, y, model=nmi.Model(custom_critic=Recipe), seed=3)
    assert first.estimate == second.estimate


def test_a_setting_the_recipe_does_not_take_says_so():
    x, y = _data()
    _, messages = _run(x, y, model=nmi.Model(custom_critic=Recipe, embedding_dim=8, hidden_dim=16), seed=0)
    said = [m for m in messages if 'no effect' in m]
    assert said and 'hidden_dim' in said[0] and 'embedding_dim' not in said[0].split('ignored:')[1]


def test_the_variational_settings_apply_and_are_not_called_ignored():
    """The trainer's loss is the KL term the critic returns minus mi_weight times the MI term, whatever builds
    the critic, so the two settings change the training and the warning does not list them."""
    x, y = _data()
    _, messages = _run(x, y, model=nmi.Model(custom_critic=Recipe, use_variational=True, mi_weight=4.0), seed=0)
    said = ' '.join(m for m in messages if 'no effect' in m)
    assert 'use_variational' not in said and 'mi_weight' not in said
    _, messages = _run(x, y, model=nmi.Model(custom_critic=Recipe, mi_weight=4.0), seed=0)
    assert any('Model(mi_weight=...) (Model(use_variational=True) only)' in m for m in messages)


class WithEmbeddings(Recipe):
    """The recipe above, giving the embedding of each side that a decoder rebuilds the side from."""

    def get_embeddings(self, x, y):
        parts = x if isinstance(x, tuple) else (x,)
        x = torch.cat([part.reshape(part.shape[0], -1) for part in parts], dim=1)
        return self.fx(x), self.fy(y.reshape(y.shape[0], -1))


def test_a_decoder_needs_the_embedding_of_each_side():
    """A decoder rebuilds each side from the critic's embedding of it. A recipe that gives none is refused,
    and one that gives them trains with decoders at the size of its embeddings, whatever Model's
    embedding_dim says."""
    x, y = _data()
    with pytest.raises(ValueError, match="needs the embedding of each side from the critic"):
        _run(x, y, model=nmi.Model(custom_critic=Recipe, use_decoder=True), seed=0)

    def six_wide(input_dim_x, input_dim_y):
        return WithEmbeddings(input_dim_x, input_dim_y, 6)

    result, _ = _run(x, y, model=nmi.Model(custom_critic=six_wide, use_decoder=True), seed=0)
    assert np.isfinite(result.estimate)


_WITH_DECODERS = dict(custom_critic=WithEmbeddings, use_decoder=True, hidden_dim=16, n_layers=1)


@pytest.mark.parametrize('settings', [
    {'encoder': 'cnn'}, {'encoder_y': 'cnn'}, {'hidden_dim': 8}, {'hidden_dim_y': 8}, {'n_layers': 2},
    {'n_layers_y': 2}, {'activation': 'tanh'}, {'reconstruction_weight': 0.5},
    {'decoder_output_activation_x': 'sigmoid'}, {'decoder_output_activation_y': 'sigmoid'}],
    ids=lambda settings: next(iter(settings)))
def test_the_decoders_read_their_settings_beside_a_critic_of_the_caller(settings):
    """The decoder of a side follows the encoder that the settings name for the side. Each setting of a decoder
    changes the reconstruction, and no warning calls it ignored."""
    x, y = _data()
    before, messages = _run(x, y, model=nmi.Model(**_WITH_DECODERS), seed=0)
    after, more = _run(x, y, model=nmi.Model(**{**_WITH_DECODERS, **settings}), seed=0)
    assert not [m for m in messages + more if 'no effect' in m]
    assert np.isfinite(after.get('decoder_recon_loss'))
    assert after.get('decoder_recon_loss') != before.get('decoder_recon_loss')


def test_a_setting_that_no_decoder_reads_is_named_beside_a_critic_of_the_caller():
    """The decoder of an MLP has no kernel and no dropout. The decoder of a CNN has a kernel. A setting of the
    decoders without a decoder has no effect, and the warning gives the setting that builds them."""
    x, y = _data()
    set_too = dict(activation='tanh', kernel_size=5, dropout=0.2)
    _, messages = _run(x, y, model=nmi.Model(**_WITH_DECODERS, **set_too), seed=0)
    [said] = [m for m in messages if 'no effect' in m]
    assert 'Model(dropout=...) and Model(kernel_size=...) (Model(custom_critic=...) builds the critic' in said
    _, messages = _run(x, y, model=nmi.Model(**_WITH_DECODERS, **set_too, encoder='cnn'), seed=0)
    [said] = [m for m in messages if 'no effect' in m]
    assert 'Model(dropout=...) (Model(custom_critic=...) builds the critic' in said and 'kernel_size' not in said
    _, messages = _run(x, y, model=nmi.Model(custom_critic=WithEmbeddings, reconstruction_weight=0.5), seed=0)
    assert any('Model(reconstruction_weight=...) (Model(use_decoder=True) only)' in m for m in messages)


@pytest.mark.parametrize('grid', [
    {'use_decoder': [False, True]}, {'encoder': ['mlp', 'cnn']}, {'hidden_dim': [4, 8]},
    {'activation': ['relu', 'tanh']}, {'reconstruction_weight': [0.1, 0.5]}], ids=lambda grid: next(iter(grid)))
def test_a_grid_over_a_setting_of_the_decoders_runs_beside_a_critic_of_the_caller(grid):
    x, y = _data()
    result, _ = _run(x, y, model=nmi.Model(**_WITH_DECODERS), sweep_grid=grid, seed=0)
    first, second = result.repeats['decoder_recon_loss']
    assert np.isfinite(second) and first != second


def test_a_grid_over_a_setting_that_no_decoder_reads_stops_beside_a_critic_of_the_caller():
    x, y = _data()
    with pytest.raises(ValueError, match="sweep_grid varies 'kernel_size', but nothing in this call reads"):
        _run(x, y, model=nmi.Model(**_WITH_DECODERS), sweep_grid={'kernel_size': [3, 5]}, seed=0)


def test_input_scaling_the_recipe_does_not_take_leaves_the_scale_check_on():
    """Rows far from unit scale warn unless the encoders scale them. A recipe that does not name
    use_input_scaling never receives it, so the check still warns."""
    x, y = _data()
    _, messages = _run(1000 * x, 1000 * y, model=nmi.Model(custom_critic=Recipe, use_input_scaling=True),
                       seed=0)
    assert any('from unit scale' in m for m in messages)


def test_a_recipe_that_needs_more_than_the_library_passes_is_refused():
    def needs_more(input_dim_x, something_else):
        return Recipe(input_dim_x, 2, 4)

    x, y = _data()
    with pytest.raises(Exception, match='something_else'):
        nmi.mi(x, y, model=nmi.Model(custom_critic=needs_more), training=_TRAINING, show_progress=False,
               n_workers=1)
