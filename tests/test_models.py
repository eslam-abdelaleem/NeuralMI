# tests/test_models.py
"""The networks of a call: the encoders, the critics that score pairs of rows, the decoders and the networks of the
caller."""
import dataclasses
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

import neural_mi as nmi
from neural_mi.defaults import base_settings
from neural_mi.models.critics import CRITICS
from neural_mi.models.embeddings import ENCODERS, BaseEncoder, DeepSets
from neural_mi.models.factory import build_critic
from tests.helpers import FAST, noisy_copy, quietly, spike_trains, with_warnings

IMAGE_ENCODERS = ['cnn2d']


def critic_of(critic='separable', **settings):
    """The critic that a call builds for windows of 2 channels and 8 samples, or for images of 8 x 8 pixels."""
    sizes = dict(input_dim_x=16, input_dim_y=16, n_channels_x=2, n_channels_y=2, window_size=8)
    torch.manual_seed(0)
    small = {'embedding_dim': 4, 'hidden_dim': 16, 'n_layers': 1}
    return build_critic(critic, base_settings({**sizes, **small, **settings}))


def rows_for(encoder, n=12):
    shape = (n, 2, 8, 8) if encoder in IMAGE_ENCODERS else (n, 2, 8)
    return torch.randn(*shape, generator=torch.Generator().manual_seed(0))


class TestTheEncoders:
    @pytest.mark.parametrize('name', ENCODERS)
    def test_each_embeds_every_row_and_learns(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            encoder = critic_of(encoder=name).encoder
        z = encoder(rows_for(name))
        z = z[0] if isinstance(z, tuple) else z
        z.pow(2).sum().backward()
        assert z.shape == (12, 4) and all(p.grad is not None for p in encoder.parameters() if p.requires_grad)

    @pytest.mark.parametrize('name', [n for n in ENCODERS if n != 'cnn2d'])
    def test_each_runs_in_a_call(self, name):
        x, y = noisy_copy(n=600)
        settings = {**FAST, 'model': nmi.Model(encoder=name, embedding_dim=4, hidden_dim=16, n_layers=1)}
        assert np.isfinite(quietly(nmi.mi, x, y, window_size=4, **settings).estimate)

    def test_an_encoder_of_images_reads_images_alone(self):
        images = np.random.default_rng(0).standard_normal((200, 1, 8, 8))
        settings = {**FAST, 'model': nmi.Model(encoder='cnn2d', embedding_dim=4, hidden_dim=16, n_layers=1)}
        assert np.isfinite(quietly(nmi.mi, images, images + 0.1, **settings).estimate)
        with pytest.raises((TypeError, ValueError), match='cnn2d'):
            nmi.mi(images[:, :, 0], images[:, :, 1], **settings)

    def test_deepsets_reads_spike_times_in_any_order_and_leaves_out_the_padding(self):
        encoder = DeepSets(input_dim=2, hidden_dim=16, embedding_dim=4, n_layers=1).eval()
        times = torch.tensor([[[0.1, 0.4, 0.0], [0.2, 0.3, 0.6]]])
        padded = torch.cat([times[..., [1, 0, 2]], torch.zeros(1, 2, 2)], dim=-1)
        torch.testing.assert_close(encoder(times), encoder(padded))

    def test_a_network_of_torchvision(self):
        pytest.importorskip('torchvision')
        x = np.random.default_rng(0).standard_normal((40, 1, 32, 32)).astype(np.float32)
        settings = dict(training=nmi.Training(max_epochs=1, batch_size=16), device='cpu', seed=0, show_progress=False)
        model = nmi.Model(encoder='squeezenet1_1', embedding_dim=4, freeze_encoder=True)
        assert np.isfinite(quietly(nmi.mi, x, x, model=model, **settings).estimate)
        network = critic_of(encoder='squeezenet1_1', n_channels_x=1, n_channels_y=1).encoder
        assert any(type(module).__name__ == 'Fire' for module in network.modules())      # the block of a SqueezeNet


class TestTheCritics:
    @pytest.mark.parametrize('name', CRITICS)
    def test_each_scores_every_pair_of_rows(self, name):
        """The score of a pair does not depend on the other rows of the batch."""
        critic = critic_of(name, use_zero_start=False).eval()
        x, y = rows_for('mlp'), rows_for('mlp') + 1
        scores = critic(x, y)[0]
        assert scores.shape == (12, 12)
        torch.testing.assert_close(critic(x[2:5], y[4:9])[0], scores[2:5, 4:9], atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize('name, settings', [
        *((name, {}) for name in CRITICS), ('hybrid', {'n_layers_head': 0}), ('concat', {'use_variational': True})],
        ids=lambda v: v if isinstance(v, str) else ' '.join(v))
    def test_the_rows_that_run_at_once_change_no_score(self, name, settings):
        """``max_rows_at_once`` limits the memory of a call."""
        x, y = rows_for('mlp', 40), rows_for('mlp', 40) + 1
        whole, parts = (critic_of(name, use_zero_start=False, max_rows_at_once=n, **settings).eval()(x, y)[0]
                        for n in (4000, 7))
        torch.testing.assert_close(whole, parts, atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize('name', CRITICS)
    def test_each_starts_with_equal_scores(self, name):
        """``use_zero_start`` gives every pair the score 0 before the training, so a network starts at 0 bits."""
        assert critic_of(name).eval()(rows_for('mlp'), rows_for('mlp'))[0].abs().max() == 0

    def test_a_shared_encoder_is_one_network_for_both_signals(self):
        shared, own = critic_of(use_shared_encoder=True), critic_of()
        assert shared.encoder_y is shared.encoder and own.encoder_y is not own.encoder

    def test_the_encoder_of_y_has_its_own_settings(self):
        critic = critic_of(encoder='mlp', encoder_y='gru', hidden_dim_y=6)
        assert any(isinstance(m, nn.GRU) and m.hidden_size == 6 for m in critic.encoder_y.modules())

    def test_a_variational_encoder_has_a_cost(self):
        critic = critic_of(use_variational=True)
        assert critic(rows_for('mlp'), rows_for('mlp'))[1].item() > 0

    def test_an_image_or_a_window_of_any_scale_enters_at_unit_scale(self):
        x, y = noisy_copy(n=500)
        plain, scaled = (quietly(nmi.mi, a, y, **FAST).estimate for a in (x, 1e4 * x + 100))
        assert scaled == pytest.approx(plain, abs=0.01)


class TestTheDecoders:
    @pytest.mark.parametrize('name', ENCODERS)
    def test_each_encoder_has_one_that_rebuilds_its_rows(self, name):
        """Each row repeats one number. A decoder that gives the mean of the rows has an error of 1 for each signal."""
        x = np.random.default_rng(0).standard_normal((400, 1, 1)) * np.ones((1, 1, 8))
        x = x[..., None] * np.ones(8) if name in IMAGE_ENCODERS else x
        model = nmi.Model(encoder=name, embedding_dim=8, hidden_dim=16, n_layers=1, use_decoder=True,
                          reconstruction_weight=1.0)
        training = nmi.Training(max_epochs=10, batch_size=32, learning_rate=5e-3)
        r = quietly(nmi.mi, x, x, model=model, training=training, device='cpu', seed=0, show_progress=False)
        assert r.repeats['decoder_recon_loss'][0] < 0.5


class OwnEncoder(BaseEncoder):
    """An encoder of a caller."""

    def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers):
        super().__init__()
        self.layer = nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.layer(x.flatten(1))


class OwnCritic(nmi.models.BaseCritic):
    """A critic of a caller."""

    def __init__(self, input_dim_x, input_dim_y, embedding_dim):
        super().__init__()
        self.x, self.y = nn.Linear(input_dim_x, embedding_dim), nn.Linear(input_dim_y, embedding_dim)

    def forward(self, x, y):
        return self.x(x.flatten(1)) @ self.y(y.flatten(1)).T, torch.tensor(0.0)


class TestTheNetworksOfTheCaller:
    @pytest.mark.parametrize('model', [nmi.Model(custom_encoder=OwnEncoder, embedding_dim=4),
                                       nmi.Model(custom_critic=OwnCritic, embedding_dim=4)], ids=['encoder', 'critic'])
    def test_a_class_is_built_for_each_training(self, model):
        call = {**FAST, 'model': model, 'training': nmi.Training(max_epochs=20, learning_rate=5e-3)}
        r = quietly(nmi.mi, *noisy_copy(n=400, noise=0.3), n_repeats=2, **call)
        assert r.repeats['estimate'].nunique() == 2 and np.isfinite(r.repeats['estimate']).all()

    def test_a_network_that_is_built_already_is_refused(self):
        """Two trainings would train one network."""
        with pytest.raises(TypeError, match='custom_critic'):
            nmi.mi(*noisy_copy(), **{**FAST, 'model': nmi.Model(custom_critic=OwnCritic(2, 2, 4))})


class TestTheSettingsOfTheNetworks:
    # The settings of a call, and the settings that change its network one at a time.
    CHANGES = [
        ({}, dict(embedding_dim=3, hidden_dim=8, n_layers=2, hidden_dim_y=8, n_layers_y=2, encoder='gru',
                  encoder_y='gru', critic='concat', activation='tanh', norm_layer='layer', dropout=0.5, use_bias=False,
                  use_spectral_norm=False, use_input_scaling=False, use_linear_path=False, use_zero_start=False,
                  use_shared_encoder=True, use_variational=True, use_decoder=True)),
        (dict(critic='hybrid'), dict(n_layers_head=2, hidden_dim_head=8, embedding_dim_y=3)),
        (dict(encoder='cnn'), dict(kernel_size=5, pooling_method='mean')),
        (dict(encoder='gru'), dict(use_bidirectional=True)),
        (dict(encoder='transformer'), dict(n_heads=2)),
        (dict(use_variational=True), dict(mi_weight=1.0)),
        (dict(use_decoder=True, reconstruction_weight=1.0), dict(
            reconstruction_weight=9.0, reconstruction_weight_x=9.0, reconstruction_weight_y=9.0,
            decoder_output_activation_x='sigmoid', decoder_output_activation_y='sigmoid'))]

    @staticmethod
    def value(**settings):
        rows = np.random.default_rng(0).standard_normal((200, 2, 6))
        model = nmi.Model(**{**dict(embedding_dim=4, hidden_dim=16, n_layers=1), **settings})
        return quietly(nmi.mi, rows, rows + 1, **{**FAST, 'model': model}).repeats['train_mi_raw'][0]

    @pytest.mark.parametrize('given, changes', CHANGES,
                             ids=['mlp', 'hybrid', 'cnn', 'gru', 'transformer', 'variational', 'decoder'])
    def test_each_changes_the_estimate(self, given, changes):
        plain = self.value(**given)
        assert not [name for name, value in changes.items() if self.value(**{**given, name: value}) == plain]

    def test_the_list_above_has_every_setting(self):
        """The other settings of ``nmi.Model`` have tests of their own above."""
        elsewhere = {'max_rows_at_once', 'warn_first_layer_parameters_above', 'custom_critic', 'custom_encoder',
                     'custom_encoder_y', 'use_pretrained_weights', 'use_pretrained_weights_y', 'freeze_encoder',
                     'freeze_encoder_y'}
        named = {name for _, changes in self.CHANGES for name in changes}
        assert named | elsewhere == {field.name for field in dataclasses.fields(nmi.Model)}


def test_a_setting_that_no_network_of_the_call_reads_gives_a_warning():
    _, texts = with_warnings(nmi.mi, *noisy_copy(n=300), **{**FAST, 'model': nmi.Model(encoder='mlp', kernel_size=5)})
    assert any('kernel_size' in text for text in texts)


class SizesOnly(BaseEncoder):
    """A custom encoder that takes the input size and the width of its embedding."""

    def __init__(self, input_dim, embedding_dim):
        super().__init__()
        self.net = nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.net(x.flatten(1))


class FixedWidth(SizesOnly):
    def __init__(self, input_dim):
        super().__init__(input_dim, 4)


class NeedsADepth(SizesOnly):
    def __init__(self, input_dim, depth):
        super().__init__(input_dim, 4)


def test_a_custom_encoder_receives_the_sizes_that_it_takes():
    x, y = noisy_copy(n=300)

    def call(cls, function=nmi.mi, **settings):
        signals = dict(given=y[::-1].copy()) if function is nmi.conditional_mi else {}
        return with_warnings(function, x, y, **signals, **{**FAST, 'model': nmi.Model(custom_encoder=cls, **settings)})

    for function in (nmi.mi, nmi.conditional_mi):
        result, texts = call(SizesOnly, function, critic='hybrid', embedding_dim=4, hidden_dim=16)
        assert np.isfinite(result.estimate) and not [text for text in texts if 'have no effect' in text]
        assert np.isfinite(call(FixedWidth, function, critic='hybrid', embedding_dim=4)[0].estimate)
    _, texts = call(SizesOnly, critic='separable', hidden_dim=16, n_layers=3)
    assert any('Model(hidden_dim=...) (Model(custom_encoder=SizesOnly) takes no `hidden_dim`)' in t for t in texts)
    assert any('takes no `n_layers`' in text for text in texts)
    with pytest.raises(TypeError, match=r"Model\(custom_encoder=NeedsADepth\) requires 'depth'"):
        call(NeedsADepth)


@pytest.mark.parametrize('encoder', ['mlp', 'gru', 'cnn'])
def test_one_encoder_for_both_sides_needs_one_input_size(encoder):
    x, y = noisy_copy(n=300)
    model = nmi.Model(use_shared_encoder=True, encoder=encoder)
    with pytest.raises(ValueError, match=r'X has 2 channels and Y has 1 channel. Set Model\(use_shared_encoder=False'):
        quietly(nmi.mi, x, y[:, :1], window_size=1 if encoder == 'mlp' else 4, **{**FAST, 'model': model})


def test_spikes_of_two_neurons_reach_the_encoder_as_one_row():
    x, y = (nmi.Spikes(spike_trains(seed=s)) for s in (0, 1))
    settings = {**FAST, 'model': nmi.Model(encoder='deepsets', embedding_dim=4, hidden_dim=16)}
    assert np.isfinite(quietly(nmi.mi, x, y, window_size=0.5, **settings).estimate)
