# tests/test_factory.py
"""The critic that `build_critic` builds from the settings of a call, the bias terms of its encoders and the
DeepSets encoder (neural_mi/models/factory.py).
"""

import pytest
import torch
from neural_mi.models.factory import build_critic
from neural_mi.models.critics import SeparableCritic, ConcatCritic, HybridCritic


# A dummy set of parameters for building models
# Must include all defaults enforced by strict validation
DUMMY_EMBEDDING_PARAMS = {
    'input_dim_x': 10, 'input_dim_y': 10, 'embedding_dim': 4,
    'hidden_dim': 16, 'n_layers': 1, 'n_channels_x': 2, 'n_channels_y': 2,
    'window_size': 5,
    'use_variational': False, 'encoder': 'mlp', 'max_rows_at_once': 512,
    'kernel_size': 3, 'use_bidirectional': False, 'n_heads': 4
}


def test_build_critic_concat():
    critic = build_critic('concat', DUMMY_EMBEDDING_PARAMS)
    assert isinstance(critic, ConcatCritic)


def test_build_critic_separable():
    critic = build_critic('separable', DUMMY_EMBEDDING_PARAMS)
    assert isinstance(critic, SeparableCritic)

def test_build_critic_hybrid():
    critic = build_critic('hybrid', DUMMY_EMBEDDING_PARAMS)
    assert isinstance(critic, HybridCritic)


def test_build_critic_custom_embedding_minimal_signature():
    """A custom embedding class following the minimal BaseEncoder contract
    (input_dim, hidden_dim, embedding_dim, n_layers) must build without receiving
    MLP-specific kwargs (use_spectral_norm/dropout/norm_layer)."""
    import torch.nn as nn
    from neural_mi.models.embeddings import BaseEncoder

    class MinimalCustom(BaseEncoder):
        def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, embedding_dim))

        def forward(self, x):
            return self.net(x.view(x.shape[0], -1))

    critic = build_critic('separable', DUMMY_EMBEDDING_PARAMS,
                          custom_encoder=MinimalCustom)
    assert isinstance(critic, SeparableCritic)
    assert isinstance(critic.encoder, MinimalCustom)


def test_build_critic_custom_embedding_input_style_channels():
    """A custom class declaring input_style='channels' on itself receives
        the raw channel count as input_dim, as any built-in sequence model does;
        build_critic decides this from the class, not from an encoder
        string.
    """
    import torch.nn as nn
    from neural_mi.models.embeddings import BaseEncoder

    class ChannelsStyleCustom(BaseEncoder):
        input_style = 'channels'

        def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers):
            super().__init__()
            self.input_dim = input_dim
            self.net = nn.Linear(input_dim, embedding_dim)

        def forward(self, x):
            return self.net(x.mean(dim=-1))

    critic = build_critic('separable', DUMMY_EMBEDDING_PARAMS,
                          custom_encoder=ChannelsStyleCustom)
    # DUMMY_EMBEDDING_PARAMS: n_channels_x=2 (raw channels), input_dim_x=10
    # (flattened n_channels*window_size) -- input_style='channels' must
    # select the former, not the latter.
    assert critic.encoder.input_dim == 2


def test_build_critic_lru():
    params = {**DUMMY_EMBEDDING_PARAMS, 'encoder': 'lru'}
    critic = build_critic('separable', params)
    assert isinstance(critic, SeparableCritic)
    from neural_mi.models.embeddings import LRUEncoder
    assert isinstance(critic.encoder, LRUEncoder)
    x = torch.randn(3, 2, 5)  # (batch, n_channels_x, window_size)
    out = critic.encoder(x)
    assert out.shape == (3, DUMMY_EMBEDDING_PARAMS['embedding_dim'])


def test_build_critic_branches_a_difference_term_with_the_x_encoder():
    """A term of a difference gets one branch per part of X, of the call's X encoder class: two for the joint
    term's pair, and one otherwise."""
    from neural_mi.models.embeddings import BranchedEncoder, LSTM
    base = {**DUMMY_EMBEDDING_PARAMS, 'encoder': 'lstm', 'difference_term': True}
    pair = build_critic('separable', {**base, 'n_channels_x': (3, 2), 'input_dim_x': (3 * 7, 2 * 4)})
    alone = build_critic('separable', {**base, 'n_channels_x': 2, 'input_dim_x': 2 * 7})
    for critic, n in ((pair, 2), (alone, 1)):
        net = critic.encoder
        assert isinstance(net, BranchedEncoder) and len(net.branches) == n
        assert all(isinstance(b, LSTM) for b in net.branches)
    embedded = pair.encoder((torch.randn(3, 3, 7), torch.randn(3, 2, 4)))
    assert embedded.shape == (3, DUMMY_EMBEDDING_PARAMS['embedding_dim'])


def test_build_critic_unknown_encoder_lists_options():
    with pytest.raises(ValueError, match="lru"):
        build_critic('separable', {**DUMMY_EMBEDDING_PARAMS, 'encoder': 'not_a_real_model'})


# --- bias / zero-preservation -------------------------------------------

def _n_bias(module, prefix=''):
    return sum(1 for k, _ in module.named_parameters()
               if 'bias' in k and k.startswith(prefix))


class TestBias:
    """`use_bias` controls whether embedding layers carry bias terms.

    With none, an all-zero input embeds to exactly zero, so a spike window
    consisting entirely of padding contributes nothing.
    """

    @pytest.mark.parametrize('padding', [None, 0.0])
    def test_default_is_biased_for_every_data_type(self, padding):
        # The network reads no processor. The padding of spike times is all that it reads of a stream.
        params = dict(DUMMY_EMBEDDING_PARAMS, use_bias=None,
                      **({} if padding is None else {'_padding_values': {'x': padding, 'y': padding}}))
        critic = build_critic('separable', params)
        assert _n_bias(critic) > 0

    @pytest.mark.parametrize('explicit', [True, False])
    def test_explicit_value_overrides_the_data_type(self, explicit):
        params = dict(DUMMY_EMBEDDING_PARAMS, use_bias=explicit)
        critic = build_critic('separable', params)
        assert (_n_bias(critic) > 0) is explicit

    @pytest.mark.parametrize('norm_layer', ['none', 'layer', 'batch'])
    @pytest.mark.parametrize('model', ['mlp', 'cnn', 'gru', 'lstm', 'tcn', 'lru', 'deepsets'])
    def test_zero_input_embeds_to_zero(self, model, norm_layer):
        """The property that makes use_bias=False worth having. A norm layer that subtracts a mean would move the
        zeros.

        Every parameter is randomised first, so this cannot pass merely because
        biases initialise to zero.
        """
        params = dict(DUMMY_EMBEDDING_PARAMS, use_bias=False, encoder=model, norm_layer=norm_layer)
        critic = build_critic('separable', params)
        net = critic.encoder
        torch.manual_seed(0)
        with torch.no_grad():
            for prm in net.parameters():
                prm.normal_(0, 0.5)
        net.eval()
        style = getattr(type(net), 'input_style', 'flattened')
        x = (torch.zeros(1, 2, 5) if style == 'channels'
             else torch.zeros(1, DUMMY_EMBEDDING_PARAMS['input_dim_x']))
        assert net(x).abs().max().item() == 0.0

    def test_custom_class_without_bias_still_builds(self):
        """A custom class on the minimal contract must not be handed `use_bias`."""
        import torch.nn as nn
        from neural_mi.models.embeddings import BaseEncoder

        class Minimal(BaseEncoder):
            def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers):
                super().__init__()
                self.net = nn.Linear(input_dim, embedding_dim)

            def forward(self, x):
                return self.net(x.view(x.shape[0], -1))

        params = dict(DUMMY_EMBEDDING_PARAMS, use_bias=False)
        with pytest.warns(UserWarning, match='takes no `use_bias` argument'):
            critic = build_critic('separable', params, custom_encoder=Minimal)
        assert isinstance(critic, SeparableCritic)

    def test_architecture_that_cannot_preserve_zero_warns(self):
        """Transformer adds a positional encoding, so it cannot honour use_bias=False."""
        params = dict(DUMMY_EMBEDDING_PARAMS, use_bias=False, encoder='transformer')
        with pytest.warns(UserWarning, match='adds a term that does not depend on the input'):
            build_critic('separable', params)


class TestDeepSets:
    """`encoder='deepsets'` aggregates over spikes, not slots."""

    def _net(self, **overrides):
        params = dict(DUMMY_EMBEDDING_PARAMS, encoder='deepsets', n_channels_x=3, n_channels_y=3)
        params.update(overrides)
        return build_critic('separable', params).encoder

    def test_builds_and_forwards(self):
        net = self._net()
        out = net(torch.rand(4, 3, 16))
        assert out.shape == (4, DUMMY_EMBEDDING_PARAMS['embedding_dim'])

    def test_is_invariant_to_spike_order(self):
        """A window is a set of times, so permuting the slots must not matter."""
        net = self._net()
        x = torch.rand(2, 3, 16)
        permuted = x[:, :, torch.randperm(16)]
        assert torch.allclose(net(x), net(permuted), atol=1e-5)

    def test_padded_slots_are_masked_out(self):
        """Changing how many slots are padding must not move the embedding,
        because padded slots are excluded by the mask rather than by relying on
        the sentinel being zero."""
        net = self._net()
        with torch.no_grad():
            for p in net.parameters():
                p.normal_(0, 0.5)          # biases non-zero, so masking is doing the work
        net.eval()
        a = torch.zeros(1, 3, 16); a[:, :, :4] = torch.tensor([0.2, 0.4, 0.6, 0.8])
        b = a.clone(); b[:, :, 4:] = 0.0    # identical real spikes, all else padding
        assert torch.allclose(net(a), net(b), atol=1e-6)

    def test_sentinel_comes_from_the_padding_of_the_record(self):
        net = self._net(_padding_values={'x': -1.0, 'y': 0.0})
        assert net.padding_value == -1.0

    def test_sentinel_defaults_to_zero(self):
        assert self._net().padding_value == 0.0

    def test_a_nonzero_sentinel_is_actually_excluded(self):
        """With padding_value=-1.0 the padding is not zero, so only an explicit
        mask can keep it out of the sum."""
        net = self._net(_padding_values={'x': -1.0, 'y': 0.0})
        with torch.no_grad():
            for p in net.parameters():
                p.normal_(0, 0.5)
        net.eval()
        a = torch.full((1, 3, 16), -1.0); a[:, :, :3] = torch.tensor([0.2, 0.5, 0.9])
        b = a.clone()                      # same 3 spikes; the rest is sentinel either way
        b[:, :, 3:] = -1.0
        assert torch.allclose(net(a), net(b), atol=1e-6)
