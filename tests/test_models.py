"""Tests for the models in neural_mi."""

import warnings

import numpy as np
import torch
import torch.nn as nn
import pytest
import neural_mi as nmi
from neural_mi.models.critics import (
    SeparableCritic,
    ConcatCritic,
    HybridCritic,
)
from neural_mi.models.embeddings import (
    ENCODERS,
    MLP,
    CNN1D,
    VariationalWrapper,
    GRU,
    LSTM,
    TCN,
    Transformer,
    LRUEncoder,
    SameConv1d,
    SameConv2d,
)

# --- Fixtures ---

@pytest.fixture
def x_data():
    """Fixture for sample MLP input data X."""
    return torch.randn(10, 32)

@pytest.fixture
def y_data():
    """Fixture for sample MLP input data Y."""
    return torch.randn(10, 32)

@pytest.fixture
def x_data_cnn():
    """Fixture for sample CNN input data X."""
    return torch.randn(10, 1, 128)

@pytest.fixture
def y_data_cnn():
    """Fixture for sample CNN input data Y."""
    return torch.randn(10, 1, 128)

@pytest.fixture
def mlp_embedding():
    return MLP(input_dim=32, hidden_dim=64, embedding_dim=16, n_layers=2)

@pytest.fixture
def cnn1d_embedding():
    return CNN1D(input_dim=1, hidden_dim=16, embedding_dim=8, n_layers=2, window_size=128)

# --- Embedding Model Tests ---

def test_mlp_embedding(x_data, mlp_embedding):
    """Test the MLP embedding network."""
    output = mlp_embedding(x_data)
    assert isinstance(output, torch.Tensor)
    assert output.shape == (10, 16)

def test_cnn1d_embedding(x_data_cnn, cnn1d_embedding):
    """Test the CNN1D embedding network."""
    output = cnn1d_embedding(x_data_cnn)
    assert isinstance(output, torch.Tensor)
    assert output.shape == (10, 8)


class TestUnifiedActivationHandling:
    """Every network with rectified layers resolves its activation through one
        table (``ACTIVATIONS``): the same set of names, and a clean ValueError
        on an unknown name, with no silent substitution.
    """

    SHARED_ACTIVATIONS = ['relu', 'gelu', 'tanh', 'elu', 'leaky_relu', 'sigmoid', 'silu']

    @pytest.mark.parametrize("activation", SHARED_ACTIVATIONS)
    def test_mlp_accepts_all_shared_activations(self, activation, x_data):
        model = MLP(input_dim=32, hidden_dim=8, embedding_dim=4, n_layers=1, activation=activation)
        out = model(x_data)
        assert out.shape == (10, 4)

    @pytest.mark.parametrize("activation", SHARED_ACTIVATIONS)
    def test_cnn1d_accepts_all_shared_activations(self, activation, x_data_cnn):
        model = CNN1D(input_dim=1, hidden_dim=8, embedding_dim=4, n_layers=1, activation=activation, window_size=128)
        out = model(x_data_cnn)
        assert out.shape == (10, 4)

    @pytest.mark.parametrize("activation", SHARED_ACTIVATIONS)
    def test_cnn2d_accepts_all_shared_activations(self, activation):
        from neural_mi.models.embeddings import CNN2D
        model = CNN2D(input_dim=1, hidden_dim=8, embedding_dim=4, n_layers=1, activation=activation)
        out = model(torch.randn(4, 1, 8, 8))
        assert out.shape == (4, 4)

    def test_mlp_unknown_activation_raises_clean_value_error(self):
        with pytest.raises(ValueError, match=r"nmi.Model\(activation=...\) must be one of"):
            MLP(input_dim=32, hidden_dim=8, embedding_dim=4, n_layers=1, activation='not_a_real_activation')

    def test_cnn1d_unknown_activation_raises_clean_value_error(self):
        """An unknown activation raises a ValueError that lists the supported ones."""
        with pytest.raises(ValueError, match=r"nmi.Model\(activation=...\) must be one of"):
            CNN1D(input_dim=1, hidden_dim=8, embedding_dim=4, n_layers=1, activation='not_a_real_activation',
                  window_size=128)

    def test_cnn2d_unknown_activation_raises_clean_value_error(self):
        from neural_mi.models.embeddings import CNN2D
        with pytest.raises(ValueError, match=r"nmi.Model\(activation=...\) must be one of"):
            CNN2D(input_dim=1, hidden_dim=8, embedding_dim=4, n_layers=1, activation='not_a_real_activation')

    def test_cnn1d_gelu_now_reachable(self, x_data_cnn):
        """'gelu' builds a GELU layer in CNN1D's conv blocks. (CNN1D's final
                projection head has its own fixed ReLU whatever `activation` is; that
                is a separate design choice.)
        """
        model = CNN1D(input_dim=1, hidden_dim=8, embedding_dim=4, n_layers=1, activation='gelu', window_size=128)
        has_gelu_in_conv = any(isinstance(m, nn.GELU) for m in model.conv_layers.modules())
        assert has_gelu_in_conv


# --- VariationalWrapper Tests ---

def test_variational_wrapper_embedding(x_data):
    """VariationalWrapper wrapping MLP returns a tuple (z, kl) with correct shapes."""
    base = MLP(input_dim=32, hidden_dim=64, embedding_dim=16, n_layers=2)
    wrapper = VariationalWrapper(base, embedding_dim=16)
    wrapper.train()
    output = wrapper(x_data)
    assert isinstance(output, tuple), "VariationalWrapper should return a (z, kl) tuple"
    embedding, kl_loss = output
    assert embedding.shape == (10, 16), f"Expected (10, 16), got {embedding.shape}"
    assert kl_loss.shape == (), "KL loss should be a scalar"

def test_variational_wrapper_kl_loss(x_data):
    """KL loss is positive at training time and exactly 0 at eval time."""
    base = MLP(input_dim=32, hidden_dim=64, embedding_dim=16, n_layers=2)
    wrapper = VariationalWrapper(base, embedding_dim=16)
    wrapper.train()
    _, kl_loss_train = wrapper(x_data)
    assert kl_loss_train > 0.0, "KL loss should be positive during training"
    wrapper.eval()
    _, kl_loss_eval = wrapper(x_data)
    assert kl_loss_eval == 0.0, "KL loss should be 0.0 during evaluation"

def test_variational_wrapper_eval_returns_mu(x_data):
    """At eval time the wrapper returns the deterministic mean (no sampling noise)."""
    base = MLP(input_dim=32, hidden_dim=64, embedding_dim=16, n_layers=2)
    wrapper = VariationalWrapper(base, embedding_dim=16)
    wrapper.eval()
    with torch.no_grad():
        z1, _ = wrapper(x_data)
        z2, _ = wrapper(x_data)
    # Deterministic at eval time: two calls produce identical results
    assert torch.allclose(z1, z2), "eval-mode forward should be deterministic"

def test_variational_wrapper_gradients_flow(x_data):
    """Gradients must flow through both the base encoder and the mu/log_var heads."""
    base = MLP(input_dim=32, hidden_dim=64, embedding_dim=16, n_layers=2)
    wrapper = VariationalWrapper(base, embedding_dim=16)
    wrapper.train()
    z, kl = wrapper(x_data)
    loss = z.mean() + kl
    loss.backward()
    # Check that mu_head and log_var_head received gradients
    assert wrapper.mu_head.weight.grad is not None
    assert wrapper.log_var_head.weight.grad is not None
    # Check that base encoder received gradients
    for p in wrapper.base_encoder.parameters():
        if p.requires_grad:
            assert p.grad is not None
            break


# --- VariationalWrapper with all encoder types ---

class TestVariationalWrapperAllEncoders:
    """Ensure VariationalWrapper produces correct (z, kl) for every encoder type."""

    EMBED_DIM = 8
    HIDDEN_DIM = 16

    @pytest.fixture
    def mlp_input(self):
        return torch.randn(10, 32)   # (batch, flat_input)

    @pytest.fixture
    def seq_input(self):
        return torch.randn(10, 4, 20)  # (batch, channels, seq_len)

    def _check_variational_output(self, wrapper, x, embedding_dim):
        wrapper.train()
        z, kl = wrapper(x)
        assert z.shape == (x.shape[0], embedding_dim), \
            f"Expected z shape ({x.shape[0]}, {embedding_dim}), got {z.shape}"
        assert kl.shape == (), "KL loss must be a scalar"
        assert kl > 0.0, "KL loss must be positive during training"
        wrapper.eval()
        z_eval, kl_eval = wrapper(x)
        assert z_eval.shape == (x.shape[0], embedding_dim)
        assert kl_eval == 0.0, "KL must be 0.0 in eval mode"

    def test_mlp_variational(self, mlp_input):
        base = MLP(input_dim=32, hidden_dim=self.HIDDEN_DIM, embedding_dim=self.EMBED_DIM, n_layers=1)
        wrapper = VariationalWrapper(base, embedding_dim=self.EMBED_DIM)
        self._check_variational_output(wrapper, mlp_input, self.EMBED_DIM)

    def test_cnn1d_variational(self, seq_input):
        base = CNN1D(input_dim=4, hidden_dim=self.HIDDEN_DIM, embedding_dim=self.EMBED_DIM, n_layers=2, kernel_size=3,
                     window_size=20)
        wrapper = VariationalWrapper(base, embedding_dim=self.EMBED_DIM)
        self._check_variational_output(wrapper, seq_input, self.EMBED_DIM)

    def test_gru_variational(self, seq_input):
        base = GRU(input_dim=4, hidden_dim=self.HIDDEN_DIM, embedding_dim=self.EMBED_DIM, n_layers=1)
        wrapper = VariationalWrapper(base, embedding_dim=self.EMBED_DIM)
        self._check_variational_output(wrapper, seq_input, self.EMBED_DIM)

    def test_lstm_variational(self, seq_input):
        base = LSTM(input_dim=4, hidden_dim=self.HIDDEN_DIM, embedding_dim=self.EMBED_DIM, n_layers=1)
        wrapper = VariationalWrapper(base, embedding_dim=self.EMBED_DIM)
        self._check_variational_output(wrapper, seq_input, self.EMBED_DIM)

    def test_tcn_variational(self, seq_input):
        base = TCN(input_dim=4, hidden_dim=self.HIDDEN_DIM, embedding_dim=self.EMBED_DIM, n_layers=2, kernel_size=3)
        wrapper = VariationalWrapper(base, embedding_dim=self.EMBED_DIM)
        self._check_variational_output(wrapper, seq_input, self.EMBED_DIM)

    def test_transformer_variational(self, seq_input):
        base = Transformer(input_dim=4, hidden_dim=self.HIDDEN_DIM, embedding_dim=self.EMBED_DIM, n_layers=2, n_heads=4)
        wrapper = VariationalWrapper(base, embedding_dim=self.EMBED_DIM)
        self._check_variational_output(wrapper, seq_input, self.EMBED_DIM)


# --- Critic Model Tests ---

def test_separable_critic(x_data, y_data, mlp_embedding):
    """Test the SeparableCritic returns a tuple (scores, kl_loss=0)."""
    critic = SeparableCritic(encoder=mlp_embedding)
    scores, kl_loss = critic(x_data, y_data)
    assert scores.shape == (10, 10)
    assert kl_loss == 0.0

def test_separable_critic_with_variational_wrapper(x_data, y_data):
    """SeparableCritic wrapping MLP with VariationalWrapper returns positive KL."""
    base = MLP(input_dim=32, hidden_dim=64, embedding_dim=16, n_layers=2)
    wrapped = VariationalWrapper(base, embedding_dim=16)
    critic = SeparableCritic(encoder=wrapped, use_variational=True)
    critic.train()
    scores, kl_loss = critic(x_data, y_data)
    assert scores.shape == (10, 10)
    assert kl_loss > 0.0

def test_hybrid_critic(x_data, y_data, mlp_embedding):
    """Test the HybridCritic returns a tuple (scores, kl_loss=0)."""
    decision_head = MLP(input_dim=32, hidden_dim=16, embedding_dim=1, n_layers=1) # 16 from X + 16 from Y
    critic = HybridCritic(encoder=mlp_embedding, decision_head=decision_head)
    scores, kl_loss = critic(x_data, y_data)
    assert scores.shape == (10, 10)
    assert kl_loss == 0.0

def test_concat_critic(x_data, y_data):
    """Test the ConcatCritic returns a tuple (scores, kl_loss=0)."""
    embedding_net = MLP(input_dim=64, hidden_dim=128, embedding_dim=1, n_layers=2) # 32 from X + 32 from Y
    critic = ConcatCritic(network=embedding_net)
    scores, kl_loss = critic(x_data, y_data)
    assert scores.shape == (10, 10)
    assert kl_loss == 0.0

def test_concat_critic_with_variational_wrapper(x_data, y_data):
    """ConcatCritic wrapping MLP with VariationalWrapper returns positive KL."""
    base = MLP(input_dim=64, hidden_dim=128, embedding_dim=1, n_layers=2)
    wrapped = VariationalWrapper(base, embedding_dim=1)
    critic = ConcatCritic(network=wrapped, use_variational=True)
    critic.train()
    scores, kl_loss = critic(x_data, y_data)
    assert scores.shape == (10, 10)
    assert kl_loss > 0.0

def test_build_critic_makes_the_concat_score_variational():
    """use_variational=True reaches the concat critic, which has no encoders of its own."""
    from neural_mi.models.factory import build_critic
    params = dict(embedding_dim=8, hidden_dim=16, n_layers=1, input_dim_x=4, input_dim_y=4,
                  use_variational=True, encoder='mlp', max_rows_at_once=512)
    critic = build_critic('concat', params)
    assert isinstance(critic.network, VariationalWrapper)
    critic.train()
    _, kl_loss = critic(torch.randn(6, 4), torch.randn(6, 4))
    assert kl_loss > 0.0


def test_concat_with_variational_runs_through_run():
    import numpy as np
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 2))
    result = nmi.mi(x, x + 0.5 * rng.standard_normal((400, 2)),
                    model=nmi.Model(critic='concat', hidden_dim=16, n_layers=1, use_variational=True),
                    training=nmi.Training(max_epochs=2, batch_size=64), split=nmi.Split(split_method='random'),
                    show_progress=False, seed=0, device='cpu')
    assert np.isfinite(result.estimate)


# --- Chunking Equivalency Tests ---

@pytest.mark.parametrize("critic_type", ["Separable", "Hybrid"])
def test_critic_chunking_equivalency(critic_type):
    """Proves that chunked processing yields the EXACT same math as full-batch processing."""
    # Fix seed before EVERYTHING so the test is deterministic regardless of test ordering.
    torch.manual_seed(42)
    x_data = torch.randn(10, 32)
    y_data = torch.randn(10, 32)

    base = MLP(input_dim=32, hidden_dim=64, embedding_dim=16, n_layers=2)
    net_x = VariationalWrapper(base, embedding_dim=16)
    net_x.eval()

    kwargs = {'encoder': net_x, 'use_variational': True}

    if critic_type == "Hybrid":
        decision_head = MLP(input_dim=32, hidden_dim=16, embedding_dim=1, n_layers=1)
        decision_head.eval()
        kwargs['decision_head'] = decision_head
        critic_class = HybridCritic
    else:
        critic_class = SeparableCritic

    # 1. Run without chunking (max_rows_at_once > batch_size). A critic chunks only in evaluation.
    critic_full = critic_class(**kwargs, max_rows_at_once=100).eval()
    scores_full, kl_full = critic_full(x_data, y_data)

    # 2. Run with aggressive chunking (max_rows_at_once < batch_size)
    critic_chunked = critic_class(**kwargs, max_rows_at_once=3).eval()
    scores_chunked, kl_chunked = critic_chunked(x_data, y_data)

    # 3. Assert mathematical equivalence.
    # In eval mode VariationalWrapper returns mu (no sampling), so embeddings are
    # purely deterministic linear ops that are batch-size independent.  The scores
    # (bilinear dot products) should therefore be bit-exact after chunking.
    # We use rtol=1e-4 as a tiny guard against float32 matmul reorder artefacts.
    assert torch.allclose(scores_full, scores_chunked, rtol=1e-4, atol=1e-4), \
        f"{critic_type} chunking altered the score matrix!"
    assert torch.allclose(kl_full, kl_chunked, rtol=1e-4, atol=1e-4), \
        f"{critic_type} chunking altered the variational KL loss!"


def test_a_critic_in_training_embeds_the_whole_batch_at_once():
    """In training an encoder embeds the whole batch at once, whatever max_rows_at_once says. Chunks would normalise
    each chunk of a batch-norm layer by its own statistics."""
    from neural_mi.models.factory import build_critic
    params = dict(encoder='mlp', hidden_dim=16, n_layers=2, embedding_dim=4, norm_layer='batch',
                  input_dim_x=6, input_dim_y=6, n_channels_x=6, n_channels_y=6, use_variational=False,
                  use_shared_encoder=False)
    x = torch.randn(96, 6, 1) * torch.linspace(0.5, 3, 96)[:, None, None]
    y = torch.randn(96, 6, 1)
    embedded = []
    for max_rows_at_once in (512, 16):
        torch.manual_seed(1)
        critic = build_critic('separable', dict(params, max_rows_at_once=max_rows_at_once)).train()
        embedded.append(critic.get_embeddings(x, y)[0])
    assert torch.equal(embedded[0], embedded[1])

# --- Gradient Tests for Critics ---

@pytest.fixture
def critic_and_data(request, x_data, y_data):
    """Fixture to provide different critics and their corresponding data."""
    if request.param == "Separable":
        embedding_net = MLP(input_dim=32, hidden_dim=64, embedding_dim=16, n_layers=2)
        critic = SeparableCritic(encoder=embedding_net)
        return critic, x_data, y_data
    elif request.param == "SeparableVariational":
        base = MLP(input_dim=32, hidden_dim=64, embedding_dim=16, n_layers=2)
        wrapped = VariationalWrapper(base, embedding_dim=16)
        critic = SeparableCritic(encoder=wrapped, use_variational=True)
        return critic, x_data, y_data
    elif request.param == "Hybrid":
        embedding_net = MLP(input_dim=32, hidden_dim=64, embedding_dim=16, n_layers=2)
        decision_head = MLP(input_dim=32, hidden_dim=16, embedding_dim=1, n_layers=1)
        critic = HybridCritic(encoder=embedding_net, decision_head=decision_head)
        return critic, x_data, y_data
    elif request.param == "Concat":
        embedding_net = MLP(input_dim=64, hidden_dim=128, embedding_dim=1, n_layers=2)
        critic = ConcatCritic(network=embedding_net)
        return critic, x_data, y_data
    raise ValueError(f"No critic is named {request.param!r}.")

@pytest.mark.parametrize(
    "critic_and_data",
    ["Separable", "Hybrid", "Concat", "SeparableVariational"],
    indirect=True
)
def test_critic_gradients(critic_and_data):
    """Test that gradients are computed for all critic parameters."""
    critic, x, y = critic_and_data

    critic.train()
    # A closed linear path passes no gradient to its map until its gate opens, so the test opens it.
    for module in critic.modules():
        if isinstance(module, MLP) and module.path is not None:
            module.path_scale.data.fill_(1.0)

    scores, kl_loss = critic(x, y)
    loss = scores.mean() + kl_loss

    loss.backward()

    for param in critic.parameters():
        assert param.grad is not None
        assert torch.sum(torch.abs(param.grad)) > 0

def test_critic_get_embeddings(x_data, y_data):
    """Test that critics can expose their embeddings for spectral analysis."""
    # Test Separable
    net_x = MLP(input_dim=32, hidden_dim=64, embedding_dim=16, n_layers=1)
    critic_sep = SeparableCritic(encoder=net_x, max_rows_at_once=5)
    zx, zy = critic_sep.get_embeddings(x_data, y_data)
    assert zx.shape == (10, 16)
    assert zy.shape == (10, 16)

    # Test Hybrid
    decision_head = MLP(input_dim=32, hidden_dim=16, embedding_dim=1, n_layers=1)
    critic_hybrid = HybridCritic(encoder=net_x, decision_head=decision_head, max_rows_at_once=5)
    zx_h, zy_h = critic_hybrid.get_embeddings(x_data, y_data)
    assert zx_h.shape == (10, 16)
    assert zy_h.shape == (10, 16)


# --- Sequential Embedding Model Tests ---


torchvision_available = pytest.mark.skipif(
    not __import__('importlib').util.find_spec('torchvision'),
    reason="torchvision not installed",
)


class TestTorchvisionEncoder:
    """Tests for TorchvisionEncoder (a network of torchvision with an MLP head) and FrozenEncoder."""

    @staticmethod
    def _encoder(n_layers=1):
        from neural_mi.models.embeddings import TorchvisionEncoder
        return TorchvisionEncoder(input_dim=3, hidden_dim=16, embedding_dim=8, n_layers=n_layers, network='resnet18')

    @torchvision_available
    def test_output_shape(self):
        model = self._encoder(n_layers=2)
        x = torch.randn(4, 3, 64, 64)
        with pytest.warns(UserWarning, match="resizes them to 224x224") as caught:
            out = model(x)
        assert out.shape == (4, 8)
        # Raised in forward, which torch calls, and still named at this line.
        assert caught[0].filename == __file__

    @torchvision_available
    def test_the_network_trains_unless_frozen(self):
        from neural_mi.models.embeddings import FrozenEncoder
        model = self._encoder()
        assert all(p.requires_grad for p in model.backbone.parameters())
        frozen = FrozenEncoder(model, embedding_dim=8, hidden_dim=16, n_layers=1)
        assert not any(p.requires_grad for p in model.backbone.parameters())
        assert all(p.requires_grad for p in model.head.parameters())
        assert frozen.head is None

    @torchvision_available
    def test_head_trainable_grads_flow(self):
        model = self._encoder()
        x = torch.randn(4, 3, 64, 64)
        with pytest.warns(UserWarning, match="resizes them to 224x224"):
            out = model(x)
        out.sum().backward()
        # MLP head parameters should have gradients
        for p in model.head.parameters():
            assert p.grad is not None

    @torchvision_available
    def test_no_nan_inf(self):
        model = self._encoder()
        x = torch.randn(4, 3, 64, 64)
        with pytest.warns(UserWarning, match="resizes them to 224x224"):
            out = model(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()


class TestSequentialEmbeddings:
    """Tests for RNN, TCN, and Transformer embedding architectures."""

    @pytest.fixture
    def seq_input(self):
        # (batch, channels, seq_len)
        return torch.randn(32, 5, 100)

    def test_gru(self, seq_input):
        model = GRU(input_dim=5, hidden_dim=16, embedding_dim=8, n_layers=1)
        out = model(seq_input)
        assert out.shape == (32, 8)

        model_bi = GRU(input_dim=5, hidden_dim=16, embedding_dim=8, n_layers=1, use_bidirectional=True)
        out_bi = model_bi(seq_input)
        assert out_bi.shape == (32, 8)

    def test_lstm(self, seq_input):
        model = LSTM(input_dim=5, hidden_dim=16, embedding_dim=8, n_layers=1)
        out = model(seq_input)
        assert out.shape == (32, 8)

        model_bi = LSTM(input_dim=5, hidden_dim=16, embedding_dim=8, n_layers=1, use_bidirectional=True)
        out_bi = model_bi(seq_input)
        assert out_bi.shape == (32, 8)

    def test_tcn(self, seq_input):
        model = TCN(input_dim=5, hidden_dim=16, embedding_dim=8, n_layers=2, kernel_size=3)
        out = model(seq_input)
        assert out.shape == (32, 8)

    def test_transformer(self, seq_input):
        model = Transformer(input_dim=5, hidden_dim=16, embedding_dim=8, n_layers=2, n_heads=4)
        out = model(seq_input)
        assert out.shape == (32, 8)

    def test_lru(self, seq_input):
        model = LRUEncoder(input_dim=5, hidden_dim=16, embedding_dim=8, n_layers=2, dropout=0.1)
        out = model(seq_input)
        assert out.shape == (32, 8)

    def test_lru_gradients_flow(self, seq_input):
        model = LRUEncoder(input_dim=5, hidden_dim=16, embedding_dim=8, n_layers=1)
        out = model(seq_input)
        out.sum().backward()
        assert all(p.grad is not None for p in model.parameters())


class TestCustomEmbeddingUsesTheConfigSpelling:
    """A custom class takes `embedding_dim`, the same name the caller writes
        in `Model(embedding_dim=...)`, so a class declaring that name is
        constructible through `custom_encoder`.
    """

    def test_a_custom_class_builds_with_the_documented_name(self):
        import neural_mi as nmi
        import torch.nn as nn
        from neural_mi.models import BaseEncoder

        class Custom(BaseEncoder):
            def __init__(self, input_dim, hidden_dim=64, embedding_dim=32, n_layers=2):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                         nn.Linear(hidden_dim, embedding_dim))

            def forward(self, x):
                return self.net(x.reshape(x.shape[0], -1))

        x, y, _ = nmi.generators.generate_correlated_gaussians(
            n_samples=2000, n_channels=4, mi=2.0, seed=0)
        result = nmi.mi(
            x, y, model=nmi.Model(custom_encoder=Custom, embedding_dim=16, hidden_dim=64),
            training=nmi.Training(max_epochs=30, batch_size=128), split=nmi.Split(split_method='random'),
            show_progress=False, seed=0, n_workers=1)
        assert abs(result.estimate - 2.0) < 0.5

    def test_the_built_ins_take_the_same_name(self):
        import inspect
        from neural_mi.models.embeddings import CNN1D, GRU, TCN
        for cls in (CNN1D, GRU, TCN):
            params = inspect.signature(cls.__init__).parameters
            assert 'embedding_dim' in params, cls.__name__
            assert 'embed' + '_dim' not in params, cls.__name__


class TestPerSideEncoders:
    """X and Y can carry different encoders, and Y follows X when unset.

    Spikes on one side and a continuous behavioural variable on the other can
    each need an architecture of their own.
    """

    @staticmethod
    def _pair():
        rng = np.random.default_rng(0)
        latent = rng.standard_normal((500, 2))
        x = (latent @ rng.standard_normal((2, 6))
             + 0.4 * rng.standard_normal((500, 6))).astype(np.float32)
        y = (latent @ rng.standard_normal((2, 3))
             + 0.4 * rng.standard_normal((500, 3))).astype(np.float32)
        return x, y

    def _go(self, model):
        from neural_mi import Training
        x, y = self._pair()
        return nmi.mi(x, y, window_size=10, step_size=10, model=model, training=Training(max_epochs=2), n_workers=1,
                      show_progress=False)

    def test_the_two_sides_take_different_architectures(self):
        from neural_mi import Model
        r = self._go(Model(encoder='gru', encoder_y='mlp',
                           embedding_dim=8, hidden_dim=16, n_layers=1))
        assert np.isfinite(r.estimate)

    def test_each_side_takes_its_own_width_and_depth(self):
        from neural_mi import Model
        r = self._go(Model(encoder='gru', encoder_y='mlp',
                           embedding_dim=8, hidden_dim=16, hidden_dim_y=32,
                           n_layers=1, n_layers_y=2))
        assert np.isfinite(r.estimate)

    def test_naming_a_builtin_for_y_drops_x_custom_class_on_that_side(self):
        """The two settings are alternatives, so the explicit one wins."""
        from neural_mi.models.factory import build_critic
        from neural_mi.models.embeddings import BaseEncoder
        import torch.nn as nn

        class Marker(BaseEncoder):
            def __init__(self, input_dim, hidden_dim=8, embedding_dim=4, n_layers=1, **kw):
                super().__init__()
                self.net = nn.Linear(input_dim, embedding_dim)
            def forward(self, x):
                return self.net(x.flatten(start_dim=1))

        params = dict(use_variational=False, encoder='mlp', hidden_dim=8,
                      n_layers=1, embedding_dim=4, max_rows_at_once=64,
                      input_dim_x=12, input_dim_y=6, n_channels_x=6, n_channels_y=3,
                      custom_encoder=Marker, encoder_y='mlp')
        critic = build_critic('separable', params, Marker)
        assert isinstance(critic.encoder, Marker)
        assert not isinstance(critic.encoder_y, Marker)

    def test_embedding_dim_y_needs_hybrid(self):
        from neural_mi import Model
        with pytest.raises(ValueError, match="critic='separable'"):
            self._go(Model(encoder='mlp', embedding_dim=8, embedding_dim_y=4,
                           hidden_dim=16, n_layers=1))
        r = self._go(Model(encoder='mlp', embedding_dim=8, embedding_dim_y=4,
                           hidden_dim=16, n_layers=1, critic='hybrid'))
        assert np.isfinite(r.estimate)

    def test_one_encoder_cannot_also_be_a_second_one(self):
        from neural_mi import Model
        base = dict(encoder='mlp', encoder_y='cnn', embedding_dim=8, hidden_dim=16, n_layers=1)
        with pytest.raises(ValueError, match="cannot also be a second"):
            self._go(Model(**base, use_shared_encoder=True))

    def test_a_y_encoder_under_the_concat_critic_is_ignored_with_a_warning(self):
        """The concat critic builds no encoder, so Y's own encoder settings have no effect, which the
        settings warning says as it says it of X's. The call runs."""
        from neural_mi import Model
        base = dict(encoder='mlp', encoder_y='cnn', embedding_dim=8, hidden_dim=16, n_layers=1)
        with pytest.warns(UserWarning, match="encoder_y.*builds no encoder"):
            r = self._go(Model(**base, critic='concat'))
        assert np.isfinite(r.estimate)


class TestZeroLayers:
    """n_layers=0 is a linear MLP; encoders that cannot have zero layers refuse it."""

    def test_mlp_with_zero_layers_is_linear(self):
        net = MLP(input_dim=12, hidden_dim=64, embedding_dim=4, n_layers=0)
        assert len(net.network) == 0
        assert sum(p.numel() for p in net.parameters()) == 12 * 4 + 4
        x = torch.randn(5, 3, 4)
        assert torch.allclose(net(x), net.output_layer(x.reshape(5, -1)))

    @pytest.mark.parametrize('model', ['cnn', 'gru', 'transformer'])
    def test_other_encoders_refuse_zero_layers(self, model):
        x = np.random.default_rng(0).standard_normal((300, 2, 4)).astype('float32')   # windows, as rows
        with pytest.raises(ValueError, match='n_layers=0'):
            nmi.mi(x, x, model=nmi.Model(encoder=model, n_layers=0), training=nmi.Training(max_epochs=1),
                   show_progress=False, verbose=False)

    def test_zero_layers_reaches_the_mlp_through_run(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((400, 3))
        result = nmi.mi(x, x + rng.standard_normal((400, 3)), model=nmi.Model(n_layers=0),
                        training=nmi.Training(max_epochs=2), seed=0, show_progress=False, verbose=False)
        assert np.isfinite(result.estimate)


class TestWindowPositions:
    """The CNN reads every position of its window by default; build_critic passes the window length to
    classes that name window_size, and dropout and use_spectral_norm to custom classes that name them."""

    def _pair(self):
        """Two windows holding the same pattern at different positions, away from the edges."""
        a, b = torch.zeros(1, 1, 24), torch.zeros(1, 1, 24)
        a[0, 0, 8:11] = torch.tensor([1.0, -2.0, 1.0])
        b[0, 0, 13:16] = torch.tensor([1.0, -2.0, 1.0])
        return a, b

    def test_flatten_keeps_where_a_pattern_is_and_mean_does_not(self):
        torch.manual_seed(0)
        a, b = self._pair()
        flat = CNN1D(1, 8, 4, 1, kernel_size=3, window_size=24).eval()
        mean = CNN1D(1, 8, 4, 1, kernel_size=3, pooling_method='mean').eval()
        assert not torch.allclose(flat(a), flat(b))
        assert torch.allclose(mean(a), mean(b), atol=1e-6)

    def test_flatten_needs_the_window_length(self):
        with pytest.raises(ValueError, match='needs the length of the window'):
            CNN1D(1, 8, 4, 1)
        with pytest.raises(ValueError, match=r"nmi.Model\(pooling_method=...\) must be one of 'flatten' or 'mean'. It is "
                                             r"'max'."):
            CNN1D(1, 8, 4, 1, window_size=10, pooling_method='max')

    def _seen(self, monkeypatch, cls):
        seen = {}
        build = cls.__init__

        def spy(self, *args, **kwargs):
            seen.setdefault('kwargs', kwargs)
            build(self, *args, **kwargs)

        monkeypatch.setattr(cls, '__init__', spy)
        spy.__signature__ = __import__('inspect').signature(build)
        return seen

    def test_run_builds_the_cnn_with_its_window_and_pooling(self, monkeypatch):
        seen = self._seen(monkeypatch, CNN1D)
        x = np.random.default_rng(0).standard_normal((200, 2, 12)).astype('float32')
        nmi.mi(x, x, model=nmi.Model(encoder='cnn', hidden_dim=8, embedding_dim=4, n_layers=1),
               training=nmi.Training(max_epochs=1), seed=0, show_progress=False, verbose=False)
        assert seen['kwargs']['window_size'] == 12 and seen['kwargs']['pooling_method'] == 'flatten'

    def test_custom_class_gets_what_it_names(self):
        seen = {}

        class Recorder(MLP):
            def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers, window_size=None,
                         dropout=0.0, use_spectral_norm=True):
                seen.setdefault('kwargs', dict(window_size=window_size, dropout=dropout,
                                               use_spectral_norm=use_spectral_norm))
                super().__init__(input_dim, hidden_dim, embedding_dim, n_layers, dropout=dropout,
                                 use_spectral_norm=use_spectral_norm)

        x = np.random.default_rng(0).standard_normal((200, 3, 5)).astype('float32')
        nmi.mi(x, x,
               model=nmi.Model(custom_encoder=Recorder, hidden_dim=8, embedding_dim=4,
                                      dropout=0.3, use_spectral_norm=False),
               training=nmi.Training(max_epochs=1), seed=0, show_progress=False, verbose=False)
        assert seen['kwargs'] == dict(window_size=5, dropout=0.3, use_spectral_norm=False)

    def test_branches_give_each_cnn_its_own_window(self):
        from neural_mi.models.embeddings import BranchedEncoder
        net = BranchedEncoder((2, 3), 8, 4, 1, branch_cls=CNN1D, window_size=(5, 7))
        assert net.branches[0].final_layers[1].in_features == 8 * 5
        assert net.branches[1].final_layers[1].in_features == 8 * 7
        assert net((torch.randn(4, 2, 5), torch.randn(4, 3, 7))).shape == (4, 4)


def test_gru_and_lstm_are_one_recurrent_encoder_with_the_names_of_their_cell():
    """GRU and LSTM are the two registered names of one recurrent encoder. Their parameters keep the name of the
    cell, so a saved network loads as before."""
    from neural_mi.models.embeddings import GRU, LSTM, _Recurrent
    gru, lstm = GRU(2, 8, 4, 1), LSTM(2, 8, 4, 1, use_bidirectional=True)
    assert isinstance(gru, _Recurrent) and isinstance(lstm, _Recurrent)
    assert next(iter(gru.state_dict())).startswith('gru.') and next(iter(lstm.state_dict())).startswith('lstm.')
    x = torch.randn(5, 2, 10)
    assert gru(x).shape == lstm(x).shape == (5, 4)


@pytest.mark.parametrize('name', sorted(ENCODERS))
def test_a_built_in_encoder_refuses_a_mistyped_setting(name):
    """A built-in encoder takes its settings by name and refuses any other, so a mistyped setting does not pass
    unnoticed."""
    with pytest.raises(TypeError, match='hiden_dim'):
        ENCODERS[name](2, 8, 4, 1, hiden_dim=16)


def test_a_tcn_with_a_kernel_of_one_sample_runs():
    """A kernel of one sample pads nothing, so a layer has nothing to remove after its convolution."""
    torch.manual_seed(0)
    encoder = TCN(input_dim=2, hidden_dim=8, embedding_dim=4, n_layers=2, kernel_size=1)
    out = encoder(torch.randn(5, 2, 10))
    assert out.shape == (5, 4) and torch.isfinite(out).all()
    assert TCN(input_dim=2, hidden_dim=8, embedding_dim=4, n_layers=2, kernel_size=3)(torch.randn(5, 2, 10)).shape == (5, 4)


@pytest.mark.parametrize('hidden_dim, n_heads', [(15, 3), (9, 3), (5, 1), (5, 5), (1, 1), (16, 4)])
def test_the_transformer_takes_an_odd_width(hidden_dim, n_heads):
    """The table of positions has one sine or one cosine for each unit of the width. An odd width has one cosine
    fewer than sines."""
    import math
    torch.manual_seed(0)
    encoder = Transformer(input_dim=2, hidden_dim=hidden_dim, embedding_dim=4, n_layers=1, n_heads=n_heads)
    out = encoder(torch.randn(3, 2, 7))
    assert out.shape == (3, 4) and torch.isfinite(out).all()
    table = Transformer.PositionalEncoding(hidden_dim)._table(6)
    position = torch.arange(6).unsqueeze(1)
    rate = torch.exp(torch.arange(0, hidden_dim, 2) * (-math.log(10000.0) / hidden_dim))
    assert table.shape == (6, 1, hidden_dim)
    assert torch.allclose(table[:, 0, 0::2], torch.sin(position * rate))
    assert torch.allclose(table[:, 0, 1::2], torch.cos(position * rate[:hidden_dim // 2]))


def test_the_lru_drops_every_unit_at_a_dropout_of_one():
    """Model(dropout=1.0) drops every unit, as nn.Dropout(1.0) drops it in the other encoders. The mask of the
    dropout divides by the share of the units that it keeps, so it is not built for a share of zero."""
    from neural_mi.models.embeddings import LockedDropout
    torch.manual_seed(0)
    x = torch.randn(4, 6, 3)
    assert torch.equal(LockedDropout(1.0).train()(x), torch.zeros_like(x))
    assert torch.equal(LockedDropout(1.0).train()(x), nn.Dropout(1.0).train()(x))
    assert torch.equal(LockedDropout(1.0).eval()(x), x)
    encoder = LRUEncoder(input_dim=2, hidden_dim=8, embedding_dim=4, n_layers=1, dropout=1.0).train()
    out = encoder(torch.randn(5, 2, 10))
    assert out.shape == (5, 4) and torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())


def test_the_transformer_encodes_a_window_of_any_length():
    """The encoder builds its table of positions for the window that it receives, 6000 samples here. The table
    follows from the width of the model, so it is no part of the saved state."""
    torch.manual_seed(0)
    encoder = Transformer(input_dim=2, hidden_dim=16, embedding_dim=8, n_layers=1, n_heads=4)
    out = encoder(torch.randn(2, 2, 6000))
    assert out.shape == (2, 8) and torch.isfinite(out).all()
    assert encoder(torch.randn(2, 2, 8)).shape == (2, 8)
    assert not [key for key in encoder.state_dict() if key.endswith('.pe')]


@pytest.mark.parametrize('encoder', ['gru', 'lstm'])
def test_a_recurrent_encoder_reads_rows_without_a_window_as_a_single_step(encoder):
    """The numbers of the rows (samples, channels) are those of the windows (samples, channels, 1), for X, for Y, for
    a third signal, for the pairs of channels and for the halves of dimensionality()."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3)).astype(np.float32)
    y = (x + rng.normal(size=(200, 3))).astype(np.float32)
    small = dict(model=nmi.Model(encoder=encoder, hidden_dim=8, n_layers=1, embedding_dim=4),
                 training=nmi.Training(max_epochs=2, batch_size=64), seed=0, show_progress=False)
    of_y = dict(small, model=nmi.Model(encoder_y=encoder, hidden_dim=8, n_layers=1, embedding_dim=4))
    halves = dict(model=nmi.Model(encoder=encoder, hidden_dim=8, n_layers=1), training=small['training'], seed=0,
                  show_progress=False, embedding_dims=[1], n_channel_splits=1)
    calls = (lambda a, b: nmi.mi(a, b, **small), lambda a, b: nmi.mi(a, b, **of_y),
             lambda a, b: nmi.conditional_mi(a, b, given=a[::-1].copy(), **small),
             lambda a, b: nmi.mi(a, b, pairwise=True, **small), lambda a, b: nmi.dimensionality(a, **halves))
    for call in calls:
        rows, windows = call(x, y), call(x[:, :, None], y[:, :, None])
        assert rows.dataframe.astype(str).equals(windows.dataframe.astype(str))


class TestSamePadding:
    """The convolutions of the CNN encoders and of their decoders keep the length of the window for every size of the
    kernel."""

    @pytest.mark.parametrize('kernel_size, sums', [(3, [3, 6, 9, 12, 15, 18, 21, 15]),
                                                   (4, [6, 10, 14, 18, 22, 26, 21, 15])])
    def test_the_places_that_a_kernel_reads(self, kernel_size, sums):
        """With weights of ones the output at t is the sum of the inputs around t: from t - 1 to t + 1 for 3 samples
        and from t - 1 to t + 2 for 4, with zeros outside the window."""
        conv = SameConv1d(1, 1, kernel_size, bias=False)
        nn.init.ones_(conv.weight)
        assert conv(torch.arange(1.0, 9.0).view(1, 1, 8)).flatten().tolist() == sums

    @pytest.mark.parametrize('kernel_size', [1, 2, 3, 4, 8])
    @pytest.mark.parametrize('conv, torch_conv, shape', [(SameConv1d, nn.Conv1d, (3, 2, 5)),
                                                         (SameConv2d, nn.Conv2d, (3, 2, 5, 3))])
    def test_the_padding_is_that_of_torch(self, conv, torch_conv, shape, kernel_size):
        """For an odd kernel the weights that a seed draws and the output are those of torch to the last bit. An even
        kernel gives no warning, and torch warns about its own padding='same'."""
        torch.manual_seed(0)
        ours = conv(2, 3, kernel_size)
        torch.manual_seed(0)
        theirs = torch_conv(2, 3, kernel_size, padding='same')
        x = torch.randn(shape)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out = ours(x)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            expected = theirs(x)
        assert [k for k in ours.state_dict()] == [k for k in theirs.state_dict()]
        assert all(torch.equal(a, b) for a, b in zip(ours.state_dict().values(), theirs.state_dict().values()))
        if kernel_size % 2:
            assert torch.equal(out, expected)
        else:
            assert torch.allclose(out, expected, atol=1e-6)

    @pytest.mark.parametrize('pooling_method', ['flatten', 'mean'])
    @pytest.mark.parametrize('kernel_size', [2, 4, 8])
    def test_an_even_kernel_keeps_the_length_of_the_window(self, kernel_size, pooling_method):
        """Also a kernel that is longer than the window."""
        for window in (1, 3, 8):
            encoder = CNN1D(2, [8, 6], 4, 2, kernel_size=kernel_size, window_size=window, norm_layer='batch',
                            pooling_method=pooling_method)
            x = torch.randn(5, 2, window)
            assert encoder.conv_layers(x).shape == (5, 6, window)
            assert encoder(x).shape == (5, 4)

    @pytest.mark.parametrize('use_decoder', [False, True])
    def test_a_call_with_an_even_kernel_runs(self, use_decoder):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(600, 2)).astype(np.float32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.mi(x, x + rng.normal(size=x.shape).astype(np.float32), window_size=8,
                            model=nmi.Model(encoder='cnn', kernel_size=4, hidden_dim=8, use_decoder=use_decoder),
                            training=nmi.Training(max_epochs=2), seed=0, show_progress=False)
        assert np.isfinite(result.estimate)
        assert not [w for w in caught if "padding='same'" in str(w.message)]
