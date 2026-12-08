# tests/test_decoders.py
"""Tests for build_decoder's dispatch and the CNN1D/CNN2D decoder classes.

Covers that build_decoder correctly reaches CNN1DDecoder for
embedding_model='cnn' and CNN2DDecoder for embedding_model='cnn2d' (matching
the real embedding_model names, not 'cnn1d'), and that use_decoder=True works
end-to-end for both without a shape mismatch in the reconstruction loss.
"""
import warnings

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi import Model, Training
from neural_mi.models.decoders import (
    build_decoder, MLPDecoder, CNN1DDecoder, CNN2DDecoder, TransformerDecoder,
)
from neural_mi.defaults import default_of


def _build(name, **kwargs):
    """build_decoder with the settings a call fills from the schema, as task.py passes them."""
    for key in ('n_layers', 'kernel_size', 'nhead', 'dropout', 'activation'):
        kwargs.setdefault(key, default_of(key))
    kwargs.setdefault('output_activation', default_of('decoder_output_activation_x'))
    return build_decoder(name, **kwargs)


class TestBuildDecoderDispatch:
    """Unit-level: build_decoder's string dispatch, independent of nmi.run()."""

    def test_cnn_key_dispatches_to_cnn1d_decoder(self):
        """'cnn' is the real embedding_model name (see ALLOWED_VALUES); 'cnn1d' is not."""
        d = _build('cnn', embedding_dim=4, hidden_dim=8, n_channels=2, window_size=10, n_layers=2)
        assert isinstance(d, CNN1DDecoder)
        out = d(torch.randn(3, 4))
        assert out.shape == (3, 2, 10)

    def test_cnn2d_dispatches_to_cnn2d_decoder_with_explicit_shape(self):
        d = _build('cnn2d', embedding_dim=4, hidden_dim=8, n_channels=1,
                          window_size=64, n_layers=2, height=8, width=8)
        assert isinstance(d, CNN2DDecoder)
        out = d(torch.randn(3, 4))
        assert out.shape == (3, 1, 8, 8)

    def test_cnn2d_falls_back_to_square_shape_when_height_width_missing(self):
        d = _build('cnn2d', embedding_dim=4, hidden_dim=8, n_channels=1,
                          window_size=16, n_layers=2)
        out = d(torch.randn(3, 4))
        assert out.shape == (3, 1, 4, 4)

    def test_unknown_embedding_model_falls_back_to_mlp_and_says_so(self):
        with pytest.warns(UserWarning, match="No dedicated decoder") as rec:
            d = _build('some_unregistered_model', embedding_dim=4, hidden_dim=8,
                              n_channels=2, window_size=10, n_layers=2)
        assert isinstance(d, MLPDecoder)
        assert "some_unregistered_model" in str(rec[0].message)

    def test_pretrained_backbone_falls_back_to_mlp_and_says_so(self):
        """pretrained_backbone has no dedicated decoder; the swap is a warning, not silent."""
        with pytest.warns(UserWarning, match="No dedicated decoder"):
            d = _build('pretrained_backbone', embedding_dim=4, hidden_dim=8,
                              n_channels=3, window_size=49, n_layers=2)
        assert isinstance(d, MLPDecoder)

    @pytest.mark.parametrize('dropout', [0.0, 0.3])
    def test_the_transformer_decoder_drops_out_at_the_calls_rate(self, dropout):
        """Its layers used PyTorch's own dropout of 0.1 whatever Model(dropout) said."""
        d = _build('transformer', embedding_dim=4, hidden_dim=8, n_channels=2, window_size=10, n_layers=2,
                   nhead=2, dropout=dropout)
        rates = {m.p for m in d.modules() if isinstance(m, torch.nn.Dropout)}
        assert rates == {dropout}

    def test_dedicated_decoders_do_not_fall_back(self, recwarn):
        _build('gru', embedding_dim=4, hidden_dim=8, n_channels=2, window_size=10, n_layers=1)
        assert not [w for w in recwarn if "No dedicated decoder" in str(w.message)]


def test_a_critic_without_an_embedding_of_each_side_refuses_a_decoder():
    """The concat critic scores the pair without embedding either side, so a decoder has nothing to
    rebuild a side from. It used to fail on mismatched shapes."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 3)).astype(np.float32)
    with pytest.raises(ValueError, match="needs the critic's embedding of each side"):
        nmi.run(x, x + rng.standard_normal((200, 3)).astype(np.float32),
                model=Model(critic_type='concat', use_decoder=True, embedding_dim=4, hidden_dim=8),
                training=Training(n_epochs=1, batch_size=32), show_progress=False, seed=0)


class TestUseDecoderEndToEnd:
    """End-to-end: use_decoder=True through nmi.run(), first-batch shapes."""

    def test_cnn_embedding_use_decoder_trains_without_crashing(self):
        rng = np.random.default_rng(0)
        # Pre-processed 3D data: (n_samples, n_channels, window_size).
        x = rng.standard_normal((80, 1, 10)).astype('float32')
        y = rng.standard_normal((80, 1, 10)).astype('float32')
        res = nmi.run(
            x, y, mode='estimate',
            model=Model(embedding_dim=4, hidden_dim=8, n_layers=1,
                       embedding_model='cnn', use_decoder=True),
            training=Training(n_epochs=1, batch_size=16),
            show_progress=False, seed=0,
        )
        assert np.isfinite(res.mi_estimate)

    def test_cnn2d_embedding_use_decoder_trains_without_crashing(self):
        """embedding_model='cnn2d' + use_decoder=True on genuine 4-D (N,C,H,W) data."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((80, 1, 8, 8)).astype('float32')
        y = rng.standard_normal((80, 1, 8, 8)).astype('float32')
        res = nmi.run(
            x, y, mode='estimate',
            model=Model(embedding_dim=4, hidden_dim=8, n_layers=1,
                       embedding_model='cnn2d', use_decoder=True),
            training=Training(n_epochs=1, batch_size=16),
            show_progress=False, seed=0,
        )
        assert np.isfinite(res.mi_estimate)

    def test_cnn2d_embedding_use_decoder_asymmetric_xy_shapes(self):
        """X and Y may have different channel counts / spatial sizes; each gets its own decoder."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((80, 1, 8, 8)).astype('float32')
        y = rng.standard_normal((80, 2, 6, 6)).astype('float32')
        res = nmi.run(
            x, y, mode='estimate',
            model=Model(embedding_dim=4, hidden_dim=8, n_layers=1,
                       embedding_model='cnn2d', use_decoder=True),
            training=Training(n_epochs=1, batch_size=16),
            show_progress=False, seed=0,
        )
        assert np.isfinite(res.mi_estimate)


class TestBottleneckWeighting:
    """The reconstruction term sits inside beta's bracket.

    The objective is ``KL - beta * [MI - lambda_x * rec_x - lambda_y * rec_y]``,
    so beta scales reconstruction and MI together and each lambda is read
    against the MI term. ``decoder_recon_loss`` reports the contribution with
    those coefficients attached, which makes the scaling checkable: freezing
    the weights with ``learning_rate=0.0`` leaves the reported value as exactly
    ``beta * lambda * MSE`` at initialisation.
    """

    @staticmethod
    def _recon(beta=1.0, lam=0.01, variational=True, **model_kw):
        import random
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        rng = np.random.default_rng(0)
        x = rng.normal(size=(256, 2, 8)).astype(np.float32)
        y = rng.normal(size=(256, 2, 8)).astype(np.float32)
        result = nmi.run(
            x, y, mode='estimate',
            model=Model(embedding_model='mlp', hidden_dim=8, embedding_dim=4,
                        n_layers=1, use_decoder=True, decoder_lambda=lam,
                        use_variational=variational, beta=beta, **model_kw),
            training=Training(n_epochs=1, batch_size=128, patience=100,
                              learning_rate=0.0),
            verbose=False, show_progress=False,
        )
        return result.get('decoder_recon_loss')

    def test_beta_scales_the_reconstruction_term(self):
        base = self._recon(beta=1.0)
        assert base > 0
        assert self._recon(beta=4.0) == pytest.approx(4.0 * base, rel=1e-6)

    def test_lambda_scales_the_reconstruction_term(self):
        base = self._recon(lam=0.01)
        assert self._recon(lam=0.02) == pytest.approx(2.0 * base, rel=1e-6)

    def test_beta_is_inert_without_a_variational_encoder(self):
        # With no KL term there is nothing for beta to trade against, so the
        # lambdas carry their own weight and beta drops out entirely. The call
        # says so before it trains.
        inert = r"no effect in this call.*beta \(use_variational=True only\)"
        with pytest.warns(UserWarning, match=inert):
            base = self._recon(beta=1.0, variational=False)
        with pytest.warns(UserWarning, match=inert):
            assert self._recon(beta=4.0, variational=False) == pytest.approx(base, rel=1e-6)

    def test_shared_lambda_reaches_both_axes(self):
        # decoder_lambda_x/y are present as None once defaults are applied, so
        # the shared decoder_lambda has to survive that None on the way through.
        both = self._recon(lam=0.01)
        x_only = self._recon(decoder_lambda_x=0.01, decoder_lambda_y=0.0)
        assert 0.0 < x_only < both


class TestDecoderOfEachSide:
    """Each decoder is built from the settings of its own side, Y falling back to X's as the encoders do."""

    @staticmethod
    def _spy(monkeypatch, **model_kwargs):
        import neural_mi.analysis.task as task
        calls = []
        real = task.build_decoder

        def spy(embedding_model, embedding_dim, hidden_dim, n_channels, window_size, **kw):
            calls.append(dict(embedding_model=embedding_model, hidden_dim=hidden_dim, n_layers=kw['n_layers']))
            return real(embedding_model, embedding_dim, hidden_dim, n_channels, window_size, **kw)

        monkeypatch.setattr(task, 'build_decoder', spy)
        rng = np.random.default_rng(0)
        x = rng.standard_normal((80, 1, 10)).astype('float32')
        y = rng.standard_normal((80, 1, 10)).astype('float32')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            nmi.run(x, y, mode='estimate', model=Model(embedding_dim=4, use_decoder=True, **model_kwargs),
                    training=Training(n_epochs=1, batch_size=16), show_progress=False, seed=0)
        return calls

    def test_y_decoder_follows_the_y_settings(self, monkeypatch):
        calls = self._spy(monkeypatch, embedding_model='mlp', hidden_dim=8, n_layers=1,
                          embedding_model_y='gru', hidden_dim_y=12, n_layers_y=2, shared_encoder=False)
        assert calls[0] == dict(embedding_model='mlp', hidden_dim=8, n_layers=1)
        assert calls[1] == dict(embedding_model='gru', hidden_dim=12, n_layers=2)

    def test_y_decoder_takes_the_x_settings_where_its_own_are_unset(self, monkeypatch):
        calls = self._spy(monkeypatch, embedding_model='gru', hidden_dim=8, n_layers=1)
        assert calls[0] == calls[1] == dict(embedding_model='gru', hidden_dim=8, n_layers=1)

    def test_a_y_depth_of_zero_is_a_value(self, monkeypatch):
        calls = self._spy(monkeypatch, embedding_model='mlp', hidden_dim=8, n_layers=2, n_layers_y=0,
                          shared_encoder=False)
        assert calls[0]['n_layers'] == 2 and calls[1]['n_layers'] == 0

    def test_a_custom_encoder_gets_the_mlp_warning(self):
        from neural_mi.models.embeddings import MLP

        class MyEncoder(MLP):
            pass

        rng = np.random.default_rng(0)
        x = rng.standard_normal((80, 1, 10)).astype('float32')
        with pytest.warns(UserWarning, match="No dedicated decoder exists for embedding_model='custom class MyEncoder'"):
            nmi.run(x, x + 0.1, mode='estimate',
                    model=Model(embedding_dim=4, hidden_dim=8, n_layers=1, custom_embedding_cls=MyEncoder,
                                use_decoder=True),
                    training=Training(n_epochs=1, batch_size=16), show_progress=False, seed=0)

    def test_a_custom_encoder_named_like_a_built_in_still_gets_the_mlp_warning(self):
        from neural_mi.models.embeddings import MLP

        class GRU(MLP):
            pass

        rng = np.random.default_rng(0)
        x = rng.standard_normal((80, 1, 10)).astype('float32')
        with pytest.warns(UserWarning, match="No dedicated decoder exists for embedding_model='custom class GRU'"):
            nmi.run(x, x + 0.1, mode='estimate',
                    model=Model(embedding_dim=4, hidden_dim=8, n_layers=1, custom_embedding_cls=GRU,
                                use_decoder=True),
                    training=Training(n_epochs=1, batch_size=16), show_progress=False, seed=0)


class TestTransformerDecoderHeads:
    """The decoder refuses a width that its heads do not divide, as the transformer encoder does."""

    def test_a_width_that_the_heads_do_not_divide_raises(self):
        with pytest.raises(ValueError, match=r"hidden_dim \(30\) must be divisible by nhead \(4\)\."):
            TransformerDecoder(embedding_dim=8, hidden_dim=30, n_channels=2, window_size=5, nhead=4)

    def test_a_width_that_the_heads_divide_is_kept(self):
        d = TransformerDecoder(embedding_dim=8, hidden_dim=32, n_channels=2, window_size=5, nhead=4)
        assert d.memory_proj.out_features == 32


def test_every_decoder_belongs_to_a_built_in_encoder():
    """DECODERS maps the name of a built-in encoder to its decoder, so each of its keys is a key of ENCODERS."""
    from neural_mi.models.decoders import DECODERS
    from neural_mi.models.embeddings import ENCODERS
    assert set(DECODERS) <= set(ENCODERS)
