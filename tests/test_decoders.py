# tests/test_decoders.py
"""The decoders, the function that builds the decoder of each encoder and the weight of the reconstruction.

Every built-in encoder with a decoder of its own gets that decoder, and each decoder learns to rebuild the rows of a
call. A call with an encoder without one gets the MLP decoder and a warning. The reconstruction term has the weights
of the call. A weight of 1 or more gives a warning.
"""
import warnings

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi import Model, Training
from neural_mi.models.decoders import (
    DECODERS, build_decoder, MLPDecoder, CNN1DDecoder, CNN2DDecoder, TransformerDecoder,
)
from neural_mi.defaults import default_of


def _build(name, **kwargs):
    """build_decoder with the settings a call fills from the schema, as task.py passes them."""
    for key in ('n_layers', 'kernel_size', 'n_heads', 'dropout', 'activation'):
        kwargs.setdefault(key, default_of(key))
    kwargs.setdefault('output_activation', default_of('decoder_output_activation_x'))
    return build_decoder(name, **kwargs)


class TestBuildDecoderDispatch:
    """Unit-level: build_decoder's string dispatch, independent of nmi.mi()."""

    def test_cnn_key_dispatches_to_cnn1d_decoder(self):
        """'cnn' is the real encoder name (see ALLOWED_VALUES); 'cnn1d' is not."""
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

    @pytest.mark.parametrize('encoder, sizes, shape', [
        ('cnn', dict(window_size=3), (3, 2, 3)), ('cnn2d', dict(window_size=12, height=3, width=4), (3, 2, 3, 4))])
    def test_an_even_kernel_has_its_own_size_in_a_convolutional_decoder(self, encoder, sizes, shape):
        d = _build(encoder, embedding_dim=4, hidden_dim=8, n_channels=2, n_layers=2, kernel_size=4, **sizes)
        assert {k for layer in d.conv_layers[::2] for k in layer.kernel_size} == {4}
        assert d(torch.randn(3, 4)).shape == shape

    def test_unknown_encoder_falls_back_to_mlp_and_says_so(self):
        with pytest.warns(UserWarning, match="has no decoder of its own") as rec:
            d = _build('some_unregistered_model', embedding_dim=4, hidden_dim=8,
                              n_channels=2, window_size=10, n_layers=2)
        assert isinstance(d, MLPDecoder)
        assert "some_unregistered_model" in str(rec[0].message)

    def test_a_network_of_torchvision_falls_back_to_mlp_and_says_so(self):
        """A network of torchvision has no dedicated decoder. The swap is a warning and is not silent."""
        with pytest.warns(UserWarning, match="has no decoder of its own"):
            d = _build('resnet18', embedding_dim=4, hidden_dim=8,
                              n_channels=3, window_size=49, n_layers=2)
        assert isinstance(d, MLPDecoder)

    @pytest.mark.parametrize('dropout', [0.0, 0.3])
    def test_the_transformer_decoder_drops_out_at_the_calls_rate(self, dropout):
        """Its layers used PyTorch's own dropout of 0.1 whatever Model(dropout) said."""
        d = _build('transformer', embedding_dim=4, hidden_dim=8, n_channels=2, window_size=10, n_layers=2,
                   n_heads=2, dropout=dropout)
        rates = {m.p for m in d.modules() if isinstance(m, torch.nn.Dropout)}
        assert rates == {dropout}

    @pytest.mark.parametrize('name', DECODERS)
    def test_dedicated_decoders_do_not_fall_back(self, name, recwarn):
        decoder = _build(name, embedding_dim=4, hidden_dim=8, n_channels=2, window_size=16, n_layers=1, height=4,
                         width=4)
        assert type(decoder) is DECODERS[name]
        assert not [w for w in recwarn if "has no decoder of its own" in str(w.message)]


@pytest.mark.filterwarnings('ignore')
@pytest.mark.parametrize('name', DECODERS)
def test_each_decoder_learns_to_rebuild_the_rows(name):
    """X is two sine waves with a little noise, and Y is X one sample earlier. The library standardises the rows, so
    a decoder that gives their mean has an error near 1. The embedding has 8 numbers for the 16 or 32 of a row."""
    time, rng = np.arange(400), np.random.default_rng(0)
    waves = np.sin(time[:, None] / np.array([9.0, 14.0])) + 0.1 * rng.standard_normal((400, 2))
    width, shape = (16, (-1, 2, 4, 4)) if name == 'cnn2d' else (8, (-1, 2, 8))
    x, y = (np.lib.stride_tricks.sliding_window_view(signal, width, axis=0).reshape(shape)
            for signal in (waves, np.roll(waves, 1, axis=0) + 0.1 * rng.standard_normal((400, 2))))

    def error(learning_rate):
        return nmi.mi(x, y, model=Model(encoder=name, use_decoder=True, reconstruction_weight=1.0, hidden_dim=16,
                                        embedding_dim=8, n_layers=1, n_heads=2),
                      training=Training(max_epochs=10, patience=10, learning_rate=learning_rate, batch_size=32),
                      device='cpu', seed=0, show_progress=False).get('decoder_recon_loss')
    assert error(0.0) > 0.9
    assert error(5e-3) < 0.3


def test_a_linear_encoder_beside_a_decoder_leaves_the_activation_to_the_decoder():
    """An encoder without a hidden layer has no activation, but its decoder has one. The call reads
    Model(activation=...) there, so no warning calls it ignored and a grid can vary it."""
    x = np.random.default_rng(0).standard_normal((300, 3)).astype(np.float32)

    def run(sweep_grid=None, **settings):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.mi(x, x[:, ::-1].copy(), model=Model(n_layers=0, embedding_dim=4, **settings), seed=0,
                            training=Training(max_epochs=2, batch_size=64), show_progress=False, sweep_grid=sweep_grid)
        return result, [str(w.message) for w in caught if 'no effect' in str(w.message)]
    result, said = run(use_decoder=True, activation='tanh')
    assert not said and result.get('decoder_recon_loss') != run(use_decoder=True)[0].get('decoder_recon_loss')
    result, _ = run({'activation': ['relu', 'tanh']}, use_decoder=True)
    assert result.repeats['decoder_recon_loss'].nunique() == 2
    _, [said] = run(activation='tanh')
    assert 'Model(activation=...)' in said


def test_a_critic_without_an_embedding_of_each_side_refuses_a_decoder():
    """The concat critic scores the pair without embedding either side, so a decoder has nothing to
    rebuild a side from. No decoder reads the encoder either, so the warning still calls it ignored."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 3)).astype(np.float32)
    with (pytest.warns(UserWarning, match=r"are ignored: Model\(encoder=\.\.\.\) and Model\(embedding_dim=\.\.\.\)"),
          pytest.raises(ValueError, match="needs the embedding of each side from the critic")):
        nmi.mi(x, x + rng.standard_normal((200, 3)).astype(np.float32),
               model=Model(critic='concat', use_decoder=True, encoder='cnn', embedding_dim=4, hidden_dim=8),
               training=Training(max_epochs=1, batch_size=32), show_progress=False, seed=0)


class TestUseDecoderEndToEnd:
    """End-to-end: use_decoder=True through nmi.mi(), first-batch shapes."""

    def test_cnn_embedding_use_decoder_trains_without_crashing(self):
        rng = np.random.default_rng(0)
        # Pre-processed 3D data: (n_samples, n_channels, window_size).
        x = rng.standard_normal((80, 1, 10)).astype('float32')
        y = rng.standard_normal((80, 1, 10)).astype('float32')
        res = nmi.mi(
            x, y,
            model=Model(embedding_dim=4, hidden_dim=8, n_layers=1,
                       encoder='cnn', use_decoder=True),
            training=Training(max_epochs=1, batch_size=16), show_progress=False, seed=0)
        assert np.isfinite(res.estimate)

    def test_cnn2d_embedding_use_decoder_trains_without_crashing(self):
        """encoder='cnn2d' + use_decoder=True on genuine 4-D (N,C,H,W) data."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((80, 1, 8, 8)).astype('float32')
        y = rng.standard_normal((80, 1, 8, 8)).astype('float32')
        res = nmi.mi(
            x, y,
            model=Model(embedding_dim=4, hidden_dim=8, n_layers=1,
                       encoder='cnn2d', use_decoder=True),
            training=Training(max_epochs=1, batch_size=16), show_progress=False, seed=0)
        assert np.isfinite(res.estimate)

    def test_cnn2d_embedding_use_decoder_asymmetric_xy_shapes(self):
        """X and Y may have different channel counts / spatial sizes; each gets its own decoder."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((80, 1, 8, 8)).astype('float32')
        y = rng.standard_normal((80, 2, 6, 6)).astype('float32')
        res = nmi.mi(
            x, y,
            model=Model(embedding_dim=4, hidden_dim=8, n_layers=1,
                       encoder='cnn2d', use_decoder=True),
            training=Training(max_epochs=1, batch_size=16), show_progress=False, seed=0)
        assert np.isfinite(res.estimate)


class _Flat(torch.nn.Module):
    """A class of the caller that reads rows of any shape as one flat row."""

    def __init__(self, input_dim, embedding_dim, **settings):
        super().__init__()
        self.net = torch.nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.net(x.flatten(1))


class TestADecoderOnImages:
    """Model(use_decoder=True) rebuilds an image under each encoder that reads one. The decoder of flat rows gives
    the values of each channel on one axis, and the loss compares them with the image value by value."""

    IMAGE = np.random.default_rng(0).standard_normal((80, 1, 4, 9)).astype('float32')
    OTHER = np.random.default_rng(1).standard_normal((80, 1, 4, 9)).astype('float32')
    ROWS = np.random.default_rng(2).standard_normal((80, 2, 6)).astype('float32')

    def _fit(self, function, *signals, given=None, **model):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return function(*signals, **({} if given is None else {'given': given}),
                            model=Model(embedding_dim=4, hidden_dim=8, n_layers=1, use_decoder=True, **model),
                            training=Training(max_epochs=1, batch_size=16), show_progress=False, seed=0)

    @pytest.mark.parametrize('x, y, model', [
        ('IMAGE', 'ROWS', {'encoder': 'mlp'}), ('ROWS', 'IMAGE', {'encoder': 'mlp'}),
        ('IMAGE', 'OTHER', {'encoder': 'mlp'}), ('IMAGE', 'OTHER', {'encoder': 'cnn2d', 'encoder_y': 'mlp'}),
        ('IMAGE', 'OTHER', {'encoder': 'mlp', 'decoder_output_activation_x': 'softmax',
                            'decoder_output_activation_y': 'softmax'}),
        ('IMAGE', 'ROWS', {'custom_encoder': _Flat}),
    ])
    def test_the_decoder_of_flat_rows_rebuilds_an_image(self, x, y, model):
        result = self._fit(nmi.mi, getattr(self, x), getattr(self, y), **model)
        assert np.isfinite(result.estimate)
        assert np.isfinite(result.repeats['decoder_recon_loss']).all()

    @pytest.mark.parametrize('model', [{'encoder': 'mlp'}, {'encoder': 'cnn2d', 'encoder_y': 'mlp'}])
    def test_each_part_of_a_pair_gets_a_decoder_of_its_shape(self, model):
        """The joint term of a conditional MI reads X as a pair. A part that is an image is rebuilt at its height
        and its width. The image of the test is 4 pixels high and 9 wide."""
        result = self._fit(nmi.conditional_mi, self.IMAGE, self.ROWS, given=self.OTHER, **model)
        assert np.isfinite(result.estimate)

    def test_the_loss_compares_an_image_with_flat_rows_value_by_value(self):
        from neural_mi.training.trainer import Trainer
        image = torch.randn(4, 2, 3, 5)
        assert Trainer._decoder_loss(image.flatten(2) + 1.0, image, 'linear').item() == pytest.approx(1.0)
        assert Trainer._decoder_loss(image.flatten(2), image, 'linear').item() == 0.0
        # A pair with one image and one part of rows: the loss over the two parts taken together.
        rows = torch.randn(4, 3, 7)
        both = Trainer._decoder_loss((image.flatten(2) + 1.0, rows), (image, rows), 'linear').item()
        assert both == pytest.approx(image.numel() / (image.numel() + rows.numel()))
        # An image of one row of pixels: the loss of the same values as rows of three axes. The two shapes
        # broadcast in torch, and the loss would then compare each image with the reconstruction of every row.
        line = torch.arange(4.0).reshape(4, 1, 1, 1).expand(4, 1, 1, 8)
        assert Trainer._decoder_loss(line.flatten(2), line, 'linear').item() == 0.0
        # A row of more than four axes against the values of each channel on one axis.
        row = torch.randn(4, 2, 3, 1, 5)
        assert Trainer._decoder_loss(row.reshape(4, 2, 15) + 1.0, row, 'linear').item() == pytest.approx(1.0)
        assert Trainer._decoder_loss(row.reshape(4, 2, 15), row, 'linear').item() == 0.0
        one_hot = torch.nn.functional.one_hot(torch.randint(0, 2, (4, 3, 5)), 2).permute(0, 3, 1, 2).float()
        uniform = torch.full((4, 2, 15), 0.5)
        assert Trainer._decoder_loss(uniform, one_hot, 'softmax').item() == pytest.approx(np.log(2))
        assert Trainer._decoder_loss(one_hot.flatten(2), one_hot, 'softmax').item() == pytest.approx(0.0, abs=1e-6)

    def test_the_sizes_of_a_pair_give_the_height_and_the_width_of_each_image(self):
        from types import SimpleNamespace
        from neural_mi.analysis.task import _input_sizes
        pair = SimpleNamespace(x_data=(torch.zeros(8, 2, 5), torch.zeros(8, 1, 4, 9)), y_data=torch.zeros(8, 2, 5))
        sizes = _input_sizes(pair, {'encoder': 'mlp'})
        assert sizes['n_channels_x'] == (2, 1) and sizes['input_dim_x'] == (10, 36)
        assert sizes['input_height_x'] == (None, 4) and sizes['input_width_x'] == (None, 9)
        rows = SimpleNamespace(x_data=(torch.zeros(8, 2, 5), torch.zeros(8, 3, 4)), y_data=torch.zeros(8, 2, 5))
        assert _input_sizes(rows, {'encoder': 'mlp'}) == {'n_channels_x': (2, 3), 'input_dim_x': (10, 12),
                                                          'n_channels_y': 2, 'input_dim_y': 10}


class TestBottleneckWeighting:
    """The reconstruction term sits inside mi_weight's bracket.

    The objective is ``KL - mi_weight * [MI - lambda_x * rec_x - lambda_y * rec_y]``,
    so mi_weight scales reconstruction and MI together and each lambda is read
    against the MI term. ``decoder_recon_loss`` reports the contribution with
    those coefficients attached, which makes the scaling checkable: freezing
    the weights with ``learning_rate=0.0`` leaves the reported value as exactly
    ``mi_weight * lambda * MSE`` at initialisation.
    """

    @staticmethod
    def _recon(mi_weight=1.0, lam=0.01, variational=True, **model_kw):
        import random
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)
        rng = np.random.default_rng(0)
        x = rng.normal(size=(256, 2, 8)).astype(np.float32)
        y = rng.normal(size=(256, 2, 8)).astype(np.float32)
        result = nmi.mi(
            x, y,
            model=Model(encoder='mlp', hidden_dim=8, embedding_dim=4,
                        n_layers=1, use_decoder=True, reconstruction_weight=lam,
                        use_variational=variational, mi_weight=mi_weight, **model_kw),
            training=Training(max_epochs=1, batch_size=128, patience=100,
                              learning_rate=0.0),
            verbose=False, show_progress=False)
        return result.get('decoder_recon_loss')

    def test_beta_scales_the_reconstruction_term(self):
        base = self._recon(mi_weight=1.0)
        assert base > 0
        assert self._recon(mi_weight=4.0) == pytest.approx(4.0 * base, rel=1e-6)

    def test_lambda_scales_the_reconstruction_term(self):
        base = self._recon(lam=0.01)
        assert self._recon(lam=0.02) == pytest.approx(2.0 * base, rel=1e-6)

    def test_beta_is_inert_without_a_variational_encoder(self):
        # With no KL term there is nothing for mi_weight to trade against, so the
        # lambdas carry their own weight and mi_weight drops out entirely. The call
        # says so before it trains.
        inert = r"no effect in this call.*Model\(mi_weight=...\) \(Model\(use_variational=True\) only\)"
        with pytest.warns(UserWarning, match=inert):
            base = self._recon(mi_weight=1.0, variational=False)
        with pytest.warns(UserWarning, match=inert):
            assert self._recon(mi_weight=4.0, variational=False) == pytest.approx(base, rel=1e-6)

    @pytest.mark.parametrize('weights, heavy', [
        (dict(lam=0.99), []), (dict(lam=1.0), ['x', 'y']), (dict(reconstruction_weight_y=2.5), ['y'])],
        ids=['below 1', 'both sides', 'one side'])
    def test_a_weight_of_1_or_more_gives_a_warning(self, weights, heavy):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self._recon(**weights)
        value = weights.get('lam', weights.get('reconstruction_weight_y'))
        assert [str(w.message) for w in caught if 'weighs the reconstruction' in str(w.message)] == [
            f"Model(reconstruction_weight_{side}={value:g}) weighs the reconstruction at least as heavily as the "
            f"mutual information that it is there to regularise. The reconstruction weights are relative to the MI "
            f"term. Values well below 1 are the usual choice." for side in heavy]

    def test_shared_lambda_reaches_both_axes(self):
        # reconstruction_weight_x/y are present as None once defaults are applied, so
        # the shared reconstruction_weight has to survive that None on the way through.
        both = self._recon(lam=0.01)
        x_only = self._recon(reconstruction_weight_x=0.01, reconstruction_weight_y=0.0)
        assert 0.0 < x_only < both


class TestDecoderOfEachSide:
    """Each decoder is built from the settings of its own side, Y falling back to X's as the encoders do."""

    @staticmethod
    def _spy(monkeypatch, **model_kwargs):
        import neural_mi.analysis.task as task
        calls = []
        real = task.build_decoder

        def spy(encoder, embedding_dim, hidden_dim, n_channels, window_size, **kw):
            calls.append(dict(encoder=encoder, hidden_dim=hidden_dim, n_layers=kw['n_layers']))
            return real(encoder, embedding_dim, hidden_dim, n_channels, window_size, **kw)

        monkeypatch.setattr(task, 'build_decoder', spy)
        rng = np.random.default_rng(0)
        x = rng.standard_normal((80, 1, 10)).astype('float32')
        y = rng.standard_normal((80, 1, 10)).astype('float32')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            nmi.mi(x, y, model=Model(embedding_dim=4, use_decoder=True, **model_kwargs),
                   training=Training(max_epochs=1, batch_size=16), show_progress=False, seed=0)
        return calls

    def test_y_decoder_follows_the_y_settings(self, monkeypatch):
        calls = self._spy(monkeypatch, encoder='mlp', hidden_dim=8, n_layers=1,
                          encoder_y='gru', hidden_dim_y=12, n_layers_y=2, use_shared_encoder=False)
        assert calls[0] == dict(encoder='mlp', hidden_dim=8, n_layers=1)
        assert calls[1] == dict(encoder='gru', hidden_dim=12, n_layers=2)

    def test_y_decoder_takes_the_x_settings_where_its_own_are_unset(self, monkeypatch):
        calls = self._spy(monkeypatch, encoder='gru', hidden_dim=8, n_layers=1)
        assert calls[0] == calls[1] == dict(encoder='gru', hidden_dim=8, n_layers=1)

    def test_a_y_depth_of_zero_is_a_value(self, monkeypatch):
        calls = self._spy(monkeypatch, encoder='mlp', hidden_dim=8, n_layers=2, n_layers_y=0,
                          use_shared_encoder=False)
        assert calls[0]['n_layers'] == 2 and calls[1]['n_layers'] == 0

    def test_a_custom_encoder_gets_the_mlp_warning(self):
        from neural_mi.models.embeddings import MLP

        class MyEncoder(MLP):
            pass

        rng = np.random.default_rng(0)
        x = rng.standard_normal((80, 1, 10)).astype('float32')
        with pytest.warns(UserWarning, match="The custom encoder MyEncoder has no decoder of its own"):
            nmi.mi(x, x + 0.1,
                   model=Model(embedding_dim=4, hidden_dim=8, n_layers=1, custom_encoder=MyEncoder,
                                use_decoder=True),
                   training=Training(max_epochs=1, batch_size=16), show_progress=False, seed=0)

    def test_a_custom_encoder_named_like_a_built_in_still_gets_the_mlp_warning(self):
        from neural_mi.models.embeddings import MLP

        class GRU(MLP):
            pass

        rng = np.random.default_rng(0)
        x = rng.standard_normal((80, 1, 10)).astype('float32')
        with pytest.warns(UserWarning, match="The custom encoder GRU has no decoder of its own"):
            nmi.mi(x, x + 0.1,
                   model=Model(embedding_dim=4, hidden_dim=8, n_layers=1, custom_encoder=GRU,
                                use_decoder=True),
                   training=Training(max_epochs=1, batch_size=16), show_progress=False, seed=0)


class TestTransformerDecoderHeads:
    """The decoder refuses a width that its heads do not divide, as the transformer encoder does."""

    def test_a_width_that_the_heads_do_not_divide_raises(self):
        with pytest.raises(ValueError, match=r"nmi.Model\(hidden_dim=...\) must be a multiple of nmi.Model\(n_heads=4\). It is 30."):
            TransformerDecoder(embedding_dim=8, hidden_dim=30, n_channels=2, window_size=5, n_heads=4)

    def test_a_width_that_the_heads_divide_is_kept(self):
        d = TransformerDecoder(embedding_dim=8, hidden_dim=32, n_channels=2, window_size=5, n_heads=4)
        assert d.memory_proj.out_features == 32


def test_every_decoder_belongs_to_a_built_in_encoder():
    """DECODERS maps the name of a built-in encoder to its decoder, so each of its keys is a key of ENCODERS."""
    from neural_mi.models.embeddings import ENCODERS
    assert set(DECODERS) <= set(ENCODERS)
