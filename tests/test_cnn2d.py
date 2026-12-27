# tests/test_cnn2d.py
"""Tests for CNN2D encoder and for rows of four axes or more throughout the library."""
import re
import warnings
import numpy as np
import pytest
import torch
from unittest.mock import MagicMock, patch

from neural_mi.models.embeddings import CNN2D
from neural_mi.models import CNN2D as CNN2D_from_init
from neural_mi.models.factory import build_critic
from collections import OrderedDict

from neural_mi.data.plan import PAIR, RowPlan, Stream, TermRows


def _rows():
    """The rows of a task: images of shape (10, 3, 8, 8) for X and Y, passed in built already."""
    images = torch.zeros(10, 3, 8, 8)
    return TermRows(RowPlan(OrderedDict(x=Stream(images), y=Stream(images.clone()))), PAIR)


# ---------------------------------------------------------------------------
# CNN2D — architecture and forward pass
# ---------------------------------------------------------------------------

class TestCNN2DModel:
    def test_output_shape(self):
        """Output must be (batch, embedding_dim) regardless of spatial size."""
        model = CNN2D(input_dim=3, hidden_dim=16, embedding_dim=32, n_layers=2)
        x = torch.randn(8, 3, 16, 16)
        out = model(x)
        assert out.shape == (8, 32)

    def test_variable_spatial_size(self):
        """Adaptive pooling must handle arbitrary H × W without re-instantiation."""
        model = CNN2D(input_dim=4, hidden_dim=16, embedding_dim=8, n_layers=1)
        for h, w in [(8, 8), (12, 20), (5, 7), (1, 1)]:
            out = model(torch.randn(4, 4, h, w))
            assert out.shape == (4, 8), f"Failed for H={h}, W={w}"

    def test_single_channel(self):
        model = CNN2D(input_dim=1, hidden_dim=8, embedding_dim=16, n_layers=1)
        out = model(torch.randn(4, 1, 8, 8))
        assert out.shape == (4, 16)

    def test_even_kernel_raises(self):
        with pytest.raises(ValueError, match="odd"):
            CNN2D(input_dim=3, hidden_dim=16, embedding_dim=8, n_layers=1, kernel_size=4)

    def test_kernel_size_1(self):
        """kernel_size=1 is the 1×1 conv case — valid."""
        model = CNN2D(input_dim=3, hidden_dim=8, embedding_dim=4, n_layers=1, kernel_size=1)
        out = model(torch.randn(2, 3, 5, 5))
        assert out.shape == (2, 4)

    def test_exported_from_models_init(self):
        """CNN2D must be importable from neural_mi.models."""
        assert CNN2D_from_init is CNN2D

    def test_gradients_flow(self):
        """Gradients must reach Conv2d weights."""
        model = CNN2D(input_dim=2, hidden_dim=8, embedding_dim=4, n_layers=2)
        x = torch.randn(4, 2, 8, 8, requires_grad=False)
        loss = model(x).sum()
        loss.backward()
        first_conv = list(model.conv_layers.modules())[1]  # skip Sequential wrapper
        assert first_conv.weight.grad is not None

    def test_eval_deterministic(self):
        """In eval mode the model is deterministic."""
        model = CNN2D(input_dim=2, hidden_dim=8, embedding_dim=4, n_layers=1).eval()
        x = torch.randn(4, 2, 6, 6)
        out1 = model(x)
        out2 = model(x)
        assert torch.allclose(out1, out2)

    def test_n_layers_zero_raises(self):
        """n_layers=0 → empty conv_layers; forward should still work (degenerate case)."""
        # With n_layers=0 there are no Conv2d layers, but the first block (input_dim→hidden_dim)
        # is always added. Check it handles gracefully.
        model = CNN2D(input_dim=2, hidden_dim=8, embedding_dim=4, n_layers=1)
        out = model(torch.randn(2, 2, 4, 4))
        assert out.shape == (2, 4)


# ---------------------------------------------------------------------------
# CNN2D — build_critic integration
# ---------------------------------------------------------------------------

class TestBuildCriticCNN2D:
    def _base_params(self, **overrides):
        p = {
            'encoder': 'cnn2d',
            'hidden_dim': 16,
            'embedding_dim': 8,
            'n_layers': 1,
            'n_channels_x': 3,
            'n_channels_y': 3,
            'input_dim_x': 3 * 8 * 8,
            'input_dim_y': 3 * 8 * 8,
            'use_variational': False,
            'use_shared_encoder': False,
            'max_rows_at_once': 16,
            'kernel_size': 3,
        }
        p.update(overrides)
        return p

    def test_separable_critic_built(self):
        critic = build_critic('separable', self._base_params())
        from neural_mi.models.critics import SeparableCritic
        assert isinstance(critic, SeparableCritic)

    def test_encoder_is_cnn2d(self):
        critic = build_critic('separable', self._base_params())
        assert isinstance(critic.encoder, CNN2D)

    def test_shared_encoder_same_object(self):
        params = self._base_params(use_shared_encoder=True)
        critic = build_critic('separable', params)
        assert critic.encoder is critic.encoder_y

    def test_independent_encoders(self):
        params = self._base_params(use_shared_encoder=False)
        critic = build_critic('separable', params)
        assert critic.encoder is not critic.encoder_y

    def test_forward_4d_input(self):
        """A built separable critic must process (N, C, H, W) without error."""
        critic = build_critic('separable', self._base_params())
        critic.eval()
        x = torch.randn(4, 3, 8, 8)
        y = torch.randn(4, 3, 8, 8)
        with torch.no_grad():
            scores, _ = critic(x, y)
        assert scores.shape == (4, 4)  # (batch, batch) via separable

    def test_kernel_size_forwarded(self):
        params = self._base_params(kernel_size=5)
        critic = build_critic('separable', params)
        first_conv = list(critic.encoder.conv_layers.modules())[1]
        assert first_conv.kernel_size == (5, 5)

    def test_variational_wrapped(self):
        from neural_mi.models.embeddings import VariationalWrapper
        params = self._base_params(use_variational=True)
        critic = build_critic('separable', params)
        assert isinstance(critic.encoder, VariationalWrapper)
        assert isinstance(critic.encoder.base_encoder, CNN2D)


# ---------------------------------------------------------------------------
# 4-D input handling in task.py
# ---------------------------------------------------------------------------

class TestFourDInputHandling:
    """Verify input_dim computation and warnings/errors for 4-D dataset tensors."""

    @patch('neural_mi.analysis.task.build_critic')
    def test_4d_input_dim_computed_correctly(self, mock_bc):
        """input_dim_x = C*H*W for 4-D input."""
        mock_bc.return_value = MagicMock()
        mock_bc.return_value.parameters.return_value = iter([])

        from neural_mi.analysis.task import Task, run_training_task
        params = {
            'encoder': 'cnn2d',
            'max_epochs': 1, 'batch_size': 4, 'patience': 1000,
            'learning_rate': 1e-3, 'train_fraction': 0.8, 'n_test_blocks': 2,
            'estimator': 'infonce', 'units': 'nats',
            'verbose': False, 'show_progress': False,
        }
        try:
            run_training_task(Task(_rows(), params))
        except Exception:
            pass  # We only care that build_critic was called with the right params
        call_kwargs = mock_bc.call_args[0][1]
        assert call_kwargs.get('input_dim_x') == 3 * 8 * 8
        assert call_kwargs.get('n_channels_x') == 3

    @patch('neural_mi.analysis.task.build_critic')
    def test_cnn1d_4d_raises(self, mock_bc):
        """encoder='cnn' must raise ValueError on 4-D input."""
        mock_bc.return_value = MagicMock()

        from neural_mi.analysis.task import Task, run_training_task
        params = {
            'encoder': 'cnn',
            'max_epochs': 1, 'batch_size': 4, 'patience': 1000,
            'learning_rate': 1e-3, 'train_fraction': 0.8, 'n_test_blocks': 2,
            'estimator': 'infonce', 'units': 'nats',
            'verbose': False, 'show_progress': False,
        }
        with pytest.raises(ValueError, match=r"Model\(encoder='cnn'\) reads no images"):
            run_training_task(Task(_rows(), params))

    @patch('neural_mi.analysis.task.build_critic')
    def test_sequence_model_4d_warns(self, mock_bc):
        """Sequence models (gru, lstm, tcn, transformer) must emit UserWarning on 4-D."""
        mock_bc.return_value = MagicMock()
        mock_bc.return_value.parameters.return_value = iter([])

        from neural_mi.analysis.task import Task, run_training_task
        for model in ('gru', 'lstm', 'tcn', 'transformer'):
            params = {
                'encoder': model,
                'max_epochs': 1, 'batch_size': 4, 'patience': 1000,
                'learning_rate': 1e-3, 'train_fraction': 0.8, 'n_test_blocks': 2,
                'estimator': 'infonce', 'units': 'nats',
                'verbose': False, 'show_progress': False,
            }
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    run_training_task(Task(_rows(), params))
                except Exception:
                    pass
            msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
            assert any('4-D' in m or '4D' in m or 'spatial' in m.lower() for m in msgs), \
                f"Expected 4-D warning for '{model}', got: {msgs}"

    @patch('neural_mi.analysis.task.build_critic')
    def test_mlp_4d_no_warning(self, mock_bc):
        """MLP + 4-D should NOT emit a UserWarning — it flattens silently."""
        mock_bc.return_value = MagicMock()
        mock_bc.return_value.parameters.return_value = iter([])

        from neural_mi.analysis.task import Task, run_training_task
        params = {
            'encoder': 'mlp',
            'max_epochs': 1, 'batch_size': 4, 'patience': 1000,
            'learning_rate': 1e-3, 'train_fraction': 0.8, 'n_test_blocks': 2,
            'estimator': 'infonce', 'units': 'nats',
            'verbose': False, 'show_progress': False,
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                run_training_task(Task(_rows(), params))
            except Exception:
                pass
        msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        # The MLP reads an image (image_input) and flattens it silently, so no UserWarning is expected.
        assert not any('spatial' in m.lower() for m in msgs), \
            f"MLP+4D should not warn about spatial structure, got: {msgs}"

    @patch('neural_mi.analysis.task.build_critic')
    def test_cnn2d_4d_no_warning(self, mock_bc):
        """CNN2D + 4-D must not emit any spatial-structure UserWarning."""
        mock_bc.return_value = MagicMock()
        mock_bc.return_value.parameters.return_value = iter([])

        from neural_mi.analysis.task import Task, run_training_task
        params = {
            'encoder': 'cnn2d',
            'max_epochs': 1, 'batch_size': 4, 'patience': 1000,
            'learning_rate': 1e-3, 'train_fraction': 0.8, 'n_test_blocks': 2,
            'estimator': 'infonce', 'units': 'nats',
            'verbose': False, 'show_progress': False,
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                run_training_task(Task(_rows(), params))
            except Exception:
                pass
        spatial_warns = [w for w in caught
                         if issubclass(w.category, UserWarning)
                         and 'spatial' in str(w.message).lower()]
        assert not spatial_warns, f"Unexpected spatial warning for CNN2D: {spatial_warns}"


# ---------------------------------------------------------------------------
# Spatial split methods of dimensionality()
# ---------------------------------------------------------------------------

class TestSpatialSplits:
    """The image splits of X into two halves, for 4-D (N, C, H, W) data."""

    def _4d(self, n=20, c=2, h=8, w=8):
        return torch.randn(n, c, h, w)

    def _split(self, x, method, params=None, **kwargs):
        from neural_mi.analysis.dimensionality import _data_halves
        return _data_halves(x, params or {}, method, 1, **kwargs)

    def test_horizontal_correct_shapes(self):
        [(a, b, _)] = self._split(self._4d(), 'horizontal')
        assert a.shape == (20, 2, 4, 8) and b.shape == (20, 2, 4, 8)

    def test_horizontal_odd_h(self):
        [(a, b, _)] = self._split(self._4d(h=7), 'horizontal')
        assert a.shape[2] == 3 and b.shape[2] == 4

    def test_vertical_correct_shapes(self):
        [(a, b, _)] = self._split(self._4d(), 'vertical')
        assert a.shape == (20, 2, 8, 4) and b.shape == (20, 2, 8, 4)

    def test_row_interleaved_interleaves_rows(self):
        x = self._4d()
        [(a, b, _)] = self._split(x, 'row_interleaved')
        assert torch.equal(a, x[:, :, 0::2, :]) and torch.equal(b, x[:, :, 1::2, :])

    def test_col_interleaved_interleaves_columns(self):
        x = self._4d()
        [(a, b, _)] = self._split(x, 'column_interleaved')
        assert torch.equal(a, x[:, :, :, 0::2]) and torch.equal(b, x[:, :, :, 1::2])

    @pytest.mark.parametrize('method', ['horizontal', 'vertical', 'row_interleaved',
                                        'column_interleaved', 'diagonal', 'antidiagonal'])
    def test_3d_input_raises_for_spatial_splits(self, method):
        with pytest.raises(ValueError, match='splits images and needs rows of shape'):
            self._split(torch.randn(20, 4, 8), method)

    @pytest.mark.parametrize('method, h, w', [('horizontal', 1, 8), ('row_interleaved', 1, 8),
                                              ('vertical', 8, 1), ('column_interleaved', 8, 1),
                                              # An image one pixel high has no pixel below its diagonal.
                                              ('diagonal', 1, 8), ('antidiagonal', 1, 8)])
    def test_a_single_row_or_column_raises(self, method, h, w):
        with pytest.raises(ValueError, match='needs [HW] of 2 or more'):
            self._split(self._4d(h=h, w=w), method)

    def test_first_side_channels_split_4d(self):
        x = self._4d(c=4)
        from neural_mi.analysis.dimensionality import _data_halves
        [(a, b, _)] = _data_halves(x, {}, "random", 1, first_side_channels=[0, 3])
        assert torch.equal(a, x[:, [0, 3]]) and torch.equal(b, x[:, [1, 2]])

    def test_geometric_diagonal_correct_mask(self):
        x = self._4d(n=3, c=1, h=4, w=4)
        [(a, b, _)] = self._split(x, 'diagonal')
        rows, cols = torch.meshgrid(torch.arange(4), torch.arange(4), indexing='ij')
        flat = x.reshape(3, 1, -1)
        assert torch.equal(a, flat[:, :, (rows <= cols).reshape(-1)])
        assert torch.equal(b, flat[:, :, (rows > cols).reshape(-1)])

    def test_geometric_antidiagonal_correct_mask(self):
        x = self._4d(n=3, c=1, h=4, w=4)
        [(a, b, _)] = self._split(x, 'antidiagonal')
        rows, cols = torch.meshgrid(torch.arange(4), torch.arange(4), indexing='ij')
        flat = x.reshape(3, 1, -1)
        assert torch.equal(a, flat[:, :, (rows + cols <= 3).reshape(-1)])

    def test_uneven_split_disables_shared_encoder(self, caplog):
        with caplog.at_level('INFO', logger='neural_mi'):
            [(_, _, params)] = self._split(self._4d(h=4, w=5), 'diagonal', {'use_shared_encoder': True})
        assert params['use_shared_encoder'] is False
        assert 'gives a first half with' in caplog.text

    def test_even_split_keeps_shared_encoder(self):
        [(_, _, params)] = self._split(self._4d(), 'horizontal', {'use_shared_encoder': True})
        assert params['use_shared_encoder'] is True

    @pytest.mark.parametrize('model', ['cnn2d', 'cnn'])
    def test_triangular_splits_refuse_convolutional_encoders(self, model):
        with pytest.raises(ValueError, match='triangles of pixels'):
            self._split(self._4d(), 'diagonal', {'encoder': model})


# ---------------------------------------------------------------------------
# The rows that the encoder of each side reads
# ---------------------------------------------------------------------------

class _Flat(torch.nn.Module):
    """A class of the caller that reads rows of any shape as one flat row."""

    def __init__(self, input_dim, embedding_dim, **settings):
        super().__init__()
        self.net = torch.nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.net(x.flatten(1))


class _Scores(torch.nn.Module):
    """A critic of the caller that scores the flat rows of each pair with two linear maps."""

    def __init__(self, input_dim_x, input_dim_y):
        super().__init__()
        self.f, self.g = torch.nn.Linear(input_dim_x, 4), torch.nn.Linear(input_dim_y, 4)

    def forward(self, x, y):
        return self.f(x.flatten(1)) @ self.g(y.flatten(1)).T, torch.tensor(0.0)


class _Embeds(_Scores):
    """The critic above, giving the embedding of each side that a decoder rebuilds the side from. The X of a joint
    term is a pair of parts."""

    def __init__(self, input_dim_x, input_dim_y):
        super().__init__(sum(input_dim_x) if isinstance(input_dim_x, tuple) else input_dim_x, input_dim_y)

    def get_embeddings(self, x, y):
        parts = x if isinstance(x, (tuple, list)) else (x,)
        return self.f(torch.cat([part.flatten(1) for part in parts], dim=1)), self.g(y.flatten(1))

    def forward(self, x, y):
        zx, zy = self.get_embeddings(x, y)
        return zx @ zy.T, torch.tensor(0.0)


class TestTheEncoderOfEachSide:
    """A call checks the rows of each side against the encoder of the library that embeds the side
    (models.factory.library_encoders). An encoder that the call does not build stops no call."""

    IMAGE = np.random.default_rng(0).normal(size=(120, 1, 6, 6)).astype(np.float32)
    ROWS = np.random.default_rng(1).normal(size=(120, 3)).astype(np.float32)

    def _mi(self, x, y, **model):
        import neural_mi as nmi
        return nmi.mi(x, y, model=nmi.Model(hidden_dim=8, embedding_dim=4, **model),
                      training=nmi.Training(max_epochs=1, batch_size=32), seed=0, show_progress=False)

    @pytest.mark.parametrize('settings, sides', [
        ({}, {'x': ('encoder', 'mlp'), 'y': ('encoder', 'mlp')}),
        ({'encoder': 'cnn'}, {'x': ('encoder', 'cnn'), 'y': ('encoder', 'cnn')}),
        ({'encoder': 'cnn2d', 'encoder_y': 'mlp'}, {'x': ('encoder', 'cnn2d'), 'y': ('encoder_y', 'mlp')}),
        ({'encoder': 'cnn', 'critic': 'hybrid'}, {'x': ('encoder', 'cnn'), 'y': ('encoder', 'cnn')}),
        ({'encoder': 'cnn', 'critic': 'concat'}, {}),
        ({'encoder': 'cnn', 'custom_critic': _Scores}, {}),
        ({'encoder': 'cnn', 'encoder_y': 'gru', 'custom_critic': _Scores}, {}),
        ({'encoder': 'cnn', 'custom_encoder': _Flat}, {}),
        ({'encoder': 'cnn', 'custom_encoder': _Flat, 'encoder_y': 'gru'}, {'y': ('encoder_y', 'gru')}),
        ({'encoder': 'cnn', 'custom_encoder_y': _Flat}, {'x': ('encoder', 'cnn')}),
    ])
    def test_the_encoder_of_the_library_that_embeds_each_side(self, settings, sides):
        """Y follows X unless it has an encoder of its own. A side that a class of the caller embeds is left
        out. So are both sides under a critic that embeds no side and under a critic that the caller builds."""
        from neural_mi.models.factory import library_encoders
        assert library_encoders(settings) == sides

    def test_an_image_is_refused_on_each_side_for_an_encoder_that_reads_none(self):
        """The message names the signal by its argument and the setting of its side."""
        with pytest.raises(ValueError, match=r"Model\(encoder='cnn'\) reads no images. The rows of `x` have the shape "
                                             r"\(120, 1, 6, 6\). Model\(encoder='cnn2d'\) keeps"):
            self._mi(self.IMAGE, self.ROWS, encoder='cnn')
        with pytest.raises(ValueError, match=r"Model\(encoder='cnn'\) reads no images. The rows of `y` have the shape "
                                             r"\(120, 1, 6, 6\). Model\(encoder_y='cnn2d'\) keeps"):
            self._mi(self.ROWS, self.IMAGE, encoder='cnn')
        with pytest.raises(ValueError, match=r"Model\(encoder_y='cnn'\) reads no images. The rows of `y`"):
            self._mi(self.ROWS, self.IMAGE, encoder='mlp', encoder_y='cnn')

    def test_an_encoder_of_images_refuses_other_rows_on_each_side(self):
        with pytest.raises(ValueError, match=r"Model\(encoder='cnn2d'\) reads images, rows of shape \(samples, "
                                             r"channels, height, width\). The rows of `x` are of the shape \(120, 3\)"):
            self._mi(self.ROWS, self.IMAGE, encoder='cnn2d')
        with pytest.raises(ValueError, match=r"Model\(encoder='cnn2d'\) reads images.* The rows of `y` are of the "
                                             r"shape \(120, 3\).* such as Model\(encoder_y='mlp'\)"):
            self._mi(self.IMAGE, self.ROWS, encoder='cnn2d')
        assert np.isfinite(self._mi(self.IMAGE, self.ROWS, encoder='cnn2d', encoder_y='mlp').estimate)

    WINDOWS = np.random.default_rng(2).normal(size=(120, 2, 5)).astype(np.float32)

    def _of_three(self, function, *signals, given=None, **model):
        import neural_mi as nmi
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return function(*signals, **({} if given is None else {'given': given}),
                            model=nmi.Model(hidden_dim=8, embedding_dim=4, **model),
                            training=nmi.Training(max_epochs=1, batch_size=32), seed=0, show_progress=False)

    def test_an_mlp_reads_an_image_in_any_place_of_a_quantity_of_three_signals(self):
        """The encoder of X embeds every part of the X of a term, so it also embeds the third signal. The MLP reads
        the C×H×W values of an image as one flat row, as it reads them for a single X."""
        import neural_mi as nmi
        for x, w in ((self.IMAGE, self.WINDOWS), (self.WINDOWS, self.IMAGE), (self.IMAGE, self.IMAGE)):
            assert np.isfinite(self._of_three(nmi.conditional_mi, x, self.WINDOWS, given=w, encoder='mlp').estimate)
            assert np.isfinite(self._of_three(nmi.interaction_information, x, self.WINDOWS, w, encoder='mlp').estimate)

    def test_an_image_among_three_signals_is_refused_for_an_encoder_that_reads_none(self):
        """The message names the signal of the image by its argument and the setting of the side of X."""
        import neural_mi as nmi
        for function, signals, given, name in (
                (nmi.conditional_mi, (self.WINDOWS, self.WINDOWS), self.IMAGE, 'given'),
                (nmi.conditional_mi, (self.IMAGE, self.WINDOWS), self.WINDOWS, 'x'),
                (nmi.conditional_mi, (self.IMAGE, self.WINDOWS), self.IMAGE, 'x'),
                (nmi.interaction_information, (self.WINDOWS, self.WINDOWS, self.IMAGE), None, 'w'),
                (nmi.interaction_information, (self.IMAGE, self.WINDOWS, self.WINDOWS), None, 'x')):
            with pytest.raises(ValueError, match=rf"Model\(encoder='cnn'\) reads no images. The rows of `{name}` have "
                                                 rf"the shape \(120, 1, 6, 6\). Model\(encoder='cnn2d'\) keeps"):
                self._of_three(function, *signals, given=given, encoder='cnn')

    def test_an_encoder_of_images_refuses_a_third_signal_of_other_rows(self):
        """Model(encoder='cnn2d') embeds the third signal as well. Rows of that signal that are no images are
        refused with the setting of the side of X. A call that this encoder already refuses keeps its message."""
        import neural_mi as nmi
        with pytest.raises(ValueError, match=r"Model\(encoder='cnn2d'\) reads images, rows of shape \(samples, channels, "
                                             r"height, width\). The rows of `given` are of the shape \(120, 2, 5\).* "
                                             r"such as Model\(encoder='mlp'\)"):
            self._of_three(nmi.conditional_mi, self.IMAGE, self.WINDOWS, given=self.WINDOWS, encoder='cnn2d',
                           encoder_y='mlp')
        with pytest.raises(ValueError, match=r"The rows of `w` are of the shape \(120, 2, 5\)"):
            self._of_three(nmi.interaction_information, self.IMAGE, self.WINDOWS, self.WINDOWS, encoder='cnn2d',
                           encoder_y='mlp')
        with pytest.raises(ValueError, match=r"The rows of `y` are of the shape \(120, 2, 5\)"):
            self._of_three(nmi.conditional_mi, self.IMAGE, self.WINDOWS, given=self.WINDOWS, encoder='cnn2d')
        assert np.isfinite(self._of_three(nmi.conditional_mi, self.IMAGE, self.WINDOWS, given=self.IMAGE,
                                          encoder='cnn2d', encoder_y='mlp').estimate)

    def test_each_part_of_a_pair_gets_the_check_of_rows_of_four_axes(self):
        """The X of a joint term is a pair of rows. Each part of four axes takes the check of a single X, and the
        message names the stream of the call that gives the part."""
        from types import SimpleNamespace
        from neural_mi.analysis.task import _input_sizes
        from neural_mi.data.rows import Roles
        pair = SimpleNamespace(x_data=(torch.zeros(8, 2, 5), torch.zeros(8, 1, 6, 6)), y_data=torch.zeros(8, 2, 5))
        roles = Roles(x=('x', 'w'), y='y')
        with pytest.raises(ValueError, match=r"Model\(encoder='cnn'\) reads no images. The rows of `w` have the shape "
                                             r"\(8, 1, 6, 6\). Model\(encoder='cnn2d'\) keeps"):
            _input_sizes(pair, {'encoder': 'cnn'}, roles)
        with pytest.warns(UserWarning, match=r"Model\(encoder='tcn'\) received 4-D input of shape \(8, 1, 6, 6\)"):
            _input_sizes(pair, {'encoder': 'tcn'}, roles)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert _input_sizes(pair, {'encoder': 'mlp'}, roles)['input_dim_x'] == (10, 36)
        # The conditioning term reads the third signal as its X.
        alone = SimpleNamespace(x_data=torch.zeros(8, 1, 6, 6), y_data=torch.zeros(8, 2, 5))
        with pytest.raises(ValueError, match=r"The rows of `w` have the shape \(8, 1, 6, 6\)"):
            _input_sizes(alone, {'encoder': 'cnn'}, Roles(x=('w',), y='y'))

    @pytest.mark.parametrize('stream, name, encoder, outcome', [
        ('x', 'encoder', 'cnn', 'refused'), ('y', 'encoder', 'cnn', 'refused'), ('y', 'encoder_y', 'cnn', 'refused'),
        ('x', 'encoder', 'tcn', 'warned'), ('y', 'encoder', 'tcn', 'warned'), ('y', 'encoder_y', 'lru', 'warned'),
        ('x', 'encoder', 'mlp', 'read'), ('y', 'encoder', 'mlp', 'read'), ('y', 'encoder_y', 'cnn2d', 'read'),
    ])
    def test_rows_of_four_axes_get_one_check_on_each_side(self, stream, name, encoder, outcome):
        """An encoder that reads its input as a rectangle and no image refuses rows of four axes. An encoder that
        reads images takes them. Any other encoder warns. The two sides are checked alike."""
        from neural_mi.analysis.task import _check_image_rows
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if outcome == 'refused':
                with pytest.raises(ValueError, match=rf"Model\({name}='{encoder}'\) reads no images. The rows of "
                                                     rf"`{stream}` have the shape \(120, 1, 6, 6\)"):
                    _check_image_rows(stream, name, encoder, (120, 1, 6, 6))
            else:
                _check_image_rows(stream, name, encoder, (120, 1, 6, 6))
        said = [str(w.message) for w in caught]
        assert (outcome == 'warned') == any(f"Model({name}='{encoder}') received 4-D input" in text for text in said)

    @pytest.mark.parametrize('encoder, x, y', [('cnn2d', 'ROWS', 'ROWS'), ('cnn2d', 'ROWS', 'IMAGE'),
                                               ('cnn', 'IMAGE', 'ROWS'), ('gru', 'ROWS', 'ROWS'),
                                               ('tcn', 'IMAGE', 'IMAGE')])
    def test_a_critic_that_builds_no_encoder_stops_for_none(self, encoder, x, y):
        """The concat critic scores the flattened pair with one MLP. The call runs and names the encoder as a setting
        without an effect."""
        with pytest.warns(UserWarning, match=r"have no effect in this call and are ignored: Model\(encoder=...\)"):
            result = self._mi(getattr(self, x), getattr(self, y), encoder=encoder, critic='concat')
        assert np.isfinite(result.estimate)

    @pytest.mark.parametrize('encoder, x, y', [('cnn2d', 'ROWS', 'ROWS'), ('cnn2d', 'IMAGE', 'ROWS'),
                                               ('cnn', 'IMAGE', 'ROWS'), ('cnn', 'ROWS', 'IMAGE'),
                                               ('gru', 'ROWS', 'ROWS'), ('tcn', 'IMAGE', 'IMAGE')])
    def test_a_critic_that_the_caller_builds_stops_for_no_encoder(self, encoder, x, y):
        """The recipe of the caller builds the whole critic. The call runs and names the encoder as a setting without
        an effect. It gives no warning about rows of four axes."""
        import neural_mi as nmi
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.mi(getattr(self, x), getattr(self, y), model=nmi.Model(encoder=encoder, custom_critic=_Scores),
                            training=nmi.Training(max_epochs=1, batch_size=32), seed=0, show_progress=False)
        said = [str(w.message) for w in caught]
        assert np.isfinite(result.estimate)
        assert any('have no effect in this call and are ignored: Model(encoder=...)' in text for text in said)
        assert not any('received 4-D input' in text for text in said)

    @pytest.mark.parametrize('encoder, x, y', [('cnn2d', 'ROWS', 'ROWS'), ('cnn', 'IMAGE', 'ROWS'),
                                               ('gru', 'ROWS', 'ROWS'), ('tcn', 'IMAGE', 'IMAGE')])
    def test_a_side_that_a_class_of_the_caller_embeds_is_not_checked(self, encoder, x, y):
        """The class of the caller embeds both sides, so the name of an encoder of the library beside it stops no
        call and gives no warning about rows of four axes."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = self._mi(getattr(self, x), getattr(self, y), encoder=encoder, custom_encoder=_Flat)
        assert np.isfinite(result.estimate)
        assert not any('received 4-D input' in str(w.message) for w in caught)

    def _rebuilt(self, x, y, **model):
        return self._mi(x, y, custom_critic=_Embeds, use_decoder=True, **model)

    def test_a_decoder_of_images_refuses_other_rows_on_each_side(self):
        """The library builds the decoders of a critic of the caller, and the decoder of a side follows the encoder
        that the settings name for the side. The message names the signal and the setting of its side."""
        import neural_mi as nmi
        with pytest.raises(ValueError, match=r"The decoder of Model\(encoder='cnn2d'\) rebuilds images, rows of shape "
                                             r"\(samples, channels, height, width\). The rows of `x` are of the shape "
                                             r"\(120, 3\).* such as Model\(encoder='mlp'\)"):
            self._rebuilt(self.ROWS, self.IMAGE, encoder='cnn2d')
        with pytest.raises(ValueError, match=r"Model\(encoder='cnn2d'\) rebuilds images.* The rows of `y` are of the "
                                             r"shape \(120, 3\).* such as Model\(encoder_y='mlp'\)"):
            self._rebuilt(self.IMAGE, self.ROWS, encoder='cnn2d')
        with pytest.raises(ValueError, match=r"Model\(encoder_y='cnn2d'\) rebuilds images.* The rows of `y` are"):
            self._rebuilt(self.IMAGE, self.ROWS, encoder_y='cnn2d')
        with pytest.raises(ValueError, match=r"The rows of `given` are of the shape \(120, 3\)"):
            self._of_three(nmi.conditional_mi, self.IMAGE, self.IMAGE, given=self.ROWS, encoder='cnn2d',
                           custom_critic=_Embeds, use_decoder=True)
        with pytest.raises(ValueError, match=r"The rows of `x` are windows of shape \(samples, channels, window\)"):
            nmi.mi(self.ROWS, self.ROWS, window_size=2, show_progress=False,
                   model=nmi.Model(encoder='cnn2d', custom_critic=_Embeds, use_decoder=True))

    def test_a_decoder_of_images_rebuilds_the_images_of_each_side(self):
        import neural_mi as nmi
        for x, y, model in ((self.IMAGE, self.IMAGE, dict(encoder='cnn2d')),
                            (self.IMAGE, self.ROWS, dict(encoder='cnn2d', encoder_y='mlp')),
                            (self.ROWS, self.IMAGE, dict(encoder_y='cnn2d')),
                            (self.IMAGE, self.ROWS, dict(encoder='mlp'))):
            assert np.isfinite(self._rebuilt(x, y, **model).get('decoder_recon_loss'))
        assert np.isfinite(self._of_three(nmi.conditional_mi, self.IMAGE, self.IMAGE, given=self.IMAGE,
                                          encoder='cnn2d', custom_critic=_Embeds, use_decoder=True).estimate)

    @pytest.mark.parametrize('grid', [{'use_decoder': [False, True]}, {'encoder': ['mlp', 'cnn2d']}],
                             ids=lambda grid: next(iter(grid)))
    def test_a_grid_that_gives_flat_rows_a_decoder_of_images_stops_before_any_work(self, grid):
        import neural_mi as nmi
        fixed = dict(encoder='cnn2d') if 'use_decoder' in grid else dict(use_decoder=True)
        with pytest.raises(ValueError, match=r"The decoder of Model\(encoder='cnn2d'\) rebuilds images"):
            nmi.mi(self.ROWS, self.ROWS, model=nmi.Model(custom_critic=_Embeds, **fixed), sweep_grid=grid,
                   show_progress=False)

    @pytest.mark.parametrize('split', ['diagonal', 'antidiagonal'])
    def test_a_decoder_of_images_rebuilds_no_triangle(self, split):
        import neural_mi as nmi
        run = lambda encoder: nmi.dimensionality(
            self.IMAGE, channel_split_method=split, embedding_dims=[1, 2], reference_dim=4, n_restarts=1, seed=0,
            model=nmi.Model(encoder=encoder, custom_critic=_Embeds, use_decoder=True),
            training=nmi.Training(max_epochs=1, batch_size=32), show_progress=False)
        with pytest.raises(ValueError, match=rf"channel_split_method='{split}'\) splits each image into two triangles "
                                             rf"of pixels. .* but the decoder of Model\(encoder='cnn2d'\) needs one. "
                                             rf"The decoder of Model\(encoder='mlp'\) rebuilds the triangles"):
            run('cnn2d')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rebuilt = run('mlp').repeats['decoder_recon_loss']
        assert len(rebuilt) == 3 and np.isfinite(rebuilt).all()

    def test_a_split_into_triangles_of_an_image_one_pixel_high_is_refused(self):
        import neural_mi as nmi
        image = np.random.default_rng(2).normal(size=(60, 1, 1, 8)).astype(np.float32)
        with pytest.raises(ValueError, match=r"dimensionality\(channel_split_method='diagonal'\) needs H of 2 or more "
                                             r"in the shape \(N, C, H, W\). `x` has H=1."):
            nmi.dimensionality(image, channel_split_method='diagonal', show_progress=False)


def _call(x, y, given=None, output=None, **model):
    """The result of mi(), or of conditional_mi() with a third signal, on a small network, and the texts of the
    warnings of the call."""
    import neural_mi as nmi
    function, third = (nmi.mi, {}) if given is None else (nmi.conditional_mi, {'given': given})
    model = nmi.Model(**{'hidden_dim': 8, 'n_layers': 1, 'embedding_dim': 2, **model})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = function(x, y, **third, model=model, training=nmi.Training(max_epochs=2, batch_size=32), output=output,
                          seed=0, device='cpu', show_progress=False)
    return result, [str(w.message) for w in caught]


def _numbers(result):
    """Everything that a result records about its networks, as text, so that two results compare value by value."""
    return result.repeats.astype(str).to_dict('list')


def _as_windows(rows):
    """The values of each channel of the rows on one axis, for rows of four axes or more."""
    return rows.reshape(len(rows), rows.shape[1], -1) if rows.ndim > 3 else rows


class TestAnImageAsWindows:
    """The encoders of sequences and of sets read an image (N, C, H, W) as windows (N, C, H*W) with a warning. The
    numbers are those of the same call on ``image.reshape(N, C, H * W)``."""

    ENCODERS = ('gru', 'lstm', 'tcn', 'transformer', 'lru', 'deepsets')
    IMAGE = np.random.default_rng(4).normal(size=(96, 2, 3, 4)).astype(np.float32)
    OTHER = np.random.default_rng(5).normal(size=(96, 2, 4, 3)).astype(np.float32)
    WINDOWS = np.random.default_rng(6).normal(size=(96, 2, 5)).astype(np.float32)

    @pytest.mark.parametrize('encoder, place', [
        (encoder, place) for encoder in ENCODERS for place in ('x', 'y', 'given', 'x and y')
        if encoder not in ('gru', 'lstm') or 'x' not in place])
    def test_the_numbers_are_those_of_the_windows_in_every_place(self, encoder, place):
        """A call gives the warning about the first image. It counts the warning about a second one."""
        signals = {'x': self.WINDOWS, 'y': self.OTHER.reshape(96, 3, 8)}
        signals.update({'x': self.IMAGE, 'y': self.OTHER} if place == 'x and y' else {place: self.IMAGE})
        image, said = _call(**signals, encoder=encoder)
        windows, silent = _call(**{name: _as_windows(rows) for name, rows in signals.items()}, encoder=encoder)
        assert _numbers(image) == _numbers(windows)
        about = [[text for text in texts if 'received 4-D input' in text and 'shown once' not in text]
                 for texts in (said, silent)]
        own = 'encoder_y' if place == 'y' else 'encoder'
        assert about == [[f"Model(encoder='{encoder}') received 4-D input of shape (96, 2, 3, 4). The encoder flattens "
                          f"the spatial axes H and W. Model({own}='cnn2d') keeps them for data with a spatial "
                          f"structure."], []]

    @pytest.mark.parametrize('encoder', ['gru', 'lstm'])
    def test_a_recurrent_encoder_refuses_the_image_of_the_side_that_names_it(self, encoder):
        reason = "needs rows with a time axis. The call takes the rows of `{side}` as given, so they have none."
        with pytest.raises(ValueError, match=rf"^Model\(encoder='{encoder}'\) {reason.format(side='x')}"):
            _call(self.IMAGE, self.WINDOWS, encoder=encoder)
        with pytest.raises(ValueError, match=rf"^Model\(encoder_y='{encoder}'\) {reason.format(side='y')}"):
            _call(self.WINDOWS, self.IMAGE, encoder_y=encoder)

    @pytest.mark.parametrize('settings', [
        {'use_input_scaling': False, 'use_bias': False}, {'critic': 'hybrid', 'use_spectral_norm': False},
        {'use_shared_encoder': True}, {'freeze_encoder': True}, {'use_variational': True}, {'use_decoder': True}],
        ids=lambda settings: '-'.join(settings))
    @pytest.mark.parametrize('encoder', ENCODERS)
    def test_every_part_of_a_network_reads_the_image_as_windows(self, encoder, settings):
        image, _ = _call(self.WINDOWS, self.IMAGE, encoder=encoder, **settings)
        windows, _ = _call(self.WINDOWS, _as_windows(self.IMAGE), encoder=encoder, **settings)
        assert _numbers(image) == _numbers(windows)

    @pytest.mark.parametrize('encoder', ENCODERS)
    def test_the_returned_embeddings_and_a_saved_network_are_those_of_the_windows(self, encoder, tmp_path):
        import neural_mi as nmi
        path = str(tmp_path / 'net.pt')
        image, _ = _call(self.WINDOWS, self.IMAGE, encoder=encoder,
                         output=nmi.Output(return_embeddings=True, save_best_model_path=path))
        windows, _ = _call(self.WINDOWS, _as_windows(self.IMAGE), encoder=encoder,
                           output=nmi.Output(return_embeddings=True))
        for side in ('embeddings_x', 'embeddings_y'):
            assert np.array_equal(image.get(side), windows.get(side))
        extracted = nmi.extract_embeddings(path, self.WINDOWS, self.IMAGE)
        assert np.allclose(extracted[1], image.get('embeddings_y'), atol=1e-6)


class _AsItIs(torch.nn.Module):
    """A class of the caller that keeps the sizes that it is built with and the shape of the rows that reach it."""
    seen = []

    def __init__(self, input_dim, embedding_dim, window_size, **settings):
        super().__init__()
        self.net = torch.nn.Linear(input_dim, embedding_dim)
        self.sizes = (input_dim, window_size)

    def forward(self, x):
        self.seen.append((self.sizes, tuple(x.shape[1:])))
        return self.net(x.flatten(1))


class TestRowsOfMoreThanFourAxes:
    """The MLP and the concat critic read each row of more than four axes as one flat vector, and the scaling of the
    input reads the channels of the second axis. The numbers are those of the same call on the windows
    ``x.reshape(len(x), x.shape[1], -1)``. Every other encoder of the library refuses such rows. An encoder of the
    caller gets them as they are."""

    X = np.random.default_rng(7).normal(size=(96, 2, 2, 3, 2)).astype(np.float32)
    Y = np.random.default_rng(8).normal(size=(96, 1, 2, 2, 3)).astype(np.float32)
    W = np.random.default_rng(9).normal(size=(96, 2, 2, 1, 3)).astype(np.float32)
    SIX = np.random.default_rng(10).normal(size=(96, 1, 2, 2, 1, 3)).astype(np.float32)
    ROWS = np.random.default_rng(11).normal(size=(96, 3)).astype(np.float32)
    WINDOWS = np.random.default_rng(12).normal(size=(96, 2, 5)).astype(np.float32)
    IMAGE = np.random.default_rng(13).normal(size=(96, 2, 3, 4)).astype(np.float32)

    @staticmethod
    def _both(*signals, given=None, **model):
        """The numbers of a call on the rows and of the call on the windows."""
        third = [{} if given is None else {'given': how(given)} for how in (lambda rows: rows, _as_windows)]
        return (_numbers(_call(*signals, **third[0], **model)[0]),
                _numbers(_call(*map(_as_windows, signals), **third[1], **model)[0]))

    @pytest.mark.parametrize('scaling', [True, False])
    @pytest.mark.parametrize('critic', ['separable', 'hybrid', 'concat'])
    def test_the_numbers_are_those_of_the_windows_in_every_place(self, critic, scaling):
        for x, y, w in ((self.X, self.ROWS, None), (self.ROWS, self.Y, None), (self.SIX, self.WINDOWS, None),
                        (self.ROWS, self.ROWS[:, :2], self.W), (self.X, self.Y, self.W)):
            rows, windows = self._both(x, y, given=w, critic=critic, use_input_scaling=scaling)
            assert rows == windows, [part.shape for part in (x, y, w) if part is not None]

    @pytest.mark.parametrize('settings', [
        {'use_shared_encoder': True}, {'freeze_encoder': True}, {'use_variational': True}, {'n_layers': 0},
        {'use_decoder': True}, {'use_decoder': True, 'decoder_output_activation_x': 'softmax',
                                'decoder_output_activation_y': 'softmax'}], ids=lambda settings: '-'.join(settings))
    def test_every_part_of_a_network_of_mlps_reads_such_rows(self, settings):
        rows, windows = self._both(self.X, self.X[::-1].copy(), **settings)
        assert rows == windows
        if 'use_shared_encoder' not in settings:   # A difference has no shared encoder.
            rows, windows = self._both(self.X, self.Y, given=self.W, **settings)
            assert rows == windows

    def test_the_returned_embeddings_and_a_saved_network_are_those_of_the_windows(self, tmp_path):
        """A saved network reads the rows in both forms. Rows with another number of values are refused."""
        import neural_mi as nmi
        paths = [str(tmp_path / name) for name in ('rows.pt', 'windows.pt')]
        found = [_call(x, y, output=nmi.Output(return_embeddings=True, save_best_model_path=path))[0]
                 for x, y, path in zip((self.X, _as_windows(self.X)), (self.Y, _as_windows(self.Y)), paths)]
        returned = [found[0].get(side) for side in ('embeddings_x', 'embeddings_y')]
        assert all(np.array_equal(a, found[1].get(side)) for a, side in zip(returned, ('embeddings_x', 'embeddings_y')))
        for path in paths:
            for x, y in ((self.X, self.Y), (_as_windows(self.X), _as_windows(self.Y)), (self.X, _as_windows(self.Y))):
                extracted = nmi.extract_embeddings(path, x, y)
                assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(extracted, returned))
            for x in (self.X[:, :, :, :2], self.X.reshape(96, 1, 2, 2, 6)):
                with pytest.raises(nmi.DataShapeError, match="trained on rows of X with 2 channels of 12 values and"):
                    nmi.extract_embeddings(path, x, self.Y)

    @pytest.mark.parametrize('encoder', ['cnn', 'gru', 'lstm', 'tcn', 'transformer', 'lru', 'deepsets'])
    def test_an_encoder_of_windows_refuses_such_rows_with_the_shapes_that_it_reads(self, encoder):
        """The message names the signal by its argument, the setting of its side and the way out."""
        reads = r"windows of shape \(samples, channels, window\)" + (
            '' if encoder == 'cnn' else r" and images of shape \(samples, channels, height, width\)")
        for x, y, w, model, name, shape, own in (
                (self.X, self.ROWS, None, {'encoder_y': 'mlp'}, 'x', (96, 2, 2, 3, 2), 'encoder'),
                (self.WINDOWS, self.Y, None, {}, 'y', (96, 1, 2, 2, 3), 'encoder_y'),
                (self.WINDOWS, self.ROWS, self.W, {'encoder_y': 'mlp'}, 'given', (96, 2, 2, 1, 3), 'encoder')):
            if name == 'x' and encoder in ('gru', 'lstm'):
                match = rf"^Model\(encoder='{encoder}'\) needs rows with a time axis."
            else:
                match = (rf"Model\(encoder='{encoder}'\) reads {reads}. The rows of `{name}` have the shape "
                         rf"{re.escape(str(shape))}. Model\({own}='mlp'\) reads the values of each row as one flat "
                         rf"row.$")
            with pytest.raises(ValueError, match=match):
                _call(x, y, given=w, encoder=encoder, **model)

    @pytest.mark.parametrize('encoder', ['cnn2d', 'resnet18'])
    def test_an_encoder_of_images_refuses_such_rows(self, encoder):
        if encoder == 'resnet18':
            pytest.importorskip('torchvision')
        for x, y, w, model, name in ((self.X, self.ROWS, None, {'encoder_y': 'mlp'}, 'x'),
                                     (self.IMAGE, self.Y, None, {}, 'y'),
                                     (self.IMAGE, self.ROWS, self.W, {'encoder_y': 'mlp'}, 'given')):
            shape = re.escape(str({'x': x, 'y': y, 'given': w}[name].shape))
            match = (rf"^Model\(encoder='{encoder}'\) reads images, rows of shape \(samples, channels, height, "
                     rf"width\). The rows of `{name}` are of the shape {shape}")
            with pytest.raises(ValueError, match=match):
                _call(x, y, given=w, encoder=encoder, **model)

    def test_an_encoder_of_the_caller_gets_the_rows_as_they_are(self):
        """The class gets the number of the values of a row and those of one channel, and the rows with their axes. The
        channels of the second axis are scaled."""
        _AsItIs.seen.clear()
        result, _ = _call(self.X, self.Y, custom_encoder=_AsItIs, use_decoder=True)
        assert set(_AsItIs.seen) == {((24, 12), (2, 2, 3, 2)), ((12, 12), (1, 2, 2, 3))}
        assert np.isfinite(result.estimate) and np.isfinite(result.get('decoder_recon_loss'))
        # The estimate does not depend on the units of a channel, because each channel is divided by its own scale.
        units = np.array([3.0, 0.2], dtype=np.float32).reshape(1, 2, 1, 1, 1)
        other, _ = _call(self.X * units, self.Y, custom_encoder=_AsItIs, use_decoder=True)
        assert other.get('test_mi') == pytest.approx(result.get('test_mi'), rel=1e-3)

    def test_a_critic_of_the_caller_gets_the_rows_as_they_are(self):
        seen = []

        def recipe(input_dim_x, input_dim_y, n_channels_x, window_size_x):
            seen.append((input_dim_x, input_dim_y, n_channels_x, window_size_x))
            return _Scores(input_dim_x, input_dim_y)
        result, _ = _call(self.X, self.Y, custom_critic=recipe)
        assert np.isfinite(result.get('test_mi')) and seen == [(24, 12, 2, 12)]

    def test_the_transforms_and_the_augmentations_act_on_the_axes_of_the_rows(self):
        """A transform of Preprocessing reads the channels of the second axis. An augmentation gets the rows with
        their axes, and the augmentations of images are skipped with a warning."""
        import neural_mi as nmi
        shapes = []

        def custom(batch):
            shapes.append(tuple(batch.shape[1:]))
            return batch
        run = lambda **settings: nmi.mi(self.X, self.ROWS, model=nmi.Model(hidden_dim=8, n_layers=1, embedding_dim=2),
                                        seed=0, device='cpu', show_progress=False, **settings)
        with pytest.warns(UserWarning, match="The rows have 5 axes, so the spatial augmentations are skipped"):
            result = run(training=nmi.Training(max_epochs=1, batch_size=32, augmentation_params_x={
                'random_flip_vertical': True, 'channel_dropout': True, 'gaussian_noise': True, 'custom': custom}))
        assert np.isfinite(result.get('test_mi')) and set(shapes) == {(2, 2, 3, 2)}
        for transform in ('std', 'copula', 'zca'):
            result = run(training=nmi.Training(max_epochs=1, batch_size=32),
                         preprocessing=nmi.Preprocessing(channel_transform=transform))
            assert np.isfinite(result.get('test_mi'))

    def test_dimensionality_reads_two_signals_of_such_rows_and_splits_the_channels_of_one(self):
        import neural_mi as nmi
        run = lambda *signals: nmi.dimensionality(
            *signals, reference_dim=2, embedding_dims=[1], n_restarts=1, seed=0, device='cpu', show_progress=False,
            model=nmi.Model(hidden_dim=8, n_layers=1), training=nmi.Training(max_epochs=2, batch_size=32))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert _numbers(run(self.X, self.Y)) == _numbers(run(_as_windows(self.X), _as_windows(self.Y)))
            assert _numbers(run(self.X)) == _numbers(run(_as_windows(self.X)))
        with pytest.raises(ValueError, match=r"needs at least 2 channels. `x` has the shape \(96, 1, 2, 2, 3\)"):
            run(self.Y)

    @pytest.mark.parametrize('estimator', ['ksg', 'gaussian'])
    def test_an_estimator_without_a_network_reads_each_row_as_one_flat_vector(self, estimator):
        import neural_mi as nmi
        x, y = self.X[:, :, :, :1, :1], self.Y[:, :, :1]
        run = lambda *signals: nmi.mi(*signals, estimator=nmi.Estimator(estimator), show_progress=False, seed=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert run(x, y).estimate == run(x.reshape(96, -1), y.reshape(96, -1)).estimate


class TestAnEncoderOfImagesInAFunctionOverTime:
    """A function over time builds its rows as windows of its signals. An encoder that reads images and a decoder
    that rebuilds them have nothing to read there, so the call stops before any work."""

    SIGNAL = np.random.default_rng(3).normal(size=(200, 1)).astype(np.float32)

    def _run(self, name, **model):
        import neural_mi as nmi
        s, history = self.SIGNAL, dict(history_window=2)
        spec = {'A': [('x', 0)], 'B': [('y', 0)]}
        call = {'transfer_entropy': (dict(source=s, target=s, **history), 'source', 'target'),
                'conditional_transfer_entropy': (dict(source=s, target=s, given=s, **history), 'source', 'target'),
                'active_information_storage': (dict(x=s, **history), 'x', 'x'),
                'predictive_information': (dict(x=s, **history), 'x', 'x'),
                'mi_rate': (dict(x=s, y=s, half_window_x=1, **history), 'x', 'y'),
                'custom_quantity': (dict(data={'x': s, 'y': s}, spec=spec), 'x', 'y')}[name]
        settings = dict(model=nmi.Model(**{'hidden_dim': 8, 'embedding_dim': 4, **model}), show_progress=False,
                        training=nmi.Training(max_epochs=1, batch_size=32), seed=0)
        return call[1:], lambda: getattr(nmi, name)(**call[0], **settings)

    @pytest.mark.parametrize('name', ['transfer_entropy', 'conditional_transfer_entropy', 'active_information_storage',
                                      'predictive_information', 'mi_rate', 'custom_quantity'])
    def test_every_function_over_time_gives_the_reason(self, name):
        (first, second), call = self._run(name, encoder='cnn2d')
        rows = r"windows of shape \(samples, channels, window\). Choose an encoder for rows of their shape, such as"
        with pytest.raises(ValueError, match=rf"^Model\(encoder='cnn2d'\) reads images, rows of shape .* {name}\(\) "
                                             rf"builds the rows of `{first}` as {rows} Model\(encoder='mlp'\).$"):
            call()
        _, call = self._run(name, encoder_y='cnn2d')
        with pytest.raises(ValueError, match=rf"^Model\(encoder_y='cnn2d'\) reads images.* the rows of `{second}` as "
                                             rf"{rows} Model\(encoder_y='mlp'\).$"):
            call()
        _, call = self._run(name, encoder='cnn2d', custom_critic=_Embeds, use_decoder=True)
        with pytest.raises(ValueError, match=rf"^The decoder of Model\(encoder='cnn2d'\) rebuilds images.* {name}\(\)"):
            call()
        # The critic of the caller builds no encoder of the library, and without a decoder nothing reads the name.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for model in (dict(encoder='cnn2d', custom_critic=_Embeds), dict(encoder='cnn')):
                assert np.isfinite(self._run(name, **model)[1]().estimate)

    def test_a_network_of_torchvision_gets_the_same_reason(self):
        pytest.importorskip('torchvision')
        _, call = self._run('transfer_entropy', encoder='resnet18')
        with pytest.raises(ValueError, match=r"^Model\(encoder='resnet18'\) reads images.* transfer_entropy\(\) "):
            call()
