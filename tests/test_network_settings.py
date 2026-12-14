"""Every Model setting reaches every network the library builds that has the part it names.

Each built-in encoder declares the settings it reads (``BaseEncoder.settings``),
and the MLPs built around the encoders (the hybrid head, the concat network,
the branched head, the pretrained backbone's head) read the MLP settings. A
setting that no network of the call reads warns.
"""
import warnings

import numpy as np
import pytest

from neural_mi.validation import check_values
import torch.nn as nn

import neural_mi as nmi
from neural_mi.defaults import BASE_PARAMS_SCHEMA
from neural_mi.models.factory import build_critic


def _params(**overrides):
    params = {k: v['default'] for k, v in BASE_PARAMS_SCHEMA.items() if 'default' in v}
    # These tests read the encoders themselves. The scaling in front of them has tests of its own
    # (test_input_scaling.py).
    params.update(input_dim_x=6, input_dim_y=6, n_channels_x=2, n_channels_y=2, hidden_dim=8,
                  embedding_dim=4, n_layers=2, use_input_scaling=False)
    params.update(overrides)
    return params


def _modules(net, kind):
    return [m for m in net.modules() if isinstance(m, kind)]


def _spectral(net):
    return [m for m in net.modules() if isinstance(m, nn.Linear) and hasattr(m, 'weight_orig')]


class TestTheHeadsReadTheMLPSettings:

    @pytest.mark.parametrize('critic', ['hybrid', 'concat'])
    def test_hybrid_head_and_concat_network(self, critic):
        on = build_critic(critic, _params(dropout=0.3, norm_layer='layer', use_spectral_norm=True))
        off = build_critic(critic, _params(use_spectral_norm=False))
        head = on.decision_head if critic == 'hybrid' else on.embedding_net
        assert _modules(head, nn.Dropout) and _modules(head, nn.LayerNorm) and _spectral(head)
        assert not _spectral(off.decision_head if critic == 'hybrid' else off.embedding_net)

    def test_branched_head_over_a_recurrent_branch(self):
        params = _params(encoder='gru', input_dim_x=6, n_channels_x=2, difference_term=True,
                         dropout=0.3, norm_layer='layer', use_spectral_norm=False)
        head = build_critic('separable', params).embedding_net_x.head
        assert _modules(head, nn.Dropout) and _modules(head, nn.LayerNorm) and not _spectral(head)


class TestTheEncodersReadTheirSettings:

    @pytest.mark.parametrize('model, kind', [('tcn', nn.Dropout), ('transformer', nn.Dropout)])
    def test_dropout_reaches_tcn_and_transformer(self, model, kind):
        net = build_critic('separable', _params(encoder=model, dropout=0.0)).embedding_net_x
        assert all(m.p == 0.0 for m in _modules(net, kind))
        net = build_critic('separable', _params(encoder=model, dropout=0.25)).embedding_net_x
        assert {m.p for m in _modules(net, kind)} == {0.25}

    def test_dropout_reaches_a_stacked_recurrent_encoder(self):
        net = build_critic('separable', _params(encoder='gru', dropout=0.25, n_layers=2)).embedding_net_x
        assert net.gru.dropout == 0.25
        net = build_critic('separable', _params(encoder='gru', dropout=0.25, n_layers=1)).embedding_net_x
        assert net.gru.dropout == 0.0

    @pytest.mark.parametrize('model', ['mlp', 'cnn', 'gru', 'lstm', 'lru', 'tcn', 'transformer', 'deepsets'])
    def test_norm_layer_reaches_every_encoder(self, model):
        """The MLP and convolutional encoders normalise each hidden layer, DeepSets the hidden layer of rho,
        and the recurrent and attention encoders the features that the readout maps to the embedding."""
        def count(kind, norm):
            return len(_modules(build_critic('separable', _params(encoder=model, norm_layer=norm))
                                .embedding_net_x, kind))
        assert count(nn.BatchNorm1d, 'none') == 0 < count(nn.BatchNorm1d, 'batch')
        assert count(nn.LayerNorm, 'none') < count(nn.LayerNorm, 'layer')

    def test_norm_layer_reaches_the_cnn2d_encoder(self):
        from neural_mi.models.embeddings import CNN2D
        assert not _modules(CNN2D(1, 8, 4, 2), nn.LayerNorm)
        assert len(_modules(CNN2D(1, 8, 4, 2, norm_layer='layer'), nn.LayerNorm)) == 3

    def test_a_custom_class_gets_the_settings_it_names(self):
        seen = {}

        class Custom(nn.Module):
            def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers, norm_layer=None, kernel_size=3):
                super().__init__()
                seen.update(norm_layer=norm_layer, kernel_size=kernel_size)
                self.net = nn.Linear(input_dim, embedding_dim)

            def forward(self, x):
                return self.net(x.reshape(x.shape[0], -1))

        build_critic('separable', _params(custom_encoder=Custom, norm_layer='batch', kernel_size=5))
        assert seen == {'norm_layer': 'batch', 'kernel_size': 5}


class TestTheActivationReachesEveryRectifiedLayer:
    """Model(activation=...) sets every rectified hidden layer: in the encoders that have one, the MLP heads
    and the decoders that mirror the encoders. The GRU and LSTM cells and the LRU block keep their own."""

    ARMS = (('leaky_relu', nn.LeakyReLU), ('relu', nn.ReLU))

    @staticmethod
    def _rectifiers(net):
        return {type(m) for m in net.modules() if isinstance(m, (nn.ReLU, nn.LeakyReLU))}

    def test_the_default_is_leaky_relu(self):
        assert BASE_PARAMS_SCHEMA['activation']['default'] == 'leaky_relu'

    @pytest.mark.parametrize('model', ['mlp', 'cnn', 'tcn', 'transformer', 'deepsets'])
    def test_every_encoder_with_rectified_layers(self, model):
        for name, kind in self.ARMS:
            critic = build_critic('separable', _params(encoder=model, activation=name))
            assert self._rectifiers(critic) == {kind}, (model, name)

    def test_the_cnn2d_encoder(self):
        from neural_mi.models.embeddings import CNN2D
        for name, kind in self.ARMS:
            assert self._rectifiers(CNN2D(1, 8, 4, 2, activation=name)) == {kind}

    @pytest.mark.parametrize('critic', ['hybrid', 'concat'])
    def test_the_mlp_heads(self, critic):
        for name, kind in self.ARMS:
            built = build_critic(critic, _params(encoder='gru', activation=name))
            assert self._rectifiers(built.decision_head if critic == 'hybrid' else built.embedding_net) == {kind}

    def test_the_branched_head(self):
        for name, kind in self.ARMS:
            params = _params(encoder='gru', difference_term=True, activation=name)
            assert self._rectifiers(build_critic('separable', params).embedding_net_x.head) == {kind}

    @pytest.mark.parametrize('model', ['mlp', 'cnn', 'cnn2d', 'tcn', 'transformer'])
    def test_the_decoders(self, model):
        from neural_mi.models.decoders import build_decoder
        for name, kind in self.ARMS:
            decoder = build_decoder(model, 4, 8, 2, 16, n_layers=2, output_activation='linear', kernel_size=3,
                                    n_heads=4, dropout=0.0, activation=name, height=4, width=4)
            assert self._rectifiers(decoder) == {kind}, (model, name)


class TestASettingNoNetworkReadsWarns:

    @staticmethod
    def _messages(mode='estimate', **model):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((200, 2, 3)).astype(np.float32)
        y = (x + rng.standard_normal(x.shape)).astype(np.float32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.mi(x, y, model=nmi.Model(**{'hidden_dim': 8, 'embedding_dim': 4, **model}),
                   training=nmi.Training(max_epochs=1, batch_size=64), show_progress=False, seed=0)
        return [str(w.message) for w in caught if 'no effect' in str(w.message)]

    def test_spectral_norm_on_a_recurrent_separable_critic(self):
        messages = self._messages(encoder='gru', use_spectral_norm=False)
        assert messages and 'Model(use_spectral_norm=...) (applies to' in messages[0]

    def test_a_hybrid_head_reads_it(self):
        assert self._messages(encoder='gru', use_spectral_norm=False, critic='hybrid') == []

    def test_dropout_on_a_single_recurrent_layer(self):
        messages = self._messages(encoder='gru', dropout=0.2, n_layers=1)
        assert messages and 'n_layers=1' in messages[0]
        assert self._messages(encoder='gru', dropout=0.2, n_layers=2) == []

    def test_norm_layer_on_a_recurrent_separable_critic_is_read(self):
        assert self._messages(encoder='gru', norm_layer='layer') == []

    def test_the_activation_on_a_recurrent_encoder(self):
        messages = self._messages(encoder='lstm', activation='relu')
        assert messages and 'Model(activation=...) (applies to' in messages[0]

    def test_the_concat_critic_builds_no_encoder(self):
        messages = self._messages(critic='concat', encoder='cnn', kernel_size=5)
        assert messages and 'kernel_size' in messages[0] and 'encoder' in messages[0]


class TestAnMLPWithoutAHiddenLayerReadsOnlyTheBias:
    """``n_layers=0`` builds an MLP of one linear layer. It has a bias and none of the parts that the other
    MLP settings name, so a call that sets one of them for such a network says that the setting has no
    effect."""

    # Two values of each MLP setting. A network reads a setting when the two values build different networks.
    VALUES = {'use_spectral_norm': (False, True), 'dropout': (0.0, 0.5), 'norm_layer': (None, 'layer'),
              'use_bias': (False, True), 'activation': ('relu', 'tanh'), 'use_linear_path': (False, True)}
    messages = staticmethod(TestASettingNoNetworkReadsWarns._messages)

    @staticmethod
    def _built(net):
        return repr(net), len(_spectral(net))

    @pytest.mark.parametrize('depth', [0, 1, 2])
    def test_the_rule_agrees_with_the_network_that_is_built(self, depth):
        from neural_mi.models.embeddings import MLP
        assert set(self.VALUES) == set(MLP.settings)
        for name, (first, second) in self.VALUES.items():
            differs = (self._built(MLP(6, 8, 4, depth, **{name: first}))
                       != self._built(MLP(6, 8, 4, depth, **{name: second})))
            assert MLP.reads(name, depth) == differs, (name, depth)

    def test_a_list_of_widths_sets_the_depth(self):
        from neural_mi.models.embeddings import MLP
        assert _modules(MLP(6, [8, 8], 4, 0, dropout=0.5), nn.Dropout)

    def test_each_setting_that_the_linear_encoder_does_not_read_is_named(self):
        messages = self.messages(n_layers=0, dropout=0.2, norm_layer='layer', use_spectral_norm=False,
                                 activation='tanh', use_linear_path=False)
        assert len(messages) == 1
        for name in ('dropout', 'norm_layer', 'use_spectral_norm', 'activation', 'use_linear_path'):
            assert f"Model({name}=...) (applies to" in messages[0]
        assert ('an MLP without a hidden layer (Model(n_layers=0)) is one linear layer and reads only '
                'Model(use_bias=...)') in messages[0]

    @pytest.mark.parametrize('model', [dict(n_layers=0), dict(n_layers=0, use_bias=False),
                                       dict(n_layers=1, dropout=0.2),
                                       dict(n_layers=0, hidden_dim=[8, 8], dropout=0.2),
                                       dict(n_layers=0, n_layers_y=1, dropout=0.2)],
                             ids=['alone', 'bias', 'one hidden layer', 'a list of widths', 'Y has a hidden layer'])
    def test_a_call_whose_settings_are_read_is_quiet(self, model):
        assert self.messages(**model) == []

    def test_the_hybrid_head_reads_the_settings_of_a_head(self):
        messages = self.messages(critic='hybrid', n_layers=0, dropout=0.2, use_linear_path=False)
        assert len(messages) == 1
        assert 'Model(use_linear_path=...) (applies to' in messages[0] and 'Model(dropout=...) (applies to' not in messages[0]

    def test_the_concat_network_is_built_at_the_depth_of_the_call(self):
        built = build_critic('concat', _params(n_layers=0, dropout=0.3, norm_layer='layer'))
        layers = [type(m) for m in built.embedding_net.modules()
                  if not list(m.children()) and not isinstance(m, nn.Sequential)]
        assert layers == [nn.Linear]
        # The helper sets embedding_dim, which the concat critic does not read, so every call here warns.
        messages = self.messages(critic='concat', n_layers=0, dropout=0.2)
        assert 'Model(dropout=...) (applies to' in messages[0] and 'Model(n_layers=0)' in messages[0]
        assert 'dropout' not in self.messages(critic='concat', n_layers=1, dropout=0.2)[0]

    def test_the_head_of_a_difference_term_reads_the_settings_of_a_head(self):
        from neural_mi.validation import _unread_settings
        params = _params(n_layers=0, difference_term=True, dropout=0.3)
        assert _modules(build_critic('separable', params).embedding_net_x.head, nn.Dropout)
        assert _unread_settings('estimate', nmi.Model(n_layers=0, dropout=0.3), None, several_terms=True) == []
        named = [names for names, _ in _unread_settings('estimate', nmi.Model(n_layers=0, use_linear_path=False),
                                                         None, several_terms=True)]
        assert named == [['use_linear_path']]

    def test_a_grid_over_a_setting_that_the_linear_encoder_does_not_read_is_refused(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((200, 2)).astype(np.float32)
        y = (x + rng.standard_normal(x.shape)).astype(np.float32)
        quick = dict(training=nmi.Training(max_epochs=1, batch_size=64), show_progress=False, seed=0)
        with pytest.raises(ValueError, match="sweep_grid varies 'dropout', but nothing in this call reads"):
            nmi.mi(x, y, model=nmi.Model(n_layers=0), sweep_grid={'dropout': [0.1, 0.3]}, **quick)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.mi(x, y, model=nmi.Model(hidden_dim=8, embedding_dim=4),
                            sweep_grid={'dropout': [0.1, 0.3], 'n_layers': [0, 1]}, **quick)
        assert len(result.dataframe) == 4


class TestADepthOfZeroForYIsAValue:
    """``n_layers_y=0`` asks for a linear encoder on Y. Only an unset ``n_layers_y`` takes the depth of X."""

    def test_the_y_encoder_is_linear(self):
        built = build_critic('separable', _params(n_layers=2, n_layers_y=0))
        # X has two hidden layers, its readout and its linear path.
        assert len(_modules(built.embedding_net_x, nn.Linear)) == 4
        assert len(_modules(built.embedding_net_y, nn.Linear)) == 1

    def test_an_unset_depth_takes_the_depth_of_x(self):
        built = build_critic('separable', _params(n_layers=1))
        assert len(_modules(built.embedding_net_x, nn.Linear)) == 3
        assert len(_modules(built.embedding_net_y, nn.Linear)) == 3

    def test_a_negative_depth_is_refused(self):
        x = np.zeros((50, 2), dtype=np.float32)
        with pytest.raises(ValueError, match=r"nmi.Model\(n_layers_y=...\) must be a whole number of at least 0. It is "
                                             r"-1."):
            nmi.mi(x, x, model=nmi.Model(n_layers_y=-1), training=nmi.Training(max_epochs=1), show_progress=False)

    def test_an_encoder_that_cannot_be_linear_names_the_settings_of_its_side(self):
        with pytest.raises(ValueError, match=r"Model\(n_layers_y=0\) builds a linear encoder.*encoder_y='gru'"):
            build_critic('separable', _params(encoder_y='gru', n_layers_y=0))
        with pytest.raises(ValueError, match=r"Model\(n_layers=0\) builds a linear encoder.*encoder='gru'"):
            build_critic('separable', _params(encoder='gru', n_layers=0))

    def test_the_settings_warning_names_the_depth_of_y(self):
        from neural_mi.validation import _unread_settings
        # The CNN reads no dropout, and the linear encoder of Y has no hidden layer for it.
        model = nmi.Model(encoder='cnn', encoder_y='mlp', n_layers_y=0, dropout=0.2)
        (names, text), = _unread_settings('estimate', model, None)
        assert names == ['dropout'] and 'an MLP without a hidden layer (Model(n_layers_y=0))' in text


class TestAnEmptyListOfWidthsIsNoHiddenLayer:
    """``hidden_dim=[]`` asks for no hidden layer, as ``n_layers=0`` does. The MLP is then one linear layer,
    and the call says how it read the list."""

    @staticmethod
    def _logged(caplog, critic='separable', **overrides):
        import logging
        caplog.clear()
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            built = build_critic(critic, _params(**overrides))
        return built, caplog.text

    def test_both_encoders_are_the_linear_encoder_of_a_depth_of_zero(self, caplog):
        built, text = self._logged(caplog, hidden_dim=[])
        by_depth = build_critic('separable', _params(n_layers=0))
        for side in ('embedding_net_x', 'embedding_net_y'):
            assert repr(getattr(built, side)) == repr(getattr(by_depth, side))
            assert len(_modules(getattr(built, side), nn.Linear)) == 1
        assert ("hidden_dim=[] contains no width, so the encoders of X and Y have no hidden layer. Each is one "
                "linear layer, as n_layers=0 builds it.") in text

    def test_an_empty_list_for_y_is_a_value(self, caplog):
        built, text = self._logged(caplog, hidden_dim=[8, 8], hidden_dim_y=[])
        # X has two hidden layers, its readout and its linear path.
        assert len(_modules(built.embedding_net_x, nn.Linear)) == 4
        assert len(_modules(built.embedding_net_y, nn.Linear)) == 1
        assert ("hidden_dim_y=[] contains no width, so the encoder of Y has no hidden layer. It is one linear "
                "layer, as n_layers_y=0 builds it.") in text

    def test_widths_of_y_keep_its_hidden_layers(self, caplog):
        built, text = self._logged(caplog, hidden_dim=[], hidden_dim_y=[8])
        assert len(_modules(built.embedding_net_x, nn.Linear)) == 1
        assert len(_modules(built.embedding_net_y, nn.Linear)) == 3
        assert "hidden_dim=[] contains no width, so the encoder of X has no hidden layer. It is one" in text

    def test_a_list_with_a_width_is_quiet(self, caplog):
        _, text = self._logged(caplog, hidden_dim=[8])
        assert 'contains no width' not in text

    @pytest.mark.parametrize('model', ['cnn', 'tcn'])
    def test_an_encoder_that_cannot_be_linear_is_refused(self, model):
        window = dict(window_size_x=3, window_size_y=3)
        with pytest.raises(ValueError, match=rf"Model\(hidden_dim=\[\]\) builds a linear encoder.*encoder='{model}'"):
            build_critic('separable', _params(encoder=model, hidden_dim=[], **window))
        with pytest.raises(ValueError,
                           match=rf"Model\(hidden_dim_y=\[\]\) builds a linear encoder.*encoder_y='{model}'"):
            build_critic('separable', _params(encoder_y=model, hidden_dim_y=[], **window))

    def test_an_encoder_of_one_width_refuses_every_list(self):
        with pytest.raises(ValueError, match=r"takes one hidden width. Model\(hidden_dim=...\) is the list \[\]"):
            build_critic('separable', _params(encoder='gru', hidden_dim=[]))

    def test_the_hybrid_head_keeps_its_hidden_layer(self):
        built = build_critic('hybrid', _params(hidden_dim=[]))
        # The head takes its default width from the default of hidden_dim.
        widths = [m.out_features for m in _modules(built.decision_head, nn.Linear)]
        assert widths == [min(64, BASE_PARAMS_SCHEMA['hidden_dim']['default']), 1]

    def test_an_empty_list_for_the_hybrid_head_is_refused(self):
        """The head of the hybrid critic needs a hidden layer, so a call refuses an empty list of its widths before
        any work."""
        with pytest.raises(ValueError, match=r"nmi.Model\(hidden_dim_head=...\) must be a whole number of at least 1, a "
                                             r"list of one or more whole numbers of at least 1 or None. It is \[\]."):
            check_values(settings={'hidden_dim_head': []})

    def test_the_settings_warning_names_the_list(self):
        from neural_mi.validation import _unread_settings
        (names, text), = _unread_settings('estimate', nmi.Model(hidden_dim=[], dropout=0.2), None)
        assert names == ['dropout'] and 'an MLP without a hidden layer (Model(hidden_dim=[]))' in text
        model = nmi.Model(encoder='cnn', encoder_y='mlp', hidden_dim_y=[], dropout=0.2)
        (names, text), = _unread_settings('estimate', model, None)
        assert names == ['dropout'] and 'an MLP without a hidden layer (Model(hidden_dim_y=[]))' in text

    def test_a_call_runs_and_gives_the_estimate_of_a_depth_of_zero(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(200, 3)).astype(np.float32)
        y = (x + rng.normal(size=(200, 3))).astype(np.float32)
        fixed = dict(training=nmi.Training(max_epochs=2), seed=0, show_progress=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            by_list = nmi.mi(x, y, model=nmi.Model(hidden_dim=[]), **fixed)
            by_depth = nmi.mi(x, y, model=nmi.Model(n_layers=0), **fixed)
        assert by_list.estimate == by_depth.estimate

    def test_the_note_on_a_large_first_layer_counts_the_only_layer(self, caplog):
        _, text = self._logged(caplog, input_dim_x=1000, n_channels_x=1, hidden_dim=[], embedding_dim=600)
        assert 'The first layer of the encoder of X has 1000 inputs x embedding_dim=600' in text
        assert 'A shorter window_size, a smaller Model(embedding_dim=...)' in text


class TestADepthBesideAListOfWidthsWarns:
    """A network that takes a list of widths has one hidden layer for each width and does not read its depth.
    A call that sets a depth beside such a list warns. The warning names the network and says how to ask for
    that many layers of one width. The pairs are ``hidden_dim`` with ``n_layers``, the widths of Y with
    ``n_layers_y`` and ``hidden_dim_head`` with ``n_layers_head``."""

    @staticmethod
    def _run(grid=None, **model):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(200, 3)).astype(np.float32)
        y = (x + rng.normal(size=(200, 3))).astype(np.float32)
        sweep = dict(sweep_grid=grid) if grid else {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.mi(x, y, model=nmi.Model(**{'embedding_dim': 4, **model}),
                            training=nmi.Training(max_epochs=1, batch_size=64), show_progress=False, seed=0, **sweep)
        return result, [str(w.message) for w in caught if 'is a list, so' in str(w.message)]

    @staticmethod
    def _hidden(net, width):
        return len([m for m in _modules(net, nn.Linear) if m.out_features == width])

    def test_the_widths_of_x_beside_a_depth(self):
        assert self._run(hidden_dim=[32], n_layers=3)[1] == [
            "hidden_dim=[32] is a list, so the encoders of X and Y have one hidden layer for each of its widths "
            "and do not read n_layers=3. For 3 hidden layers of width 32, pass hidden_dim=32 and n_layers=3."]

    def test_the_widths_of_y_beside_its_depth(self):
        assert self._run(hidden_dim=[32], hidden_dim_y=[8], n_layers_y=3)[1] == [
            "hidden_dim_y=[8] is a list, so the encoder of Y has one hidden layer for each of its widths and "
            "does not read n_layers_y=3. For 3 hidden layers of width 8, pass hidden_dim_y=8 and n_layers_y=3."]

    def test_the_widths_of_x_that_y_takes_beside_the_depth_of_y(self):
        assert self._run(hidden_dim=[32, 32], n_layers_y=3)[1] == [
            "hidden_dim=[32, 32] is a list, so the encoder of Y has one hidden layer for each of its widths and "
            "does not read n_layers_y=3. For 3 hidden layers of width 32, pass hidden_dim_y=32 and n_layers_y=3."]

    def test_the_widths_of_the_hybrid_head_beside_its_depth(self):
        assert self._run(critic='hybrid', hidden_dim_head=[16], n_layers_head=3)[1] == [
            "hidden_dim_head=[16] is a list, so the head of the hybrid critic has one hidden layer for each of "
            "its widths and does not read n_layers_head=3. For 3 hidden layers of width 16, pass "
            "hidden_dim_head=16 and n_layers_head=3."]

    @pytest.mark.parametrize('model, depth', [
        (dict(hidden_dim=[32]), dict(n_layers=3)),
        (dict(hidden_dim=[32], hidden_dim_y=[8]), dict(n_layers_y=3)),
        (dict(hidden_dim=[32, 32]), dict(n_layers_y=3)),
        (dict(critic='hybrid', hidden_dim_head=[16]), dict(n_layers_head=3)),
    ], ids=['x', 'y', 'y_with_the_widths_of_x', 'head'])
    def test_the_estimate_is_the_estimate_of_the_list_alone(self, model, depth):
        alone, quiet = self._run(**model)
        beside, named = self._run(**model, **depth)
        assert quiet == [] and len(named) == 1
        assert beside.estimate == alone.estimate

    def test_the_call_that_the_warning_names_builds_the_layers(self):
        by_list = build_critic('hybrid', _params(hidden_dim=[32], n_layers=3, hidden_dim_y=[8], n_layers_y=3,
                                                 hidden_dim_head=[16], n_layers_head=3))
        named = build_critic('hybrid', _params(hidden_dim=32, n_layers=3, hidden_dim_y=8, n_layers_y=3,
                                               hidden_dim_head=16, n_layers_head=3))
        for net, width in (('embedding_net_x', 32), ('embedding_net_y', 8), ('decision_head', 16)):
            assert self._hidden(getattr(by_list, net), width) == 1
            assert self._hidden(getattr(named, net), width) == 3

    def test_a_depth_of_zero_names_the_empty_list(self):
        (text,) = self._run(hidden_dim=[32], n_layers=0)[1]
        assert text.endswith("do not read n_layers=0. For no hidden layer, pass the empty list hidden_dim=[].")
        (text,) = self._run(hidden_dim=[32, 32], n_layers_y=0)[1]
        assert text.endswith("does not read n_layers_y=0. For no hidden layer, pass the empty list hidden_dim_y=[].")

    def test_the_warning_names_the_network_that_takes_the_list(self):
        # Y has a width of its own and no depth of its own, so it reads the depth of X.
        (text,) = self._run(hidden_dim=[32], hidden_dim_y=16, n_layers=3)[1]
        assert "so the encoder of X has one hidden layer for each of its widths and does not read n_layers=3" in text
        built = build_critic('separable', _params(hidden_dim=[32], hidden_dim_y=16, n_layers=3))
        assert self._hidden(built.embedding_net_y, 16) == 3
        (text,) = self._run(critic='concat', hidden_dim=[32], n_layers=3)[1]
        assert "so the network of critic='concat' has one hidden layer for each of its widths" in text

    def test_each_depth_is_named_for_its_own_network(self):
        of_x, of_y = self._run(hidden_dim=[32], n_layers=3, n_layers_y=4)[1]
        assert "the encoder of X has" in of_x and "does not read n_layers=3" in of_x
        assert "the encoder of Y has" in of_y and "pass hidden_dim_y=32 and n_layers_y=4" in of_y

    @pytest.mark.parametrize('model', [
        dict(hidden_dim=[32]),
        dict(hidden_dim=[32, 32], n_layers=2),
        dict(hidden_dim=[32, 32], n_layers_y=2),
        dict(hidden_dim=32, n_layers=3),
        dict(hidden_dim=16, hidden_dim_y=[8], n_layers=3),
        dict(critic='hybrid', hidden_dim_head=[16, 16], n_layers_head=2),
        dict(critic='hybrid', hidden_dim_head=16, n_layers_head=3),
    ], ids=['no_depth', 'the_depth_of_the_list', 'the_depth_of_the_list_for_y', 'one_width', 'x_reads_the_depth',
            'the_depth_of_the_list_for_the_head', 'one_width_for_the_head'])
    def test_a_call_whose_depths_are_read_is_quiet(self, model):
        assert self._run(**model)[1] == []

    def test_every_configuration_of_a_grid_is_judged(self):
        (text,) = self._run(grid={'n_layers': [1, 3]}, hidden_dim=[32])[1]
        assert "do not read n_layers=3" in text
        (text,) = self._run(grid={'hidden_dim': [[32], [32, 32]]}, n_layers=2)[1]
        assert text.startswith("hidden_dim=[32] is a list") and "do not read n_layers=2" in text

    def test_a_network_that_reads_the_pair_in_its_own_way_is_not_judged(self):
        from neural_mi.validation import warn_depths_beside_a_list

        def named(**over):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                warn_depths_beside_a_list(_params(hidden_dim=[32], n_layers=3, **over), None, {'n_layers'})
            return [str(w.message) for w in caught]

        assert len(named()) == 1
        # A custom encoder and a custom critic read the list and the depth as they like.
        assert named(custom_encoder=nn.Module) == []
        assert named(custom_critic=nn.Module) == []
        # An encoder that takes one width refuses the list when it is built.
        assert named(encoder='gru') == []
        with pytest.raises(ValueError, match=r"takes one hidden width. Model\(hidden_dim=...\) is the list \[32\]"):
            build_critic('separable', _params(encoder='gru', hidden_dim=[32], n_layers=3))


class TestTheNoteOnALargeFirstLayer:
    """A first embedding layer larger than Model(warn_first_layer_parameters_above=...) is noted at the info level."""

    def test_the_setting_sets_the_size_noted(self, caplog):
        import logging
        params = _params(input_dim_x=1000, input_dim_y=6, n_channels_x=1, hidden_dim=600)
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            build_critic('separable', params)
        assert 'The first layer of the encoder of X has' in caplog.text
        assert 'more than Model(warn_first_layer_parameters_above=500000)' in caplog.text
        caplog.clear()
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            build_critic('separable', {**params, 'warn_first_layer_parameters_above': 10 ** 6})
        assert 'The first layer of the encoder of X has' not in caplog.text
