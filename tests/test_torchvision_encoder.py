"""The networks of torchvision as values of ``encoder``, and the two switches that load and freeze an encoder.

``Model(encoder='resnet18')`` builds a network of torchvision with an MLP head (``TorchvisionEncoder``), and the
whole network trains. ``use_pretrained_weights=True`` loads its default weights. ``freeze_encoder=True`` keeps an
encoder fixed while a head on top of it trains (``FrozenEncoder``), for every encoder. A Y side with an encoder of
its own has the switches ``use_pretrained_weights_y`` and ``freeze_encoder_y``. No test downloads weights.
"""
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

import neural_mi as nmi
from neural_mi import Model, Split, Training
from neural_mi.models import embeddings
from neural_mi.models.embeddings import ENCODERS, FrozenEncoder, TorchvisionEncoder
from neural_mi.models.factory import build_critic

needs_torchvision = pytest.mark.skipif(not embeddings.torchvision_names(), reason="torchvision not installed")


def _images(n, channels, size, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, channels, size, size)).astype(np.float32),
            rng.standard_normal((n, channels, size, size)).astype(np.float32))


def _critic(**settings):
    """A separable critic of images of 3 channels and 16x16 pixels on X and of 2 numbers on Y."""
    params = {'input_dim_x': 3 * 16 * 16, 'n_channels_x': 3, 'input_dim_y': 2, 'n_channels_y': 2,
              'embedding_dim': 4, 'hidden_dim': 8, 'n_layers': 1, 'encoder': 'mlp', 'encoder_y': 'mlp',
              'use_input_scaling': False, **settings}
    return build_critic('separable', params)


def _encoder(net):
    """The encoder behind the wrappers of a side of a critic."""
    while not isinstance(net, (FrozenEncoder, TorchvisionEncoder)) and hasattr(net, 'encoder'):
        net = net.encoder
    return net


def _steps(critic, x, y, n=2):
    """``n`` steps of an optimizer on the scores of the critic, in training mode."""
    critic.train()
    optimizer = torch.optim.SGD([p for p in critic.parameters() if p.requires_grad], lr=0.1)
    for _ in range(n):
        optimizer.zero_grad()
        scores, _ = critic(x, y)
        scores.diagonal().mean().backward()
        optimizer.step()


def _state(module):
    """Copies of the parameters and buffers of ``module``, the BatchNorm statistics among them."""
    return {name: tensor.detach().clone() for name, tensor in
            list(module.named_parameters()) + list(module.named_buffers())}


def _unchanged(before, module):
    after = _state(module)
    return [name for name, value in before.items() if not torch.equal(value, after[name])]


@needs_torchvision
class TestTheNetworks:
    def test_no_name_of_torchvision_is_a_name_of_the_table_of_encoders(self):
        assert not set(embeddings.torchvision_names()) & set(ENCODERS)

    def test_every_name_of_the_library_and_of_torchvision_passes_the_check(self):
        from neural_mi.validation import check_encoders
        for name in [*ENCODERS, *embeddings.torchvision_names()]:
            check_encoders({'encoder': name, 'encoder_y': name, 'critic': 'separable'}, 'estimate')

    def test_a_name_of_torchvision_selects_the_torchvision_encoder(self):
        assert embeddings.encoder_class('resnet18') is TorchvisionEncoder
        assert embeddings.encoder_class('mlp') is ENCODERS['mlp']
        assert embeddings.encoder_class('no_such_network') is None

    def test_the_network_trains_by_default(self):
        """With encoder='resnet18' a parameter of the network changes after one training step."""
        torch.manual_seed(0)
        critic = _critic(encoder='resnet18')
        network = _encoder(critic.encoder).backbone
        assert all(p.requires_grad for p in network.parameters())
        before = _state(network)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _steps(critic, torch.randn(6, 3, 16, 16), torch.randn(6, 2), n=1)
        assert _unchanged(before, network)

    def test_pretrained_weights_load_the_default_weights(self, monkeypatch):
        """use_pretrained_weights=True passes weights='DEFAULT' to get_model. The patch builds the network without
        weights, so nothing is downloaded."""
        import torchvision.models as models
        asked = []
        get_model = models.get_model

        def patched(name, **kwargs):
            asked.append((name, kwargs.get('weights')))
            return get_model(name, weights=None)

        monkeypatch.setattr(models, 'get_model', patched)
        _critic(encoder='resnet18', use_pretrained_weights=True)
        _critic(encoder='resnet18')
        assert asked == [('resnet18', 'DEFAULT'), ('resnet18', None)]

    def test_a_call_on_images_raises_no_warning_about_the_spatial_dimensions(self):
        x, y = _images(40, 3, 16, 16)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.mi(x, y, split=Split(split_method='random'),
                   model=Model(encoder='resnet18', embedding_dim=4, hidden_dim=8, n_layers=1),
                   training=Training(max_epochs=1, batch_size=20), seed=0, show_progress=False)
        texts = [str(w.message) for w in caught]
        assert not [t for t in texts if 'flattens the spatial axes' in t], texts
        assert [t for t in texts if 'resizes them to 224x224' in t], texts

    def test_images_of_another_size_are_resized_with_a_warning(self):
        encoder = TorchvisionEncoder(3, 16, 8, 2, network='resnet18')
        with pytest.warns(UserWarning, match="The images are 64x64. The encoder resizes them to 224x224 by "
                                             "bilinear interpolation before the network 'resnet18' of torchvision "
                                             "reads them") as caught:
            out = encoder(torch.randn(4, 3, 64, 64))
        assert out.shape == (4, 8)
        assert torch.isfinite(out).all()
        # Raised in forward, which torch calls, and still named at this line.
        assert caught[0].filename == __file__

    @pytest.mark.parametrize('network', ['googlenet', 'inception_v3', 'maxvit_t', 'vit_b_32'])
    def test_a_network_whose_layers_do_not_run_in_order_runs_its_own_forward(self, network):
        """Their children cannot run one after another, so the encoder runs the network without its head."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            encoder = TorchvisionEncoder(1, 8, 4, 1, network=network)
            out = encoder.train()(torch.randn(2, 1, 32, 32))
        assert out.shape == (2, 4) and torch.isfinite(out).all()
        frozen = FrozenEncoder(encoder, 4, 8, 1).train()
        assert not any(m.training for m in frozen.encoder.backbone.modules())

    def test_a_frozen_network_of_torchvision_says_which_parts_train(self):
        from neural_mi.validation import check_encoders
        with pytest.warns(UserWarning, match=r"Model\(encoder='resnet18'\) is frozen with random weights. Only its MLP head "
                                             "trains, with a channel adapter where the images need one. "
                                             r"Model\(use_pretrained_weights=True\) loads its trained weights."):
            check_encoders({'encoder': 'resnet18', 'freeze_encoder': True, 'critic': 'separable'}, 'estimate')

    def test_images_of_224x224_are_not_resized(self):
        encoder = TorchvisionEncoder(3, 16, 8, 1, network='resnet18')
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            encoder(torch.randn(2, 3, 224, 224))


@needs_torchvision
class TestFrozenNetworks:
    def test_a_frozen_network_keeps_its_weights_and_its_batchnorm_statistics(self):
        """freeze_encoder=True keeps the network of torchvision fixed and in eval mode. The channel adapter and
        the head train."""
        torch.manual_seed(0)
        critic = _critic(encoder='resnet18', freeze_encoder=True, n_channels_x=1, input_dim_x=16 * 16)
        frozen = _encoder(critic.encoder)
        assert isinstance(frozen, FrozenEncoder)
        network = frozen.encoder.backbone
        norms = [m for m in network.modules() if isinstance(m, nn.BatchNorm2d)]
        assert norms
        before, adapter = _state(network), frozen.encoder._channel_adapt.weight.detach().clone()
        head = _state(frozen.encoder.head)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _steps(critic, torch.randn(6, 1, 16, 16), torch.randn(6, 2))
        assert not any(bn.training for bn in norms)
        assert not any(p.requires_grad for p in network.parameters())
        assert not _unchanged(before, network)
        assert not torch.equal(adapter, frozen.encoder._channel_adapt.weight)
        assert _unchanged(head, frozen.encoder.head)
        # The frozen network adds no second head: its own head trains on top of it.
        assert frozen.head is None


class _UserEncoder(nn.Module):
    """An encoder of the user, with a BatchNorm layer."""
    def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
                                 nn.ReLU(), nn.Linear(hidden_dim, embedding_dim))

    def forward(self, x):
        return self.net(x.flatten(1))


class TestFrozenEncoders:
    @pytest.mark.parametrize('form', [{'encoder': 'mlp', 'norm_layer': 'batch'}, {'custom_encoder': _UserEncoder}])
    def test_a_frozen_encoder_keeps_its_parameters_and_statistics_and_its_head_trains(self, form):
        torch.manual_seed(0)
        critic = build_critic('separable', {'input_dim_x': 6, 'n_channels_x': 6, 'input_dim_y': 2, 'n_channels_y': 2,
                                            'embedding_dim': 4, 'hidden_dim': 8, 'n_layers': 1, 'encoder_y': 'mlp',
                                            'use_input_scaling': False, 'freeze_encoder': True, **form})
        frozen = _encoder(critic.encoder)
        assert isinstance(frozen, FrozenEncoder)
        norms = [m for m in frozen.encoder.modules() if isinstance(m, nn.BatchNorm1d)]
        assert norms
        before, head = _state(frozen.encoder), _state(frozen.head)
        _steps(critic, torch.randn(16, 6), torch.randn(16, 2))
        assert not _unchanged(before, frozen.encoder)
        assert _unchanged(head, frozen.head)

    def test_freeze_encoder_y_freezes_the_encoder_of_y_only(self):
        critic = build_critic('separable', {'input_dim_x': 6, 'n_channels_x': 6, 'input_dim_y': 2, 'n_channels_y': 2,
                                            'embedding_dim': 4, 'hidden_dim': 8, 'n_layers': 1, 'encoder_y': 'mlp',
                                            'freeze_encoder_y': True})
        assert isinstance(_encoder(critic.encoder_y), FrozenEncoder)
        assert not any(isinstance(m, FrozenEncoder) for m in critic.encoder.modules())

    def test_a_y_side_without_an_encoder_of_its_own_follows_x(self):
        critic = build_critic('separable', {'input_dim_x': 6, 'n_channels_x': 6, 'input_dim_y': 2, 'n_channels_y': 2,
                                            'embedding_dim': 4, 'hidden_dim': 8, 'n_layers': 1,
                                            'freeze_encoder': True})
        assert isinstance(_encoder(critic.encoder), FrozenEncoder)
        assert isinstance(_encoder(critic.encoder_y), FrozenEncoder)

    def test_a_shared_encoder_is_frozen_once(self):
        critic = build_critic('separable', {'input_dim_x': 6, 'n_channels_x': 6, 'input_dim_y': 6, 'n_channels_y': 6,
                                            'embedding_dim': 4, 'hidden_dim': 8, 'n_layers': 1,
                                            'use_shared_encoder': True, 'freeze_encoder': True})
        assert _encoder(critic.encoder) is _encoder(critic.encoder_y)

    @pytest.mark.parametrize('form', [{'encoder': 'mlp', 'norm_layer': 'batch'}, {'custom_encoder': _UserEncoder}])
    def test_the_branches_of_a_term_of_a_difference_stay_and_their_head_trains(self, form):
        """The joint term of a conditional MI has one branch for X and one for the third signal. A head joins them."""
        torch.manual_seed(0)
        critic = build_critic('separable', {'input_dim_x': (6, 3), 'n_channels_x': (6, 3), 'input_dim_y': 2,
                                            'n_channels_y': 2, 'embedding_dim': 4, 'hidden_dim': 8, 'n_layers': 1,
                                            'encoder_y': 'mlp', 'use_input_scaling': False, 'freeze_encoder': True,
                                            'difference_term': True, **form})
        frozen = _encoder(critic.encoder)
        assert isinstance(frozen, FrozenEncoder) and frozen.head is None
        branched = frozen.encoder
        assert len(branched.branches) == 2
        before, head = _state(branched.branches), _state(branched.head)
        _steps(critic, (torch.randn(16, 6), torch.randn(16, 3)), torch.randn(16, 2))
        assert not _unchanged(before, branched.branches)
        assert _unchanged(head, branched.head)

    @pytest.mark.parametrize('form', [{'encoder': 'mlp'}, {'custom_encoder': _UserEncoder}])
    def test_a_conditional_call_with_a_frozen_encoder_runs(self, form):
        rng = np.random.default_rng(0)
        x, w = rng.standard_normal((300, 3)), rng.standard_normal((300, 1))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.conditional_mi(x, x + 0.5 * rng.standard_normal((300, 3)), given=w,
                                        model=Model(freeze_encoder=True, hidden_dim=16, embedding_dim=4, **form),
                                        training=Training(max_epochs=3), seed=0, show_progress=False)
        assert np.isfinite(result.estimate)

    @pytest.mark.parametrize('form', [{'encoder': 'mlp'}, {'custom_encoder': _UserEncoder}])
    def test_a_call_with_a_frozen_encoder_runs(self, form):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((300, 3))
        y = x + 0.5 * rng.standard_normal((300, 3))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.mi(x, y, model=Model(freeze_encoder=True, hidden_dim=16, embedding_dim=4, **form),
                            training=Training(max_epochs=3), seed=0, show_progress=False)
        assert np.isfinite(result.estimate)


class TestMessages:
    def _call(self, **model):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((200, 3))
        return nmi.mi(x, x + rng.standard_normal((200, 3)), model=Model(hidden_dim=16, embedding_dim=4, **model),
                      training=Training(max_epochs=2), seed=0, show_progress=False)

    def test_pretrained_weights_for_an_encoder_without_weights_stop_before_any_training(self):
        with pytest.raises(ValueError, match=r"Model\(use_pretrained_weights=True\) loads the trained weights of a "
                                             r"network of torchvision, such as Model\(encoder='resnet18'\). Model\(encoder='mlp'\) has "
                                             r"no weights to load."):
            self._call(use_pretrained_weights=True)

    def test_pretrained_weights_for_a_class_of_the_user_stop(self):
        with pytest.raises(ValueError, match=r"Model\(custom_encoder=_UserEncoder\) has no weights to load. A class of your "
                                             "own loads its own weights when it is built."):
            self._call(custom_encoder=_UserEncoder, use_pretrained_weights=True)

    def test_pretrained_weights_of_y_are_checked_on_the_encoder_of_y(self):
        with pytest.raises(ValueError, match=r"Model\(use_pretrained_weights_y=True\).*Model\(encoder_y='gru'\) has no "
                                             r"weights to load"):
            self._call(encoder_y='gru', use_pretrained_weights_y=True)

    def test_a_frozen_encoder_with_random_weights_warns(self):
        with pytest.warns(UserWarning, match=r"Model\(encoder='mlp'\) is frozen with random weights. Only the head on top "
                                             r"of it trains. Model\(use_pretrained_weights=True\) loads"):
            self._call(freeze_encoder=True)

    def test_a_frozen_class_of_the_user_does_not_warn(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self._call(custom_encoder=_UserEncoder, freeze_encoder=True)
        assert not [w for w in caught if 'random weights' in str(w.message)]

    def test_an_estimator_without_a_network_skips_the_checks_of_the_switches(self):
        """Nothing is built, so the switches are only unread and neither stop nor warn about random weights."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((200, 3))
        for model in (Model(use_pretrained_weights=True), Model(freeze_encoder=True)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                nmi.mi(x, x + rng.standard_normal((200, 3)), estimator=nmi.Estimator('ksg'), model=model,
                       show_progress=False)
            texts = [str(w.message) for w in caught]
            assert not [t for t in texts if 'random weights' in t]
            assert [t for t in texts if "Estimator('ksg') trains no network" in t]

    def test_a_grid_of_estimators_without_a_network_skips_the_checks_of_the_switches(self):
        """Each configuration of a grid is checked with its own estimator."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((200, 3))
        result = nmi.mi(x, x + rng.standard_normal((200, 3)), model=Model(use_pretrained_weights=True),
                        sweep_grid={'estimator': ['ksg', 'gaussian']}, show_progress=False)
        assert len(result.dataframe) == 2

    def test_the_head_of_a_frozen_encoder_reads_the_settings_of_an_mlp(self):
        """A GRU reads no activation, and the MLP head on top of a frozen GRU does."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((600, 2)).cumsum(0)
        y = np.roll(x, 1, axis=0) + rng.standard_normal((600, 2))
        model = Model(encoder='gru', freeze_encoder=True, n_layers=1, hidden_dim=8, embedding_dim=4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.mi(x, y, window_size=5, model=Model(**{**vars(model), 'activation': 'gelu', 'dropout': 0.2}),
                   training=Training(max_epochs=1), seed=0, show_progress=False)
            nmi.mi(x, y, window_size=5, model=model, sweep_grid={'activation': ['relu', 'gelu']},
                   training=Training(max_epochs=1), seed=0, show_progress=False)
        assert not [w for w in caught if 'no effect' in str(w.message)]

    def test_a_class_that_declares_weights_and_takes_no_switch_leaves_it_unread(self):
        class Declared(_UserEncoder):
            has_pretrained_weights = True
        with pytest.warns(UserWarning, match=r"Model\(use_pretrained_weights=...\) \(applies to"):
            self._call(custom_encoder=Declared, use_pretrained_weights=True)

    def test_the_switches_of_y_without_an_encoder_of_y_are_unread(self):
        with pytest.warns(UserWarning, match=r"Model\(freeze_encoder_y=...\) \(applies to a Y side with an encoder of its own, "
                                             r"set by Model\(encoder_y=...\) or Model\(custom_encoder_y=...\)\)"):
            self._call(freeze_encoder_y=True)

    @needs_torchvision
    def test_an_unknown_encoder_names_the_encoders_of_the_library_and_torchvision(self):
        with pytest.raises(ValueError, match=r"nmi.Model\(encoder=...\) must be an encoder of the library \('mlp', "
                                             r".* or a network of torchvision. It is 'no_such_encoder'. Every "
                                             r"classification network of torchvision is accepted as well. "
                                             r"torchvision.models.list_models\(module=torchvision.models\)"):
            self._call(encoder='no_such_encoder')

    def test_a_name_of_torchvision_without_torchvision_names_the_extra(self, monkeypatch):
        monkeypatch.setattr(embeddings, 'torchvision_names', lambda: ())
        with pytest.raises(ValueError, match=r"accepted once torchvision is installed with pip install "
                                             r"\"neural_mi\[vision\]\""):
            self._call(encoder='resnet18')
