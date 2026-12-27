"""Model(use_input_scaling=...) removes the units and the offset of an encoder's input by the training rows.

'auto', the default, scales each stream as its kind asks (data.processors.SCALING_OF_KIND), one scale per unit:
each channel of a continuous stream, or of rows passed in built already, by its own mean and spread; spike
counts centred neuron by neuron and divided by one spread for the whole stream; spike times divided by one
root mean square for the whole stream, with the padding left in place. A categorical stream is left as it is.
An encoder without biases is not centred, and one that reads a padding value (DeepSets) keeps it. 'none'
scales no input. The statistics are buffers of the network: fitted from the training rows before the first
epoch, saved with the network and applied by ``extract_embeddings``.
"""
import warnings

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.defaults import BASE_PARAMS_SCHEMA
from neural_mi.models.embeddings import ChannelScaling, InputScaling
from neural_mi.models.factory import build_critic


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2)).astype(np.float32)
    return x, (x + 0.7 * rng.standard_normal((n, 2))).astype(np.float32)


def _estimate(x, y, **model):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return nmi.mi(x, y, model=nmi.Model(hidden_dim=16, embedding_dim=4, **model),
                      training=nmi.Training(max_epochs=4, batch_size=64), show_progress=False, seed=0, n_workers=1)


def _params(**overrides):
    params = {k: v['default'] for k, v in BASE_PARAMS_SCHEMA.items() if 'default' in v}
    params.update(input_dim_x=6, input_dim_y=6, n_channels_x=2, n_channels_y=2, hidden_dim=8, embedding_dim=4,
                  use_input_scaling=True, input_scaling_x=('channel',), input_scaling_y='channel')
    params.update(overrides)
    return params


def _saved(tmp_path, x, y, name, window_size=None, **model):
    """The state dict and build settings of the network a run saves."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(x, y, window_size=window_size, model=nmi.Model(hidden_dim=8, embedding_dim=4, **model),
                        training=nmi.Training(max_epochs=2, batch_size=64, use_random_window_offset=False), show_progress=False,
                        seed=0, n_workers=1, output=nmi.Output(save_best_model_path=str(tmp_path / name)))
    saved = torch.load(result.repeats['model_path'].iloc[0], weights_only=False)
    return saved['state_dict'], saved['build_params']


def _spikes(f=1.0, n=300, seed=0):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.uniform(0, n, 2 * n)) * f for _ in range(2)]


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

def test_how_each_kind_of_stream_is_scaled():
    from neural_mi.data.processors import stream_kind_of, stream_scaling
    assert BASE_PARAMS_SCHEMA['use_input_scaling']['default'] is True
    assert stream_kind_of(None) == stream_kind_of('continuous') == 'continuous'
    assert stream_kind_of('spike', {'bin_size': 0.01}) == 'spike_counts'
    assert stream_kind_of('spike', {'window_size': 1.0}) == 'spike_times'
    assert stream_kind_of('categorical') == 'categorical'
    assert stream_scaling(True, 'continuous') == stream_scaling(True, None) == 'channel'
    assert stream_scaling(True, 'spike_counts') == 'counts' and stream_scaling(True, 'spike_times') == 'times'
    assert stream_scaling(True, 'categorical') is None and stream_scaling(True, 'mixed') is None
    assert stream_scaling(False, 'continuous') is None


def test_channel_mode_centres_and_scales_each_channel():
    x = torch.randn(500, 3, 4) * torch.tensor([1.0, 10.0, 1000.0]).view(1, 3, 1) + 5
    scaler = ChannelScaling(3, 'channel')
    scaler.fit(x)
    z = scaler(x)
    assert torch.allclose(z.mean(dim=(0, 2)), torch.zeros(3), atol=1e-4)
    assert torch.allclose(z.std(dim=(0, 2)), torch.ones(3), atol=1e-2)


def test_counts_mode_keeps_the_neurons_relative_scales():
    rates = torch.tensor([0.1, 2.0, 8.0]).view(1, 3, 1)
    x = torch.poisson(rates.expand(2000, 3, 10))
    scaler = ChannelScaling(3, 'counts')
    scaler.fit(x)
    z = scaler(x)
    assert torch.allclose(z.mean(dim=(0, 2)), torch.zeros(3), atol=1e-4)
    assert len(set(scaler.scale.tolist())) == 1                   # one scale for the whole stream
    spread = z.std(dim=(0, 2))
    assert spread[0] < 0.3 < spread[1] < spread[2]                # a quiet neuron stays quiet


def test_times_mode_keeps_the_padding_and_does_not_centre():
    t = torch.rand(1000, 4, 6) * 1000.0
    t[t < 400] = 0.0
    scaler = ChannelScaling(4, 'times', empty=0.0)
    scaler.fit(t)
    z = scaler(t)
    assert torch.equal(z == 0, t == 0) and bool((scaler.shift == 0).all())
    assert len(set(scaler.scale.tolist())) == 1
    real = t != 0
    assert float((z[real] ** 2).mean().sqrt()) == pytest.approx(1.0, rel=1e-4)


def test_data_in_tiny_units_are_scaled_and_a_constant_channel_is_not():
    rng = np.random.default_rng(0)
    x = torch.as_tensor(np.c_[rng.standard_normal(500) * 1e-12, np.full(500, 3e-12)][:, :, None])
    scaler = ChannelScaling(2)
    scaler.fit(x)
    assert scaler.scale[0] == pytest.approx(1e-12, rel=0.1) and scaler.scale[1] == 1.0
    assert scaler.shift[1] == pytest.approx(3e-12)


@pytest.mark.parametrize('dtype', [torch.float64, torch.float32])
@pytest.mark.parametrize('value', [0.1, 0.3, 0.7, 5.0])
def test_a_channel_of_one_value_keeps_a_scale_of_one_whatever_its_value(value, dtype):
    """A centred channel of one value does not vary, so it keeps a scale of 1. In 64 bits the arithmetic gives such a
    channel a standard deviation above zero for many values. The channel is alone, beside noise of the scale 1 or
    beside noise of the scale 1e-9. The channel that varies keeps its standard deviation as its scale."""
    noise = torch.as_tensor(np.random.default_rng(0).standard_normal(2000))
    column = torch.full((2000,), value, dtype=torch.float64)
    for columns in ([column], [column, noise], [column, 1e-9 * noise]):
        x = torch.stack(columns, dim=1).to(dtype)[:, :, None]
        scaler = ChannelScaling(len(columns))
        scaler.fit(x)
        assert scaler.scale[0] == 1.0 and scaler.shift[0] == pytest.approx(value)
        if len(columns) == 2:
            assert float(scaler.scale[1]) == pytest.approx(float(x[:, 1].double().std()), rel=1e-5)


# ---------------------------------------------------------------------------
# Building the networks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('overrides, where', [
    ({}, 'encoders'), ({'critic': 'concat'}, 'concat'), ({'encoder': 'gru'}, 'encoders'),
    ({'difference_term': True, 'n_channels_x': (1, 1), 'input_dim_x': (3, 3),
      'input_scaling_x': ('channel', 'channel')}, 'encoders')])
def test_every_encoder_and_the_concat_critic_scale_their_input(overrides, where):
    critic = build_critic(overrides.get('critic', 'separable'), _params(**overrides))
    if where == 'concat':
        assert all(isinstance(s, InputScaling) for s in critic.scaling)
    else:
        assert isinstance(critic.embedding_net_x, InputScaling) and isinstance(critic.embedding_net_y, InputScaling)


def test_each_stream_decides_for_itself():
    """The parts of a pair X decide apart, and a part made of streams of different kinds is left as it is."""
    from neural_mi.data.processors import side_scaling
    params = {'_scaled_streams': {'x': 'channel', 'w': 'times', 'y': 'channel'}}
    assert side_scaling(params, ('x', 'w'), 'y') == (('channel', 'times'), 'channel')
    assert side_scaling(params, (('y', 'w'),), 'y') == ((None,), 'channel')    # a part made of two streams
    critic = build_critic('separable', _params(difference_term=True, n_channels_x=(1, 1), input_dim_x=(3, 3),
                                               input_scaling_x=('channel', None)))
    scalers = critic.embedding_net_x.scalers
    assert isinstance(scalers[0], ChannelScaling) and isinstance(scalers[1], torch.nn.Identity)


def test_an_encoder_without_biases_is_not_centred():
    critic = build_critic('separable', _params(use_bias=False))
    assert not critic.embedding_net_x.scalers[0].centre and not critic.embedding_net_y.scalers[0].centre
    assert build_critic('separable', _params()).embedding_net_x.scalers[0].centre


@pytest.mark.parametrize('custom', [False, True])
def test_deepsets_scales_spike_times_and_keeps_its_padding(custom):
    """An encoder that reads a padding value, DeepSets or a class of its own that takes padding_value,
    reads spike times: its input is scaled as spike times, whatever the stream recorded."""
    from neural_mi.models.embeddings import DeepSets

    class MyDeepSets(DeepSets):
        pass
    params = _params(**({} if custom else {'encoder': 'deepsets'}))
    critic = build_critic('separable', params, MyDeepSets if custom else None)
    for net in (critic.embedding_net_x, critic.embedding_net_y):
        scaler = net.scalers[0]
        assert isinstance(net, InputScaling) and scaler.mode == 'times' and scaler.empty == 0.0
        assert not scaler.centre


@pytest.mark.parametrize('model', ['cnn', 'cnn2d', 'gru', 'lstm', 'lru', 'tcn', 'transformer'])
def test_an_encoder_that_does_not_name_the_padding_value_is_scaled_as_its_stream_asks(model):
    """Only an encoder that names padding_value reads a padding value. An encoder whose constructor takes
    **kwargs names none, so its continuous input is centred and scaled by channel. Scaled as spike times, without
    centring, an offset or one loud channel would break its estimate."""
    params = _params(encoder=model, input_dim_x=32, input_dim_y=32, n_channels_x=2, n_channels_y=2)
    if model == 'cnn2d':
        params.update(input_dim_x=32, input_dim_y=32, input_height_x=4, input_width_x=4, input_height_y=4,
                      input_width_y=4)
    critic = build_critic('separable', params)
    for net in (critic.embedding_net_x, critic.embedding_net_y):
        assert net.scalers[0].mode == 'channel' and net.scalers[0].centre


def test_each_side_of_a_shared_encoder_has_statistics_of_its_own():
    """The two sides share the encoder's weights, and each side's input is scaled by its own rows, even when
    their windows differ in length."""
    from neural_mi.models.critics import fit_input_scaling
    for variational in (False, True):
        critic = build_critic('separable', _params(use_shared_encoder=True, encoder='cnn',
                                                   use_variational=variational))
        net_x, net_y = critic.embedding_net_x, critic.embedding_net_y
        if variational:
            assert net_y.mu_head is net_x.mu_head
            net_x, net_y = net_x.base_encoder, net_y.base_encoder
        assert net_x.encoder is net_y.encoder and net_x.scalers[0] is not net_y.scalers[0]
        x, y = torch.randn(64, 2, 5), 50 * torch.randn(64, 2, 7)
        fit_input_scaling(critic, x, y)
        assert bool((net_y.scalers[0].scale > 10 * net_x.scalers[0].scale).all())


# ---------------------------------------------------------------------------
# Through the call
# ---------------------------------------------------------------------------

def test_the_default_scales_a_continuous_stream_and_none_scales_nothing(tmp_path):
    x, y = _data()
    state, built = _saved(tmp_path, x, y, 'default.pt')
    assert 'embedding_net_x.scalers.0.shift' in state and 'embedding_net_y.scalers.0.shift' in state
    assert built['use_input_scaling'] is True and built['input_scaling_x'] == ('channel',)
    assert built['input_scaling_y'] == 'channel'
    state, built = _saved(tmp_path, x, y, 'none.pt', use_input_scaling=False)
    assert not any('scalers' in key for key in state) and built['input_scaling_x'] == (None,)


def test_spike_rows_take_one_scale_for_the_stream(tmp_path):
    state, built = _saved(tmp_path, nmi.Spikes(_spikes()), nmi.Spikes(_spikes()), 'times.pt', window_size=1.0)
    assert built['input_scaling_x'] == ('times',)
    assert bool((state['embedding_net_x.scalers.0.shift'] == 0).all())
    assert len(set(state['embedding_net_x.scalers.0.scale'].tolist())) == 1
    state, built = _saved(tmp_path, nmi.Spikes(_spikes(), bin_size=0.1), nmi.Spikes(_spikes(), bin_size=0.1),
                          'counts.pt', window_size=1.0)
    assert built['input_scaling_x'] == ('counts',)
    assert len(set(state['embedding_net_x.scalers.0.scale'].tolist())) == 1


def test_the_statistics_are_fitted_saved_and_applied_on_rebuild(tmp_path):
    x, y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(x * 1e3 + 5, y, model=nmi.Model(hidden_dim=8, embedding_dim=4),
                        training=nmi.Training(max_epochs=2, batch_size=64), show_progress=False, seed=0, n_workers=1,
                        output=nmi.Output(save_best_model_path=str(tmp_path / 'net.pt')))
    path = result.repeats['model_path'].iloc[0]
    state = torch.load(path, weights_only=False)['state_dict']
    shift, scale = state['embedding_net_x.scalers.0.shift'], state['embedding_net_x.scalers.0.scale']
    assert torch.allclose(shift, torch.full((2,), 5.0), atol=150) and bool((scale > 500).all())
    zx, _ = nmi.extract_embeddings(path, x[:8, :, None] * 1e3 + 5, y[:8, :, None])
    assert np.isfinite(zx).all() and np.abs(zx).max() < 1e3


def test_an_estimate_does_not_depend_on_the_units():
    """Tiny units and large offsets as well: the variance floor is relative, and the statistics are fitted in
    double precision."""
    x, y = _data()
    unit = _estimate(x, y).estimate
    for f, offset in ((1e3, 0.0), (1e-12, 0.0), (1.0, 300.0)):
        assert _estimate(x * f + offset, y * f + offset).estimate == pytest.approx(unit, abs=1e-3), (f, offset)


def test_spike_times_read_the_same_in_any_unit():
    """Spike times in seconds and in milliseconds give the same rows once each stream is divided by its root
    mean square, so the estimates agree."""
    readings = []
    for f in (1.0, 1000.0):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            readings.append(nmi.mi(nmi.Spikes(_spikes(f)), nmi.Spikes(_spikes(f)), window_size=1.0 * f,
                                   model=nmi.Model(hidden_dim=8, embedding_dim=4),
                                   training=nmi.Training(max_epochs=3, batch_size=64, use_random_window_offset=False),
                                   show_progress=False, seed=0, n_workers=1).estimate)
    assert readings[1] == pytest.approx(readings[0], abs=1e-3)


def test_binned_spikes_enter_as_counts():
    from neural_mi.data import create_dataset
    rng = np.random.default_rng(0)
    spikes = [np.sort(rng.uniform(0, 20, 200)) for _ in range(2)]
    dataset = create_dataset(nmi.Spikes(spikes, bin_size=0.01), window_size=1.0)
    values = dataset.x_data if hasattr(dataset, 'x_data') else dataset.data
    values = values.numpy()
    assert np.allclose(values, np.round(values)) and values.max() < 10


def test_a_named_quantity_agrees_with_run_about_scaling():
    """Under False its data check warns about rows far from unit scale, and by default it leaves the scale to
    the encoders, whose estimate then does not depend on the units, as the call does."""
    x, y = _data()
    for scaling, warns in ((False, True), (None, False)):
        model = nmi.Model(hidden_dim=16, embedding_dim=4, use_input_scaling=scaling)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            large = nmi.mi(x * 1e3, y * 1e3, window_size=1, model=model, show_progress=False, seed=0,
                                         training=nmi.Training(max_epochs=4, batch_size=64))
        assert any('typical scale' in str(w.message) for w in caught) == warns, scaling
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        unit = nmi.mi(x, y, window_size=1, model=nmi.Model(hidden_dim=16, embedding_dim=4),
                                    training=nmi.Training(max_epochs=4, batch_size=64), show_progress=False, seed=0)
    assert large.estimate == pytest.approx(unit.estimate, abs=1e-3)
