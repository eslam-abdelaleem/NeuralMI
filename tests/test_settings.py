# tests/test_settings.py
"""The settings of a call: their names, their values and the settings that a call does not read.

A wrong name or a wrong value stops the call before any work. The message says what the call takes. A setting that
the call does not read gives a warning.
"""
import dataclasses
import inspect

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.defaults import BASE_PARAMS_SCHEMA
from neural_mi.models.critics import CRITICS
from neural_mi.models.decoders import DECODERS
from neural_mi.models.embeddings import ENCODERS
from neural_mi.training.trainer import Trainer
from tests.helpers import FAST, GAUSSIAN, KSG, noisy_copy, quietly, spike_trains, with_warnings

X, Y = noisy_copy(n=300)
GROUPS = [nmi.Model, nmi.Training, nmi.Evaluation, nmi.Split, nmi.Output, nmi.Preprocessing]


def refusal(error, call, *args, **kwargs):
    with pytest.raises(error) as refused:
        call(*args, **kwargs)
    return str(refused.value)


class TestTheNames:
    def test_a_misspelled_name_gets_the_near_one(self):
        assert 'Did you mean `hidden_dim`?' in refusal(TypeError, nmi.Model, hiden_dim=3)
        assert 'Did you mean `seed`?' in refusal(TypeError, nmi.mi, X, Y, sed=0)

    def test_a_name_in_the_wrong_place_gets_its_place(self):
        assert 'training=nmi.Training(batch_size=...)' in refusal(TypeError, nmi.Model, batch_size=3)
        assert 'model=nmi.Model(hidden_dim=...)' in refusal(TypeError, nmi.mi, X, Y, hidden_dim=3)
        assert 'training=' in refusal(TypeError, nmi.mi, X, Y, model=nmi.Training())

    @pytest.mark.parametrize('given', [{'model': {'hidden_dim': 8}}, {'rigorous': {'n_chunks': [1, 2]}},
                                       {'estimator': 'ksg'}], ids=lambda g: next(iter(g)))
    def test_a_group_in_another_form_gets_the_call_to_write(self, given):
        name = next(iter(given))
        assert f'{name}=nmi.{name.capitalize()}(' in refusal(TypeError, nmi.mi, X, Y, **given)

    @pytest.mark.parametrize('group', GROUPS, ids=lambda g: g.__name__)
    def test_each_group_is_empty_until_the_caller_sets_a_value(self, group):
        """The defaults stand in one place, so a group has the values of the caller alone."""
        assert group().settings() == {}
        names = {field.name for field in dataclasses.fields(group)}
        assert names - {'channel_transform', 'time_transform'} <= set(BASE_PARAMS_SCHEMA)

    def test_they_follow_one_grammar(self):
        """A switch starts with a verb. A threshold that only warns is ``warn_..._above`` or ``warn_..._below``."""
        verbs = ('use_', 'drop_', 'return_', 'track_', 'show_', 'rotate_', 'convert_', 'freeze_', 'equalize_',
                 'gaussianize')
        for name, entry in BASE_PARAMS_SCHEMA.items():
            assert entry.get('type') is not bool or name.startswith(verbs) or name == 'verbose', name
            assert name.startswith('warn_') == name.endswith(('_above', '_below')), name


class TestTheValues:
    @pytest.mark.parametrize('given, words', [
        (dict(model=nmi.Model(hidden_dim=-3)), r'nmi.Model\(hidden_dim=...\) must be a whole number of at least 1'),
        (dict(model=nmi.Model(hidden_dim=2.5)), 'It is 2.5'),
        (dict(model=nmi.Model(use_decoder='yes')), 'must be True or False'),
        (dict(model=nmi.Model(encoder='mpl')), "'mlp', 'cnn'"),
        (dict(training=nmi.Training(learning_rate=float('nan'))), 'must be a finite number'),
        (dict(split=nmi.Split(train_fraction=1.5)), 'above 0.0 and below 1.0'),
        (dict(split=nmi.Split(test_indices=range(100))), 'are used together'),
        (dict(output=nmi.Output(units='bytes')), "'bits' or 'nats'"),
        (dict(window_size=0), 'window_size=... must be a number above 0.0'),
        (dict(window_size=4, step_size=2, step_fraction=0.5), 'both write the step'),
        (dict(step_size=2), 'without window_size'), (dict(n_repeats=0), 'whole number of at least 1'),
        (dict(device='gpu'), "'cpu', 'cuda' or 'mps'"), (dict(verbose=3), 'True or False or None')],
        ids=lambda v: v if isinstance(v, str) else ' ')
    def test_a_value_that_no_call_can_use_stops_with_what_it_takes(self, given, words):
        with pytest.raises((TypeError, ValueError), match=words):
            nmi.mi(X, Y, **{**dict(show_progress=False), **given})

    def test_a_number_of_numpy_is_a_number(self):
        model = nmi.Model(embedding_dim=np.int64(4), hidden_dim=np.int32(16), n_layers=1)
        assert quietly(nmi.mi, X, Y, **{**FAST, 'model': model}).estimate == quietly(nmi.mi, X, Y, **FAST).estimate

    def test_an_array_without_an_axis_is_one_value(self):
        """``np.load`` returns a saved number as such an array. It is no list of values."""
        five = np.array(5)
        for name in ('window_size', 'step_size', 'step_fraction', 'lag'):
            given = {'window_size': 4, name: five} if name.startswith('step') else {name: five}
            assert f'{name}=... must be a number' in refusal(TypeError, nmi.mi, X, Y, **given, **GAUSSIAN)
        for name in ('history_window', 'future_window'):
            given = {'history_window': 2, 'future_window': 2, name: five}
            assert f'{name}=...) must be a whole number' in refusal(TypeError, nmi.predictive_information, X,
                                                                    **given, **GAUSSIAN)
        assert 'must be a number' in refusal(TypeError, nmi.mi, nmi.Continuous(X, sample_rate=five), Y, window_size=2,
                                             **GAUSSIAN)
        assert 'the call has no window_size' in refusal(ValueError, nmi.mi, nmi.Continuous(X, sample_rate=five), Y,
                                                        **GAUSSIAN)
        for given in (five, [5, 6]):
            assert 'create_dataset(window_size=...) must be a number' in refusal(
                TypeError, nmi.data.create_dataset, X, window_size=given)

    def test_a_list_of_widths_gives_each_layer_its_own(self):
        model = nmi.Model(hidden_dim=[8, 6], embedding_dim=4)
        assert np.isfinite(quietly(nmi.mi, X, Y, **{**FAST, 'model': model}).estimate)
        _, texts = with_warnings(nmi.mi, X, Y, **{**FAST, 'model': nmi.Model(hidden_dim=[8, 6], n_layers=3)})
        assert any('do not read n_layers=3' in text for text in texts)


class TestASettingThatTheCallDoesNotRead:
    @pytest.mark.parametrize('given, name', [
        (dict(model=nmi.Model(hidden_dim=8), **KSG), 'Model(hidden_dim=...)'),
        (dict(device='cpu', **GAUSSIAN), 'device'),
        ({**FAST, 'model': nmi.Model(n_heads=2)}, 'Model(n_heads=...)'),
        ({**FAST, 'split': nmi.Split(split_method='random', n_test_blocks=3)}, 'Split(n_test_blocks=...)'),
        ({**FAST, 'training': nmi.Training(max_epochs=2, scheduler_params={'gamma': 0.5})}, 'scheduler_params')],
        ids=['no network', 'no device', 'another encoder', 'another split', 'no scheduler'])
    def test_it_is_named_in_one_warning(self, given, name):
        _, texts = with_warnings(nmi.mi, X, Y, **given)
        assert len([text for text in texts if 'have no effect' in text and name in text]) == 1

    @pytest.mark.parametrize('record, name', [
        (nmi.Continuous(X, gap_factor=2.0), 'gap_factor'),
        (nmi.Spikes(spike_trains(), bin_size=0.5, burst_factor=3.0), 'burst_factor'),
        (nmi.Categorical(np.arange(300) % 2, min_coverage_fraction=0.5), 'min_coverage_fraction')],
        ids=['continuous', 'spikes', 'categorical'])
    def test_a_setting_of_a_record_is_named_as_well(self, record, name):
        _, texts = with_warnings(nmi.data.create_dataset, record, window_size=2)
        assert len([text for text in texts if f'given but not used: {name}.' in text]) == 1, texts

    def test_a_key_of_a_grid_that_no_configuration_reads_is_refused(self):
        """Every configuration of the grid would be the same call."""
        assert 'hidden_dim' in refusal(ValueError, nmi.mi, X, Y, sweep_grid={'hidden_dim': [8, 16]}, **KSG)


def test_the_classes_of_the_networks_have_the_defaults_of_the_settings():
    """A call gives ``norm_layer`` and the two weights of the decoders their values before it builds a network."""
    given_by_the_call = {'norm_layer', 'reconstruction_weight_x', 'reconstruction_weight_y'}
    for cls in (*ENCODERS.values(), *CRITICS.values(), *DECODERS.values(), Trainer):
        for name, parameter in inspect.signature(cls).parameters.items():
            if name in set(BASE_PARAMS_SCHEMA) - given_by_the_call and parameter.default is not parameter.empty:
                assert parameter.default == BASE_PARAMS_SCHEMA[name]['default'], f'{cls.__name__}({name})'


def test_the_record_of_a_call_has_the_value_of_every_setting():
    settings = quietly(nmi.mi, X, Y, **FAST).settings
    assert settings['hidden_dim'] == 16 and settings['learning_rate'] == BASE_PARAMS_SCHEMA['learning_rate']['default']


def test_the_estimate_depends_on_the_seed():
    values = {quietly(nmi.mi, X, Y, **{**FAST, 'seed': seed}).repeats['train_mi_raw'][0] for seed in (0, 1)}
    assert len(values) == 2
