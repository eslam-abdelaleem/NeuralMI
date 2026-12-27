"""What a call says about its encoders and its critic: the refusals, the settings that it does not read and the note
on the first layer."""
import logging
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

import neural_mi as nmi
from neural_mi.models import critics
from neural_mi.models.embeddings import DeepSets
from neural_mi.models.factory import build_critic

ROWS = np.random.default_rng(0).normal(size=(120, 3)).astype(np.float32)
SERIES = np.random.default_rng(1).normal(size=(600, 3)).astype(np.float32)
IMAGES = np.random.default_rng(2).normal(size=(60, 1, 6, 6)).astype(np.float32)
SMALL = dict(hidden_dim=8, embedding_dim=4, n_layers=1)
CONCAT = dict(hidden_dim=8, n_layers=1, critic='concat')


class Flat(nn.Module):
    def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers):
        super().__init__()
        self.linear = nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.linear(x.flatten(1))


class Set(DeepSets):
    pass


class Lazy(nn.Module):
    """A layer whose size is known from its first rows."""

    def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers):
        super().__init__()
        self.linear = nn.LazyLinear(embedding_dim)

    def forward(self, x):
        return self.linear(x.flatten(1))


def _call(model, x=ROWS, sweep_grid=None, **call):
    extra = {} if sweep_grid is None else {'sweep_grid': sweep_grid}
    return nmi.mi(x, x, model=nmi.Model(**model), training=nmi.Training(max_epochs=1, batch_size=32), seed=0,
                  show_progress=False, **extra, **call)


def _ignored(model, **call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _call(model, **call)
    return ' '.join(str(w.message) for w in caught if 'have no effect' in str(w.message))


class TestARefusalAdvisesWhatTheLibraryTakes:
    """reference/PARAMETERS.md, encoder: the names that the setting takes. 'linear' is none of them."""

    @pytest.mark.parametrize('side, depth', [('encoder', 'n_layers'), ('encoder_y', 'n_layers_y')])
    def test_rows_without_a_time_axis(self, side, depth):
        with pytest.raises(ValueError) as error:
            _call(dict(SMALL, **{side: 'gru'}))
        assert f"or set Model({side}='mlp'). An MLP with Model({depth}=0) is a linear map." in str(error.value)
        assert "'linear'" not in str(error.value)
        assert np.isfinite(_call(dict(SMALL, **{side: 'mlp', depth: 0})).estimate)


def _halves(model, x=SERIES, **call):
    """dimensionality() of one signal, whose two sides are halves of X."""
    return nmi.dimensionality(x, embedding_dims=[1, 2], model=nmi.Model(hidden_dim=8, n_layers=1, **model),
                              training=nmi.Training(max_epochs=1, batch_size=32), seed=0, show_progress=False, **call)


class TestTheRowsOfYAreHalvesOfXWithoutASignalY:
    """CLAUDE.md, decision 1: the library refuses only what it cannot do. Without a signal Y, the rows of the Y side
    are cut out of X, so the window of X gives them their time axis."""

    def test_a_sequential_encoder_of_y_reads_the_window_of_x(self):
        halves = _halves({'encoder_y': 'gru'}, n_channel_splits=1, window_size=8)
        assert np.isfinite(halves.dataframe['estimate_mean']).all()
        pairs = nmi.mi(SERIES[:, :2], pairwise=True, window_size=8, model=nmi.Model(encoder_y='gru', **SMALL),
                       training=nmi.Training(max_epochs=1, batch_size=32), seed=0, show_progress=False)
        assert np.isfinite(pairs.dataframe['estimate_mean']).all()

    def test_rows_without_a_time_axis_are_refused_with_the_name_of_x(self):
        with pytest.raises(ValueError, match=r"Model\(encoder_y='gru'\) needs rows with a time axis. The call takes the "
                                             r"rows of `x` as given"):
            _halves({'encoder_y': 'gru'}, ROWS, n_channel_splits=1)

    def test_an_encoder_of_images_is_refused_for_other_rows(self):
        with pytest.raises(ValueError, match=r"Model\(encoder_y='cnn2d'\) reads images"):
            _halves({'encoder_y': 'cnn2d'}, ROWS, n_channel_splits=1)


class TestTheTrianglesOfAnImage:
    """An encoder that reads its input as a rectangle cannot take the two triangles of pixels of a diagonal split."""

    @pytest.mark.parametrize('model, named', [
        ({'encoder_y': 'cnn2d'}, "encoder_y='cnn2d'"), ({'encoder_y': 'cnn'}, "encoder_y='cnn'"),
        ({'encoder': 'resnet18'}, "encoder='resnet18'"), ({'encoder_y': 'resnet18'}, "encoder_y='resnet18'")])
    def test_each_side_is_checked(self, model, named):
        if 'resnet18' in named:
            pytest.importorskip('torchvision')
        with pytest.raises(ValueError, match='triangles of pixels') as error:
            _halves(model, IMAGES, channel_split_method='diagonal')
        setting = named.split('=')[0]
        assert f"but Model({named}) needs one. Model({setting}='mlp') reads the triangles." in str(error.value)

    @pytest.mark.parametrize('model', [{'custom_encoder': Flat, 'encoder': 'cnn2d'},
                                       {'encoder': 'mlp', 'custom_encoder_y': Flat, 'encoder_y': 'cnn2d'}])
    def test_a_class_of_the_caller_takes_the_place_of_the_name(self, model):
        assert np.isfinite(_halves(model, IMAGES, channel_split_method='diagonal').dataframe['estimate_mean']).all()


class TestAGridOverAClassOfTheCaller:
    """reference/INTERNALS.md: a check that runs once per call reads its settings from every configuration."""

    def test_no_configuration_reads_the_name(self):
        grid = {'custom_encoder': [Flat, Set]}
        assert len(_call(dict(SMALL, encoder='gru'), sweep_grid=grid).dataframe) == 2

    def test_one_configuration_reads_the_name(self):
        with pytest.raises(ValueError, match=r"Model\(encoder='gru'\) needs rows with a time axis"):
            _call(dict(SMALL, custom_encoder=Flat, encoder='gru'), sweep_grid={'custom_encoder': [Flat, None]})

    def test_a_depth_beside_a_list_is_named_where_a_network_takes_the_list(self):
        def warned(grid):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                _call(dict(hidden_dim=[8, 8], n_layers=3, embedding_dim=4), sweep_grid={'custom_encoder': grid})
            return any('n_layers=3' in str(w.message) for w in caught)

        class Listed(Flat):
            pass

        assert not warned([Flat, Listed])
        assert warned([Flat, None])


class TestAMessageNamesTheSettingOfItsSide:
    """A message is written in the names of the call (neural_mi/places.py, setting_place)."""

    def test_an_unknown_encoder_of_y(self):
        with pytest.raises(ValueError, match=r"A class of your own goes in nmi.Model\(custom_encoder_y=...\)."):
            _call(dict(SMALL, encoder_y='foo'))
        with pytest.raises(ValueError, match=r"A class of your own goes in nmi.Model\(custom_encoder=...\)."):
            _call(dict(SMALL, encoder='foo'))

    def test_a_list_of_widths_for_deepsets_as_y(self):
        with pytest.raises(ValueError, match=r"Model\(encoder_y='deepsets'\) takes one hidden width. "
                                             r"Model\(hidden_dim_y=...\) is the list \[32, 16\]"):
            _call(dict(SMALL, encoder_y='deepsets', hidden_dim_y=[32, 16]))

    def test_a_class_that_extends_deepsets_is_named_by_its_own_name(self):
        with pytest.raises(ValueError, match=r"Set takes one hidden width. `hidden_dim` is the list \[32, 16\]"):
            _call(dict(embedding_dim=4, custom_encoder=Set, hidden_dim=[32, 16]))

    def test_a_width_of_y_that_the_heads_do_not_divide(self):
        with pytest.raises(ValueError, match=r"nmi.Model\(hidden_dim_y=...\) must be a multiple of "
                                             r"nmi.Model\(n_heads=4\). It is 6."):
            _call(dict(SMALL, encoder_y='transformer', hidden_dim_y=6), SERIES, window_size=8)
        # A width that Y takes from X is named as the width of X.
        with pytest.raises(ValueError, match=r"nmi.Model\(hidden_dim=...\) must be a multiple"):
            _call(dict(SMALL, encoder_y='transformer', hidden_dim=6), SERIES, window_size=8)

    def test_a_term_of_y_that_does_not_depend_on_the_input(self):
        with pytest.warns(UserWarning, match=r"but Model\(encoder_y='transformer'\) adds a term"):
            _call(dict(SMALL, encoder_y='transformer', use_bias=False), SERIES, window_size=8)


class TestARefusalListsTheChoicesOfItsPlace:
    """places.check_value: the refusal says what the setting takes."""

    def test_none_is_not_listed_for_activation(self):
        with pytest.raises(TypeError, match=r"must be one of 'relu', 'gelu', .* or 'silu'. It is None."):
            _call(SMALL, sweep_grid={'activation': [None, 'relu']})

    def test_none_is_listed_where_the_setting_takes_it(self):
        with pytest.raises(ValueError, match=r"must be one of None, 'auto', 'none', 'batch' or 'layer'"):
            _call(SMALL, sweep_grid={'norm_layer': ['foo', None]})


class TestTheNoteOnTheFirstLayer:
    """reference/PARAMETERS.md, warn_first_layer_parameters_above: a first embedding layer with more parameters
    than this is noted. The count is read from the layer that is built."""

    @staticmethod
    def _notes(caplog, channels=3, window=1, **settings):
        settings = {'embedding_dim': 4, 'hidden_dim': 8, 'n_layers': 1, 'warn_first_layer_parameters_above': 1,
                    'input_dim_x': channels * window, 'input_dim_y': channels * window, 'n_channels_x': channels,
                    'n_channels_y': channels, **settings}
        caplog.clear()
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            critic = build_critic(settings.get('critic', 'separable'), settings)
        return critic, [r.getMessage() for r in caplog.records if 'first layer' in r.getMessage()]

    @pytest.mark.parametrize('encoder, weights', [
        ('mlp', 3 * 6 * 8), ('cnn', 3 * 8 * 3), ('tcn', 3 * 8 * 3), ('gru', 3 * (8 * 3 + 8 * 8)),
        ('lstm', 4 * (8 * 3 + 8 * 8)), ('lru', 3 * 8), ('transformer', 3 * 8), ('deepsets', 8)])
    def test_the_count_of_each_encoder_and_of_each_side(self, caplog, encoder, weights):
        _, notes = self._notes(caplog, window=6, encoder=encoder)
        assert [n.split(', more than')[0] for n in notes] == [
            f"The first layer of the encoder of {side} has {weights:,} weights" for side in 'XY']
        assert all(('a shorter window_size' in n.lower()) == (encoder == 'mlp') for n in notes)

    def test_a_linear_mlp_names_its_embedding(self, caplog):
        _, notes = self._notes(caplog, channels=48, hidden_dim=1000, embedding_dim=2, n_layers=0)
        assert notes[0].startswith("The first layer of the encoder of X has 96 weights")
        assert notes[0].endswith("A smaller Model(embedding_dim=...) or another encoder avoids that.")

    def test_each_side_names_its_own_setting(self, caplog):
        _, notes = self._notes(caplog, hidden_dim_y=16)
        assert "48 weights" in notes[1] and "Model(hidden_dim_y=...)" in notes[1]
        assert "24 weights" in notes[0] and "Model(hidden_dim=...)" in notes[0]

    def test_a_shared_encoder_is_noted_once(self, caplog):
        _, notes = self._notes(caplog, use_shared_encoder=True)
        assert len(notes) == 1

    def test_a_frozen_layer_is_not_noted(self, caplog):
        """A layer that does not train cannot overfit."""
        assert self._notes(caplog, freeze_encoder=True)[1] == []
        _, notes = self._notes(caplog, window=6, encoder_y='gru', freeze_encoder_y=True)
        assert len(notes) == 1 and 'encoder of X' in notes[0]

    def test_the_encoder_of_a_pair_counts_both_branches(self, caplog):
        _, notes = self._notes(caplog, input_dim_x=(3, 5), n_channels_x=(3, 5), difference_term=True)
        assert notes[0].startswith("The first layer of the encoder of X has 64 weights")

    def test_a_class_of_the_caller(self, caplog):
        _, notes = self._notes(caplog, custom_encoder=Flat)
        assert notes[0].startswith("The first layer of the encoder of X has 12 weights")
        assert notes[0].endswith("The class of Model(custom_encoder=...) sets the size of that layer.")

    def test_a_layer_of_unknown_size_is_not_noted(self, caplog):
        _, notes = self._notes(caplog, custom_encoder=Lazy, use_zero_start=False)
        assert notes == []

    def test_a_layer_at_the_threshold_is_not_noted(self, caplog):
        assert self._notes(caplog, warn_first_layer_parameters_above=24)[1] == []
        assert len(self._notes(caplog, warn_first_layer_parameters_above=23)[1]) == 2


class TestASettingThatTheCallDoesNotReadIsNamed:
    """A setting that is accepted is read. A setting that the chosen path does not read produces a warning that
    names it."""

    @pytest.mark.parametrize('settings, read', [
        ({}, False), ({'n_layers': 0}, True), ({'hidden_dim': []}, True), ({'use_variational': True}, True)])
    def test_the_concat_critic_and_max_rows_at_once(self, monkeypatch, settings, read):
        """The warning is given exactly when the network does not score in chunks of this setting."""
        rows, scorer = [], critics._score_pairs_in_chunks

        def spy(mlp, a, b, chunk_rows, *args):
            rows.append(chunk_rows)
            return scorer(mlp, a, b, chunk_rows, *args)

        monkeypatch.setattr(critics, '_score_pairs_in_chunks', spy)
        model = {**CONCAT, **settings, 'max_rows_at_once': 7}
        if 'hidden_dim' in settings:
            del model['n_layers']
        assert ('Model(max_rows_at_once=...)' in _ignored(model)) != read
        assert bool(rows) == read

    @pytest.mark.parametrize('critic', ['separable', 'hybrid'])
    def test_the_other_critics_read_max_rows_at_once(self, critic):
        assert _ignored(dict(SMALL, critic=critic, max_rows_at_once=7)) == ''

    @pytest.mark.parametrize('model, named', [
        ({'custom_encoder': Flat, 'encoder': 'mlp'}, ['encoder']),
        ({'custom_encoder': Flat, 'encoder': 'cnn', 'encoder_y': 'mlp'}, ['encoder']),
        ({'custom_encoder_y': Flat, 'encoder_y': 'mlp'}, ['encoder_y']),
        ({'custom_encoder_y': Flat, 'encoder': 'mlp'}, []),
        ({'custom_encoder': Flat, 'encoder_y': 'mlp'}, []),
        ({'custom_encoder': Flat}, [])])
    def test_a_name_beside_a_class_of_the_caller(self, model, named):
        text = _ignored(dict(SMALL, **model))
        assert [name for name in ('encoder', 'encoder_y') if f"Model({name}=...)" in text] == named

    def test_a_grid_over_a_setting_that_nothing_reads_is_refused(self):
        with pytest.raises(ValueError, match="nothing in this call reads Model\\(encoder=...\\)"):
            _call(dict(SMALL, custom_encoder=Flat), sweep_grid={'encoder': ['mlp', 'cnn']})
        with pytest.raises(ValueError, match="nothing in this call reads Model\\(max_rows_at_once=...\\)"):
            _call(CONCAT, sweep_grid={'max_rows_at_once': [7, 9]})

    def test_a_grid_with_a_configuration_that_reads_the_name_runs(self):
        result = _call(dict(SMALL, encoder='mlp'), sweep_grid={'custom_encoder': [None, Flat]})
        assert len(result.dataframe) == 2

    def test_the_setting_without_an_effect_changes_no_number(self):
        for settings, extra in ((CONCAT, {'max_rows_at_once': 7}), ({**SMALL, 'custom_encoder': Flat},
                                                                    {'encoder': 'cnn'})):
            torch.manual_seed(0)
            assert _call(settings).estimate == _call({**settings, **extra}).estimate
