# tests/test_results.py
"""The result of a call: its tables and its values, how it is saved and loaded, and the networks that a call saves."""
import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

import neural_mi as nmi
from neural_mi.analysis.assemble import aggregate
from tests.helpers import FAST, GAUSSIAN, KSG, noisy_copy, quietly, with_warnings

X, Y = noisy_copy(n=300)
CORRECTED = dict(rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4, 5]), **GAUSSIAN)
CALLS = {
    'one estimate': lambda: nmi.mi(X, Y, **KSG),
    'a network': lambda: nmi.mi(X, Y, n_repeats=2, output=nmi.Output(return_embeddings=True), **FAST),
    'a grid': lambda: nmi.mi(X, Y, sweep_grid={'n_neighbors': [3, 5]}, **KSG),
    'the pairs': lambda: nmi.mi(X, Y, pairwise=True, **GAUSSIAN),
    'the correction': lambda: nmi.mi(X, Y, **CORRECTED),
    'the permutation test': lambda: nmi.mi(X, Y, permutation=nmi.Permutation(n_permutations=5), **GAUSSIAN),
    'a difference': lambda: nmi.conditional_mi(X, Y, given=X[::-1], **GAUSSIAN),
    'coding precision': lambda: nmi.coding_precision(X, Y, corruption_levels=[0, 1, 2], **FAST),
}


@pytest.fixture(scope='module', params=CALLS)
def result(request):
    return quietly(CALLS[request.param])


class TestEveryResult:
    def test_its_two_tables_describe_the_same_configurations(self, result):
        assert set(result.repeats['config_id']) == set(result.dataframe['config_id']) == set(result.config_ids)
        assert len(result.repeats) >= len(result.dataframe) >= len(result.config_ids)

    def test_a_saved_result_is_the_same_after_loading(self, result, tmp_path):
        path = result.save(str(tmp_path / 'result.pkl'))
        loaded = nmi.Results.load(path)
        pd.testing.assert_frame_equal(loaded.dataframe, result.dataframe)
        pd.testing.assert_frame_equal(loaded.repeats, result.repeats)
        assert loaded.settings.keys() == result.settings.keys() and loaded.estimate == result.estimate

    def test_the_export_is_json_that_any_reader_takes(self, result, tmp_path):
        path = result.to_json(str(tmp_path / 'result.json'))
        with open(path) as file:
            read = json.load(file, parse_constant=lambda name: pytest.fail(f'{name} is no JSON'))
        assert len(read['dataframe']) == len(result.dataframe) and read['settings']['seed'] == 0

    def test_its_summary_names_the_function_and_the_value(self, result, capsys):
        result.summary()
        text = capsys.readouterr().out
        assert result.settings['function'] in text
        if result.estimate is not None:
            assert f'{result.estimate:.4f}' in text


class TestWhatAResultSays:
    def test_it_prints_its_function_and_its_estimate(self):
        r = nmi.mi(X, Y, **KSG)
        assert repr(r).startswith('Results(mi()') and f'estimate={r.estimate:.4f}' in repr(r)

    def test_get_reads_a_value_by_its_name(self):
        r = quietly(CALLS['the permutation test'])
        assert r.get('p_value') == r.dataframe['p_value'][0] and r.get('estimate') == r.estimate
        assert len(r.get('null_distribution')) == 5 and r.get('no such value', default=7) == 7
        assert {'estimate', 'p_value', 'null_distribution', 'config_id'} <= set(r.keys())

    @pytest.mark.parametrize('call, words', [
        (lambda: nmi.mi(X, Y, pairwise=True, **GAUSSIAN),
         lambda values: f"range {values['estimate_mean'].min():.4f} to {values['estimate_mean'].max():.4f} bits"),
        (lambda: nmi.transfer_entropy(source=X, target=Y, history_window=1, both_directions=True, **GAUSSIAN),
         lambda values: f"I(yx_past;x_future): {values['mi_both_pasts_source_future_mean'][0]:.4f} bits"),
        (lambda: nmi.transfer_entropy(source=X, target=Y, history_window=1, both_directions=True, **CORRECTED),
         lambda values: f"Reliable fits : {values['n_reliable_repeats_reverse'][0]} of 1"),
        (lambda: nmi.mi(X, Y, sweep_grid={'ridge_fraction': [1e-6, 1e-3]}, **CORRECTED),
         lambda values: f"Reliable fits : {values['n_reliable_repeats'].sum()} of 2"),
        (lambda: nmi.mi(X, Y, lag=[0, 40], permutation=nmi.Permutation(n_permutations=9), **GAUSSIAN),
         lambda values: f"p-values    : {values['p_value'].min():.3g} to {values['p_value'].max():.3g}"),
        (lambda: nmi.mi(X, Y, sweep_grid={'embedding_dim': [2, 4]}, **FAST), lambda values: 'Best by held-out MI'),
        (lambda: nmi.dimensionality(X, Y, embedding_dims=[1, 2], reference_dim=3, n_restarts=1, **FAST),
         lambda values: 'dimension')],
        ids=['pairs', 'both directions', 'two corrected directions', 'a corrected grid', 'a permutation test', 'a grid',
             'a measurement'])
    def test_the_summary_has_what_belongs_to_the_call(self, call, words, capsys):
        r = quietly(call)
        r.summary()
        assert words(r.dataframe) in capsys.readouterr().out

    def test_a_repeat_that_measured_nothing_counts_as_a_zero(self):
        """The mean is over every repeat, and ``n_zero_repeats`` says how many of them gave 0."""
        x, y = np.random.default_rng(1).standard_normal((2, 200, 2))
        r = quietly(nmi.mi, x, y, n_repeats=4, **FAST)
        assert r.dataframe['n_zero_repeats'][0] == (r.repeats['estimate'] == 0).sum()
        nothing = aggregate(pd.DataFrame({'config_id': [0, 0], 'estimate': [0.0, 0.0]}), ['config_id'], warn=False)
        assert nothing['estimate_mean'][0] == 0 and np.isnan(nothing['estimate_std'][0])


def test_saving_twice_keeps_both_files(tmp_path):
    """The folder is new, and the name has no extension."""
    r, folder = nmi.mi(X, Y, **KSG), tmp_path / 'new'
    paths = {r.save(str(folder / 'result')) for _ in range(2)} | {r.to_json(f'{folder}/')}
    assert len(paths) == len(list(folder.iterdir())) == 3 and str(folder / 'result.pkl') in paths
    with pytest.raises(ValueError, match='is a file and not a folder'):
        r.save(str(folder / 'result.pkl' / 'inside'))


def test_a_file_that_is_no_result_is_refused(tmp_path):
    path = tmp_path / 'other.pkl'
    path.write_bytes(pickle.dumps({'estimate': 1.0}))
    with pytest.raises(TypeError, match='Results'):
        nmi.Results.load(str(path))
    path.write_text('config_id,estimate_mean\n0,0.1\n')
    with pytest.raises(ValueError, match='Results.save'):
        nmi.Results.load(str(path))


@pytest.fixture(scope='module')
def saved(tmp_path_factory):
    """A call and the file of its network."""
    path = str(tmp_path_factory.mktemp('network') / 'net.pt')
    output = nmi.Output(return_embeddings=True, save_best_model_path=path)
    return quietly(nmi.mi, X, Y, output=output, **FAST), path


def encoder_of(width):
    """An encoder of a caller. Every width gives a class of the same name."""
    class Encoder(nmi.models.BaseEncoder):
        def __init__(self, input_dim, embedding_dim):
            super().__init__()
            self.layers = torch.nn.Sequential(torch.nn.Linear(input_dim, width), torch.nn.Linear(width, embedding_dim))

        def forward(self, x):
            return self.layers(x.flatten(1))
    return Encoder


class TestASavedNetwork:
    def test_it_gives_the_embeddings_of_the_call(self, saved):
        result, path = saved
        embeddings = result.details[0]['embeddings'][0]
        for got, name in zip(nmi.extract_embeddings(path, X, Y), ('embeddings_x', 'embeddings_y')):
            np.testing.assert_allclose(got, embeddings[name], atol=1e-5)

    def test_it_reads_windows_with_the_channels_of_its_training(self, tmp_path):
        rows = np.random.default_rng(0).standard_normal((2, 200, 3, 5))
        path = str(tmp_path / 'net.pt')
        quietly(nmi.mi, *rows, output=nmi.Output(save_best_model_path=path), **FAST)
        assert [z.shape for z in nmi.extract_embeddings(path, *rows)] == [(200, 4), (200, 4)]
        with pytest.raises(ValueError, match='channel'):
            nmi.extract_embeddings(path, rows[0][:, :2], rows[1])

    def test_it_reads_signals_with_the_transform_of_its_training(self, tmp_path):
        path = str(tmp_path / 'net.pt')
        output = nmi.Output(return_embeddings=True, save_best_model_path=path)
        r = quietly(nmi.mi, 5 * X, Y, preprocessing=nmi.Preprocessing(channel_transform='std'), output=output, **FAST)
        x, y = (nmi.transforms.Standardize().fit(signal).transform(signal) for signal in (5 * X, Y))
        (z, _), texts = with_warnings(nmi.extract_embeddings, path, x, y)
        np.testing.assert_allclose(z, r.details[0]['embeddings'][0]['embeddings_x'], atol=1e-5)
        assert any("Preprocessing(channel_transform='std') transformed `x` and `y`" in text for text in texts)

    def test_a_class_that_python_cannot_import_comes_with_the_call(self, tmp_path):
        path = str(tmp_path / 'net.pt')
        quietly(nmi.mi, X, Y, output=nmi.Output(save_best_model_path=path),
                **{**FAST, 'model': nmi.Model(custom_encoder=encoder_of(8), embedding_dim=4)})
        with pytest.raises(ValueError, match='custom_encoder'):
            nmi.extract_embeddings(path, X, Y)
        z, _ = nmi.extract_embeddings(path, X, Y, model=nmi.Model(custom_encoder=encoder_of(8)))
        assert z.shape == (len(X), 4)

    def test_rows_or_settings_that_do_not_fit_it_stop(self, saved):
        _, path = saved
        with pytest.raises(ValueError, match='channel'):
            nmi.extract_embeddings(path, X[:, :1], Y)
        with pytest.raises(ValueError, match='hidden_dim'):
            nmi.extract_embeddings(path, X, Y, model=nmi.Model(hidden_dim=32))

    @pytest.mark.parametrize('call, n_networks', [
        (lambda **s: nmi.mi(X, Y, sweep_grid={'embedding_dim': [2, 4]}, n_repeats=2, **s), 4),
        (lambda **s: nmi.mi(X, Y, sweep_grid={'custom_encoder': [encoder_of(8), encoder_of(16)]}, **s), 2),
        (lambda **s: nmi.mi(X, Y, sweep_grid={'train_indices': [np.arange(200), np.arange(1, 201)]},
                            split=nmi.Split(test_indices=np.arange(240, 280)), **s), 2),
        (lambda **s: nmi.dimensionality(X, Y, embedding_dims=[1, 2], sweep_grid={'learning_rate': [1e-3, 1e-2]},
                                        n_restarts=1, **s), 6)],
        ids=['a grid and its repeats', 'two classes with one name', 'long lists', 'the dimensions of a grid'])
    def test_each_network_has_its_own_file(self, call, n_networks, tmp_path):
        """``dimensionality`` trains one network at each dimension and one more as the reference."""
        quietly(call, output=nmi.Output(save_best_model_path=str(tmp_path / 'net.pt')), **FAST)
        assert len(list(tmp_path.glob('*.pt'))) == n_networks
