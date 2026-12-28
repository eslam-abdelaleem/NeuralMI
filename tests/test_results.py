# tests/test_results.py
"""The result of a call: its tables and its values, how it is saved and loaded, and the networks that a call saves."""
import json
import pickle

import numpy as np
import pandas as pd
import pytest

import neural_mi as nmi
from tests.helpers import FAST, GAUSSIAN, KSG, noisy_copy, quietly

X, Y = noisy_copy(n=300)
CALLS = {
    'one estimate': lambda: nmi.mi(X, Y, **KSG),
    'a network': lambda: nmi.mi(X, Y, n_repeats=2, output=nmi.Output(return_embeddings=True), **FAST),
    'a grid': lambda: nmi.mi(X, Y, sweep_grid={'n_neighbors': [3, 5]}, **KSG),
    'the pairs': lambda: nmi.mi(X, Y, pairwise=True, **GAUSSIAN),
    'the correction': lambda: nmi.mi(X, Y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4, 5]), **GAUSSIAN),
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

    def test_keys_lists_what_get_reads(self):
        r = nmi.mi(X, Y, **KSG)
        assert {'estimate', 'estimate_raw', 'config_id'} <= set(r.keys()) and r.get('estimate') == r.estimate

    def test_the_summary_of_a_measurement(self, capsys):
        r = quietly(nmi.dimensionality, X, Y, embedding_dims=[1, 2], reference_dim=3, n_restarts=1, **FAST)
        r.summary()
        assert 'dimension' in capsys.readouterr().out.lower()

    def test_the_summary_of_the_pairs_has_the_range_of_the_matrix(self, capsys):
        r = nmi.mi(X, Y, pairwise=True, **GAUSSIAN)
        r.summary()
        values = r.dataframe['estimate_mean']
        assert f'range {values.min():.4f} to {values.max():.4f} bits' in capsys.readouterr().out

    def test_the_summary_of_a_transfer_entropy_has_its_terms(self, capsys):
        r = quietly(nmi.transfer_entropy, source=X, target=Y, history_window=1, both_directions=True, **GAUSSIAN)
        r.summary()
        text = capsys.readouterr().out
        for label, column in (('I(xy_past;y_future)', 'mi_both_pasts_target_future'),
                              ('I(y_past;y_future)', 'mi_target_past_target_future'),
                              ('I(yx_past;x_future)', 'mi_both_pasts_source_future'),
                              ('I(x_past;x_future)', 'mi_source_past_source_future')):
            assert f'{label}: {r.dataframe[column + "_mean"][0]:.4f} bits' in text

    def test_the_settings_of_the_call_and_the_defaults(self):
        settings = nmi.mi(X, Y, estimator=nmi.Estimator('ksg', n_neighbors=7), seed=3, show_progress=False).settings
        assert settings['n_neighbors'] == 7 and settings['seed'] == 3 and settings['units'] == 'bits'

    def test_get_reads_a_value_by_its_name(self):
        r = quietly(CALLS['the permutation test'])
        assert r.get('p_value') == r.dataframe['p_value'][0] and len(r.get('null_distribution')) == 5
        assert r.get('no such value', default=7) == 7

    def test_a_repeat_that_measured_nothing_counts_as_a_zero(self):
        """The mean is over every repeat, and ``n_zero_repeats`` says how many of them gave 0."""
        x, y = np.random.default_rng(1).standard_normal((2, 200, 2))
        r = quietly(nmi.mi, x, y, n_repeats=4, **FAST)
        assert r.dataframe['n_zero_repeats'][0] == (r.repeats['estimate'] == 0).sum()

    def test_the_summary_of_a_grid_names_the_best_configuration(self, capsys):
        quietly(nmi.mi, X, Y, sweep_grid={'embedding_dim': [2, 4]}, **FAST).summary()
        assert 'Best by held-out MI' in capsys.readouterr().out


def test_saving_twice_keeps_both_files(tmp_path):
    r = nmi.mi(X, Y, **KSG)
    paths = {r.save(str(tmp_path / 'result.pkl')) for _ in range(2)}
    assert len(paths) == len(list(tmp_path.iterdir())) == 2


def test_a_file_that_is_no_result_is_refused(tmp_path):
    path = tmp_path / 'other.pkl'
    path.write_bytes(pickle.dumps({'estimate': 1.0}))
    with pytest.raises(TypeError, match='Results'):
        nmi.Results.load(str(path))


def test_an_argument_that_names_no_saved_file_is_refused(tmp_path):
    result = nmi.mi(X, Y, **KSG)
    text = tmp_path / 'notes.txt'
    text.write_text('import os\n')
    empty = tmp_path / 'empty.pt'
    empty.write_bytes(b'')
    for read, argument, kind in ((nmi.Results.load, 'path', 'result'),
                                 (lambda path: nmi.extract_embeddings(path, X, Y), 'model_path', 'network')):
        for given in (result, None):
            with pytest.raises(TypeError, match=rf'\({argument}=...\) must be the path of a file'):
                read(given)
        for path in (text, empty):
            with pytest.raises(ValueError, match=f'is not a {kind} saved by'):
                read(path)
        with pytest.raises(IsADirectoryError, match='is a folder'):
            read(tmp_path)
        with pytest.raises(FileNotFoundError):
            read(tmp_path / 'nothing')
    with pytest.raises(ValueError, match='is not a network saved by'), open(text, 'rb') as file:
        nmi.extract_embeddings(file, X, Y)
    with pytest.raises(ValueError, match='An empty text names no file'):
        nmi.mi(X, Y, output=nmi.Output(save_best_model_path=''), **FAST)


@pytest.fixture(scope='module')
def saved(tmp_path_factory):
    """A call and the file of its network."""
    path = str(tmp_path_factory.mktemp('network') / 'net.pt')
    output = nmi.Output(return_embeddings=True, save_best_model_path=path)
    return quietly(nmi.mi, X, Y, output=output, **FAST), path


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

    def test_rows_or_settings_that_do_not_fit_it_stop(self, saved):
        _, path = saved
        with pytest.raises(ValueError, match='channel'):
            nmi.extract_embeddings(path, X[:, :1], Y)
        with pytest.raises(ValueError, match='hidden_dim'):
            nmi.extract_embeddings(path, X, Y, model=nmi.Model(hidden_dim=32))

    def test_each_network_of_a_grid_has_its_own_file(self, tmp_path):
        quietly(nmi.mi, X, Y, sweep_grid={'embedding_dim': [2, 4]}, n_repeats=2,
                output=nmi.Output(save_best_model_path=str(tmp_path / 'net.pt')), **FAST)
        assert len(list(tmp_path.glob('*.pt'))) == 4
