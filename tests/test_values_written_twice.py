# tests/test_values_written_twice.py
"""A value that a call writes twice runs as a configuration of its own.

A key of the grid, a list of lags, a list of windows and a list of `history_window` can hold one value more than
once. Each written value is one configuration with a `config_id` of its own, and the call warns. Repeats come from
`n_repeats` alone. The configurations of one value give the same estimate, because the seeds of a network come from
its repeat and its role.
"""
import warnings

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.analysis.grid import config_place, placed_points, split_grid, value_places

KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
X, Y = np.random.default_rng(0).normal(size=(2, 400, 1))


def _run(fn):
    """The result of ``fn()`` and the texts of its warnings about a value written twice."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = fn()
    return result, [str(w.message) for w in caught if 'is written' in str(w.message)]


class TestTheGrid:

    def test_a_place_and_the_places_of_its_values_are_inverse(self):
        grid = {'lag': [1, 2, 1], 'n_neighbors': [3, 3], 'repeat_id': [0, 1]}
        configs, _ = split_grid(grid)
        for place in range(len(configs)):
            assert config_place(grid, value_places(grid, place)) == place
        assert [place for place, point in placed_points(grid) if point['repeat_id'] == 0] == list(range(6))

    def test_every_point_carries_the_place_of_its_configuration(self):
        grid = {'n_neighbors': [3, 4, 3], 'repeat_id': [0, 1]}
        configs, _ = split_grid(grid)
        for place, point in placed_points(grid):
            assert configs[place]['n_neighbors'] == point['n_neighbors']
        assert sorted({place for place, _ in placed_points(grid)}) == [0, 1, 2]


class TestAValueWrittenTwice:

    @pytest.mark.parametrize('call, key, value', [
        (lambda: nmi.mi(X, Y, sweep_grid={'n_neighbors': [3, 3]}, **KSG), 'n_neighbors', 3),
        (lambda: nmi.mi(X, Y, lag=[1, 1], **KSG), 'lag', 1),
        (lambda: nmi.mi(X, Y, window_size=[5, 5], **KSG), 'window_size', 5),
        (lambda: nmi.transfer_entropy(source=X, target=Y, history_window=[2, 2], **KSG), 'history_window', 2),
    ])
    def test_each_written_value_is_a_configuration(self, call, key, value):
        result, said = _run(call)
        frame = result.dataframe
        assert frame['config_id'].tolist() == [0, 1]
        assert frame[key].tolist() == [value, value]
        assert frame['n_repeats'].tolist() == [1, 1]
        assert frame['estimate_mean'][0] == frame['estimate_mean'][1]
        assert said == [f"{key}={value!r} is written twice. Each written value runs as a configuration of its own, "
                        f"with a config_id of its own."]

    def test_repeats_come_from_n_repeats(self):
        result, _ = _run(lambda: nmi.mi(X, Y, sweep_grid={'n_neighbors': [3, 4, 3]}, n_repeats=2, **KSG))
        frame = result.dataframe
        assert frame['config_id'].tolist() == [0, 1, 2]
        assert frame['n_neighbors'].tolist() == [3, 4, 3]
        assert frame['n_repeats'].tolist() == [2, 2, 2]

    def test_a_lag_and_a_key_of_the_grid_keep_the_order_of_the_grid(self):
        result, said = _run(lambda: nmi.mi(X, Y, lag=[1, 2, 1], sweep_grid={'n_neighbors': [3, 3]}, **KSG))
        frame = result.dataframe
        assert frame['config_id'].tolist() == list(range(6))
        assert frame['lag'].tolist() == [1, 1, 2, 2, 1, 1]
        assert len(said) == 2

    @pytest.mark.parametrize('extra', [
        {'rigorous': nmi.Rigorous(n_chunks=[1, 2, 3])},
        {'permutation': nmi.Permutation(n_permutations=3, warn_permutations_below=1)},
    ])
    def test_a_ladder_and_a_permutation_test_keep_the_configurations_apart(self, extra):
        result, _ = _run(lambda: nmi.mi(X, Y, sweep_grid={'n_neighbors': [3, 3]}, **extra, **KSG))
        assert result.dataframe['config_id'].tolist() == [0, 1]

    def test_a_trained_network_gives_one_estimate_for_both_configurations(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(600, 2))
        y = x + 0.5 * rng.normal(size=(600, 2))
        result, _ = _run(lambda: nmi.mi(x, y, sweep_grid={'hidden_dim': [16, 16]}, training=nmi.Training(max_epochs=3),
                                        model=nmi.Model(embedding_dim=4), show_progress=False, seed=0))
        frame = result.dataframe
        assert frame['config_id'].tolist() == [0, 1]
        assert frame['estimate_mean'][0] == frame['estimate_mean'][1]

    def test_the_pairs_of_each_configuration(self):
        z = np.random.default_rng(0).normal(size=(400, 3))
        result, _ = _run(lambda: nmi.mi(z, pairwise=True, sweep_grid={'n_neighbors': [3, 3]}, **KSG))
        assert result.dataframe['config_id'].tolist() == [0, 0, 0, 1, 1, 1]

    def test_a_pair_named_twice_is_two_repeats_of_one_row(self):
        """A pair is an axis inside a configuration, so a pair named twice is no configuration of its own. The call
        warns, as it warns about every value that a list holds twice."""
        z = np.random.default_rng(0).normal(size=(400, 3))
        result, said = _run(lambda: nmi.mi(z, pairwise=[(0, 1), (1, 0), (0, 1)], **KSG))
        assert result.dataframe[['channel_x', 'channel_y', 'n_repeats']].values.tolist() == [[0, 1, 2], [1, 0, 1]]
        assert said == ["The pair (0, 1) is written twice in pairwise. Its estimates are repeats of one row of the result."]

    def test_a_list_of_different_pairs_warns_about_nothing(self):
        z = np.random.default_rng(0).normal(size=(400, 3))
        _, said = _run(lambda: nmi.mi(z, pairwise=[(0, 1), (1, 0), (0, 2)], **KSG))
        assert said == []

    def test_values_written_once_warn_about_nothing(self):
        _, said = _run(lambda: nmi.mi(X, Y, sweep_grid={'n_neighbors': [3, 4]}, lag=[0, 1], **KSG))
        assert said == []
