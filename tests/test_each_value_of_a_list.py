# tests/test_each_value_of_a_list.py
"""A call with a list is judged for each value of the list.

A quantity over time whose windows leave its conditioning group empty estimates plain MI with one network. A list
with such a value therefore holds configurations of two kinds. Each configuration keeps its embeddings, counts its
networks and draws itself as what it estimated, in any order of the list. The pairs of one recording at the lag 0 of
a list are estimated once, as in a call without a lag.
"""
import contextlib
import io
import logging
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.results import Results

matplotlib.use('Agg')

FAST = dict(training=nmi.Training(max_epochs=1), model=nmi.Model(hidden_dim=8, embedding_dim=2), show_progress=False,
            seed=0)
GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
KEPT = nmi.Output(return_embeddings=True)
_rng = np.random.default_rng(9)
X = _rng.standard_normal((400, 2))
Y = 0.6 * X + 0.8 * _rng.standard_normal((400, 2))
THREE = _rng.standard_normal((400, 3))
THREE[:, 1] += 0.8 * THREE[:, 0]


def _quietly(fn):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn()


def _logged(fn):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    nmi.logger.addHandler(handler)
    nmi.set_verbosity('info')
    try:
        _quietly(fn)
    finally:
        nmi.set_verbosity('warning')
        nmi.logger.removeHandler(handler)
    return stream.getvalue()


def _drawn(result):
    """The title of the figure of each configuration, by its history_window, and the printed summary."""
    titles = {}
    for _, row in result.dataframe.iterrows():
        plt.close('all')
        result.plot(config_id=int(row['config_id']), show=False)
        titles[int(row['history_window'])] = plt.gcf().axes[0].get_title()
    plt.close('all')
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        result.summary()
    return titles, printed.getvalue()


class TestAQuantityOverTimeWithoutAConditioningGroup:

    @pytest.mark.parametrize('call', [
        lambda **kw: nmi.custom_quantity({'x': X, 'y': Y}, {'A': [('x', -1), ('x', 0)], 'B': [('y', 0)]}, **kw),
        lambda **kw: nmi.directed_information_rate(source=X, target=Y, history_window=0, **kw),
        lambda **kw: nmi.mi_rate(X, Y, history_window=0, half_window_x=1, **kw),
        lambda **kw: nmi.instantaneous_exchange(X, Y, history_window=0, **kw),
    ])
    def test_it_keeps_the_embeddings_of_its_one_network(self, call):
        result = _quietly(lambda: call(output=KEPT, **FAST))
        assert list(result.details[0]['embeddings']) == [0]

    @pytest.mark.parametrize('windows', [[0, 2], [2, 0]])
    def test_a_list_with_a_value_of_two_terms_keeps_no_embeddings(self, windows):
        with pytest.raises(ValueError, match="every repeat trains one network per term of the quantity"):
            _quietly(lambda: nmi.mi_rate(X, Y, history_window=windows, half_window_x=1, output=KEPT, **FAST))

    @pytest.mark.parametrize('windows', [[0, 2], [2, 0]])
    def test_a_setting_that_one_value_reads_gives_no_warning(self, windows):
        # The head of the branched encoder of the value 2 reads the dropout of a network without hidden layers.
        model = nmi.Model(n_layers=0, dropout=0.3, hidden_dim=8, embedding_dim=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.mi_rate(X, Y, history_window=windows, half_window_x=1, model=model, training=nmi.Training(max_epochs=1),
                        show_progress=False, seed=0)
        assert not any('Model(dropout=...)' in str(w.message) for w in caught)

    @pytest.mark.parametrize('windows', [[0, 2], [2, 0]])
    def test_the_announcement_adds_the_networks_of_each_value(self, windows):
        log = _logged(lambda: nmi.mi_rate(X, Y, history_window=windows, half_window_x=1, **FAST))
        assert "This call trains 3 networks." in log

    def test_each_value_is_drawn_as_what_it_estimated_in_either_order(self):
        results = [_quietly(lambda: nmi.mi_rate(X, Y, history_window=windows, half_window_x=1, **FAST))
                   for windows in ([0, 2], [2, 0])]
        drawn = [_drawn(result) for result in results]
        for (titles, printed), result in zip(drawn, results):
            assert titles == {0: 'Training curve', 2: 'MI rate components'}
            assert 'Best by held-out MI' not in printed
            assert result.view['quantity']['name'] == 'mi_rate'
        assert drawn[0][1] == drawn[1][1]

    def test_the_views_of_the_values_are_saved_with_the_result(self, tmp_path):
        result = _quietly(lambda: nmi.mi_rate(X, Y, history_window=[2, 0], half_window_x=1, **FAST))
        loaded = Results.load(result.save(str(tmp_path)))
        assert _drawn(loaded)[0] == {0: 'Training curve', 2: 'MI rate components'}


class TestThePairsOfOneRecordingAtTheLag0:

    @pytest.mark.parametrize('lags', [[0, 2], [2, 0], [0]])
    def test_each_pair_is_estimated_once_as_without_a_lag(self, lags):
        listed = _quietly(lambda: nmi.mi(THREE, pairwise=True, window_size=2, lag=lags, **GAUSSIAN))
        alone = _quietly(lambda: nmi.mi(THREE, pairwise=True, window_size=2, **GAUSSIAN))
        at_0 = listed.dataframe[listed.dataframe['lag'] == 0]
        assert len(at_0) == 3
        np.testing.assert_allclose(at_0['estimate_mean'].to_numpy(), alone.dataframe['estimate_mean'].to_numpy())
        matrix = listed.details[int(at_0['config_id'].iloc[0])]['estimate_matrix']
        np.testing.assert_allclose(matrix, alone.details[0]['estimate_matrix'])

    def test_the_other_lags_estimate_both_orders(self):
        listed = _quietly(lambda: nmi.mi(THREE, pairwise=True, window_size=2, lag=[0, 2], **GAUSSIAN))
        assert len(listed.dataframe[listed.dataframe['lag'] == 2]) == 6

    def test_the_announcement_counts_the_pairs_of_each_lag(self):
        log = _logged(lambda: nmi.mi(THREE, pairwise=True, window_size=2, lag=[0, 2], **FAST))
        assert "This call trains 9 networks." in log

    def test_a_pair_of_a_channel_with_itself_stops_before_any_lag_runs(self):
        with pytest.raises(ValueError, match="zero diagonal"):
            _quietly(lambda: nmi.mi(THREE, pairwise=[(0, 0), (0, 1)], window_size=2, lag=[2, 0], **GAUSSIAN))
