# tests/test_results.py
import json
import math
import os

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from unittest.mock import patch

from neural_mi.results import Results
from tests import results_factory as rf


class TestResults:
    def test_repr(self):
        r = rf.estimate(mi=1.2345)
        text = repr(r)
        assert text.startswith("Results(mi, symbol='I(X;Y)'")
        assert "estimate=1.2345" in text
        assert "dataframe_rows=1" in text
        assert "repeats=1" in text

        r = rf.sweep()
        assert "estimate=" not in repr(r)
        assert "dataframe_rows=4" in repr(r)

    def test_config_ids_follow_the_dataframe(self):
        assert rf.sweep().config_ids == [0, 1, 2, 3]
        assert rf.estimate().config_ids == [0]

    @patch('matplotlib.pyplot.show')
    @patch('neural_mi.results.plot_sweep_curve')
    def test_plot_draws_a_sweep_against_its_key(self, mock_plot_sweep, mock_show):
        rf.sweep().plot(show=False)
        mock_plot_sweep.assert_called_once()
        assert mock_plot_sweep.call_args.kwargs['param_col'] == 'embedding_dim'

    @patch('matplotlib.pyplot.show')
    @patch('neural_mi.results.plot_sweep_heatmap')
    def test_plot_draws_two_keys_as_a_heatmap(self, mock_heatmap, mock_show):
        rows = [{'config_id': 2 * i + j, 'a': a, 'b': b, 'repeat_id': 0, 'estimate': a + b}
                for i, a in enumerate((1, 2)) for j, b in enumerate((10, 20))]
        rf.make_results('estimate', rows, config_keys=('a', 'b')).plot(show=False)
        mock_heatmap.assert_called_once()

    @patch('matplotlib.pyplot.show')
    def test_plot_rigorous_without_a_ladder_raises(self, mock_show):
        r = rf.make_results('estimate', [{'config_id': 0, 'repeat_id': 0, 'estimate': 0.5}], rigorous=True)
        with pytest.raises(ValueError, match="no extrapolation to draw"):
            r.plot()

    @patch('matplotlib.pyplot.show')
    def test_plot_needs_a_config_id_for_a_per_configuration_figure(self, mock_show):
        rows = [{'config_id': c, 'k': k, 'repeat_id': 0, 'estimate': 0.1, 'test_mi_history': [0.1]}
                for c, k in enumerate((1, 2))]
        r = rf.make_results('estimate', rows, config_keys=('k',))
        with pytest.raises(ValueError, match="config_id"):
            r.plot(kind='line', config_id=5)

    # ------------------------------------------------------------------ #
    # summary()                                                           #
    # ------------------------------------------------------------------ #

    def test_summary_of_an_estimate(self, capsys):
        rf.estimate(mi=1.2345).summary()
        captured = capsys.readouterr().out
        assert "NeuralMI Results  |  mi" in captured
        assert "1.2345" in captured
        assert "bits" in captured

    def test_summary_reports_the_spread_of_repeats(self, capsys):
        rows = [{'config_id': 0, 'repeat_id': r, 'estimate': v} for r, v in enumerate((1.0, 1.2, 1.4))]
        rf.make_results('sweep', rows).summary()
        captured = capsys.readouterr().out
        assert "1.2000" in captured
        assert "spread over 3 repeats" in captured

    def test_summary_of_several_rows_points_to_the_dataframe(self, capsys):
        rf.sweep().summary()
        captured = capsys.readouterr().out
        assert "NeuralMI Results  |  mi" in captured
        assert "4 rows over 4 configuration(s)" in captured

    def test_summary_rigorous_reliable(self, capsys):
        r = rf.rigorous(fits=[{'estimate': 0.8, 'estimate_error': 0.05, 'estimate_prediction_error': 0.09,
                               'is_reliable': True}], units='nats')
        r.summary()
        captured = capsys.readouterr().out
        assert "NeuralMI Results  |  mi, rigorous=True" in captured
        assert "0.8000" in captured
        assert "0.0500" in captured   # CI half-width
        assert "0.0900" in captured   # PI half-width
        assert "is_reliable = True" in captured

    def test_summary_rigorous_unreliable(self, capsys):
        rf.rigorous(fits=[{'estimate': 0.3, 'estimate_error': 0.2, 'is_reliable': False}]).summary()
        assert "is_reliable = False" in capsys.readouterr().out

    def test_summary_rigorous_reliable_shows_r_squared(self, capsys):
        rf.rigorous(fits=[{'estimate': 0.8, 'estimate_error': 0.05, 'is_reliable': True,
                           'r_squared': 0.987}]).summary()
        assert "R² = 0.987" in capsys.readouterr().out

    def test_summary_rigorous_reliable_hides_nan_r_squared(self, capsys):
        rf.rigorous(fits=[{'estimate': 0.8, 'estimate_error': 0.05, 'is_reliable': True,
                           'r_squared': float('nan')}]).summary()
        assert "R²" not in capsys.readouterr().out

    def test_summary_rigorous_unreliable_names_the_deciding_checks(self, capsys):
        # has_large_residual is reported beside the fit and decides nothing,
        # so it is never given as the reason.
        rf.rigorous(fits=[{'estimate': 0.3, 'estimate_error': 0.2, 'is_reliable': False,
                           'has_large_residual': True, 'has_high_leverage': True,
                           'leverage': 0.31, 'saturated_gammas': [1, 2]}]).summary()
        captured = capsys.readouterr().out
        assert "LOO shift=0.310" in captured
        assert "ceiling-saturated gammas in the fit ([1, 2])" in captured
        assert "has_large_residual" not in captured

    def test_summary_rigorous_repeats_count_reliable_fits(self, capsys):
        r = rf.rigorous(fits=[{'estimate': 0.5, 'estimate_error': 0.1, 'is_reliable': True},
                              {'estimate': 0.6, 'estimate_error': 0.1, 'is_reliable': False}])
        r.summary()
        captured = capsys.readouterr().out
        assert "Reliable fits : 1 of 2" in captured
        # The repeats share data, so their intervals are not combined into one.
        assert "CI half-width" not in captured
        assert math.isnan(r.dataframe['estimate_error'].iloc[0])

    # ------------------------------------------------------------------ #
    # plot() for one configuration                                        #
    # ------------------------------------------------------------------ #

    @patch('matplotlib.pyplot.show')
    def test_plot_estimate_returns_axes(self, mock_show):
        ax = rf.estimate().plot(show=False)
        assert isinstance(ax, plt.Axes)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_plot_estimate_no_best_epoch(self, mock_show):
        ax = rf.estimate(history=(0.1, 0.2, 0.3), best_epoch=None).plot(show=False)
        assert isinstance(ax, plt.Axes)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_plot_estimate_missing_history_draws_a_bar(self, mock_show):
        r = rf.estimate(history=None)
        ax = r.plot(show=False)
        assert len(ax.patches) == 1
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_plot_estimate_uses_units_from_params(self, mock_show):
        ax = rf.estimate(history=(0.1, 0.2), best_epoch=1, units='nats').plot(show=False)
        assert 'nats' in ax.get_ylabel()
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_plot_rigorous_draws_every_repeat(self, mock_show):
        r = rf.rigorous(fits=[{'estimate': 0.5, 'estimate_error': 0.1, 'slope': -0.1, 'is_reliable': True},
                              {'estimate': 0.6, 'estimate_error': 0.1, 'slope': -0.1, 'is_reliable': True}])
        ax = r.plot(show=False)
        assert {'repeat 0', 'repeat 1'} <= {t.get_text() for t in ax.get_legend().get_texts()}
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_plot_pairwise_returns_axes(self, mock_show):
        n = 4
        matrix = np.abs(np.random.default_rng(0).standard_normal((n, n)))
        np.fill_diagonal(matrix, 0.0)
        ax = rf.pairwise((matrix + matrix.T) / 2).plot(show=False)
        assert ax is not None
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_plot_pairwise_missing_matrix_raises(self, mock_show):
        r = rf.make_results('pairwise', [{'config_id': 0, 'channel_x': 0, 'channel_y': 1, 'repeat_id': 0,
                                          'estimate': 0.1}], axis_keys=('channel_x', 'channel_y'))
        with pytest.raises(ValueError, match="estimate_matrix"):
            r.plot()

    # ------------------------------------------------------------------ #
    # save() / load() / to_json()                                         #
    # ------------------------------------------------------------------ #

    def test_save_creates_pkl_file(self, tmp_path):
        filepath = rf.estimate(mi=1.5).save(str(tmp_path))
        assert os.path.exists(filepath)
        assert filepath.endswith('.pkl')
        assert os.path.basename(filepath).startswith('neuralmi_mi_')

    def test_save_no_overwrite(self, tmp_path):
        r = rf.estimate()
        path1 = r.save(str(tmp_path))
        path2 = r.save(path1)
        assert path2 != path1
        assert '_1' in path2
        assert os.path.exists(path1)
        assert os.path.exists(path2)

    def test_load_roundtrip(self, tmp_path):
        r = rf.sweep(units='nats')
        r2 = Results.load(r.save(str(tmp_path)))
        assert r2.view == r.view and r2.settings == r.settings
        assert r2.estimate == r.estimate
        assert list(r2.dataframe.columns) == list(r.dataframe.columns)
        assert len(r2.repeats) == len(r.repeats)
        assert r2.view == r.view and r2.view['summary'] == 'training'

    def test_load_wrong_type_raises(self, tmp_path):
        import pickle
        bad_path = str(tmp_path / 'bad.pkl')
        with open(bad_path, 'wb') as f:
            pickle.dump({'not': 'a results'}, f)
        with pytest.raises(TypeError, match="Results"):
            Results.load(bad_path)

    def test_to_json_creates_json_file(self, tmp_path):
        filepath = rf.estimate(mi=1.23).to_json(str(tmp_path))
        assert os.path.exists(filepath)
        assert filepath.endswith('.json')
        with open(filepath) as f:
            assert isinstance(json.load(f), dict)

    def test_to_json_contents(self, tmp_path):
        # Two lags, each a configuration of an estimate.
        rows = [{'config_id': i, 'lag': lag, 'repeat_id': 0, 'estimate': v}
                for i, (lag, v) in enumerate(((0, 0.5), (1, 1.0)))]
        r = rf.make_results('estimate', rows, config_keys=('lag',))
        with open(r.to_json(str(tmp_path))) as f:
            data = json.load(f)
        assert 'mode' not in data and data['view']['quantity']['name'] == 'mi'
        assert data['estimate'] is None
        assert len(data['dataframe']) == 2
        assert len(data['repeats']) == 2
        assert data['view']['figure'] == 'training' and data['view']['overlay'] is None

    # ------------------------------------------------------------------ #
    # summary() for the content of each analysis                         #
    # ------------------------------------------------------------------ #

    def test_summary_precision_shows_baseline_mi(self, capsys):
        r = rf.precision(mis=(1.2, 1.1, 0.9), coding_precision=0.005, threshold_mi=1.08)
        r.summary()
        captured = capsys.readouterr().out
        assert "precision" in captured.lower()
        assert "Baseline MI" in captured
        assert "1.2" in captured
        assert "Coding precision" in captured
        assert "0.005" in captured

    def test_precision_has_no_single_estimate(self):
        """One row per tau: the baseline is read from details, and mi_estimate is None."""
        r = rf.precision(mis=(1.234, 1.0, 0.8), coding_precision=0.007)
        assert r.estimate is None
        assert r.get('baseline_mi') == 1.234
        assert r.get('coding_precision') == 0.007

    def test_summary_conditional_shows_components(self, capsys):
        rf.difference('conditional_mi', {'mi_xw_y': 1.25, 'mi_w_y': 0.43}, 0.82, function='conditional_mi').summary()
        captured = capsys.readouterr().out
        assert "NeuralMI Results  |  conditional_mi" in captured
        assert "0.8200" in captured
        assert "I(X,W;Y)" in captured
        assert "I(W;Y)" in captured

    def test_summary_transfer_shows_te(self, capsys):
        r = rf.difference('transfer_entropy', {'mi_both_pasts_target_future': 0.9, 'mi_target_past_target_future': 0.34,
                                               'estimate_reverse': 0.12, 'directionality_index': 0.65}, 0.56,
                          function='transfer_entropy')
        r.summary()
        captured = capsys.readouterr().out
        assert "NeuralMI Results  |  transfer_entropy" in captured
        assert "TE(source→target): 0.5600" in captured and "TE(target→source): 0.1200" in captured
        assert "Directionality" in captured

    @pytest.mark.parametrize('band, verdict', [(None, 'source → target dominates'), (0.7, '≈ symmetric')])
    @patch('matplotlib.pyplot.show')
    def test_the_transfer_plot_names_a_direction_beyond_direction_band(self, mock_show, band, verdict):
        r = rf.difference('transfer_entropy', {'mi_both_pasts_target_future': 0.9, 'mi_target_past_target_future': 0.34,
                                       'estimate_reverse': 0.12, 'directionality_index': 0.65}, 0.56)
        ax = r.plot(**({} if band is None else {'direction_band': band}))
        assert f'({verdict})' in ax.get_title()
        plt.close('all')


class TestToDict:
    """Results.to_dict() and Results.to_json()."""

    def test_to_dict_returns_dict(self):
        assert isinstance(rf.estimate().to_dict(), dict)

    def test_to_dict_keys(self):
        assert set(rf.estimate().to_dict().keys()) == {
            'estimate', 'settings', 'details', 'dataframe', 'repeats', 'view'}

    def test_to_dict_arrays_as_nested_lists(self):
        r = rf.estimate(embeddings={'embeddings_x': np.array([[0.1, 0.2], [0.3, 0.4]])})
        d = r.to_dict()
        emb = d['details']['0']['embeddings']['0']['embeddings_x']
        assert isinstance(emb, list) and isinstance(emb[0], list)
        assert abs(emb[0][0] - 0.1) < 1e-6

    def test_to_dict_2d_array_as_nested_lists(self):
        d = rf.pairwise(np.eye(3)).to_dict()
        matrix = d['details']['0']['estimate_matrix']
        assert isinstance(matrix, list)
        assert isinstance(matrix[0], list)

    def test_to_dict_numpy_scalars_as_numbers(self):
        r = rf.estimate()
        r.details[0] = {'count': np.int64(3), 'flag': np.bool_(True), 'value': np.float32('nan')}
        assert json.dumps(r.to_dict()['details']) == '{"0": {"count": 3, "flag": true, "value": null}}'

    def test_to_dict_training_history_included(self):
        d = rf.estimate(history=(0.1, 0.2, 0.3, 0.25)).to_dict()
        assert d['repeats'][0]['test_mi_history'] == pytest.approx([0.1, 0.2, 0.3, 0.25])

    def test_to_dict_dataframe_as_records(self):
        d = rf.estimate(mi=0.5).to_dict()
        assert d['dataframe'][0]['estimate_mean'] == 0.5
        assert d['dataframe'][0]['n_repeats'] == 1

    def test_to_json_history_roundtrip(self, tmp_path):
        history = [0.1, 0.2, 0.35, 0.3]
        fp = rf.estimate(mi=0.35, history=history).to_json(str(tmp_path))
        with open(fp) as f:
            data = json.load(f)
        assert data['repeats'][0]['test_mi_history'] == pytest.approx(history)


class TestRepeatsThatProducedNothing:
    """A repeat reported as 0 produced nothing. Averages use the other repeats."""

    @staticmethod
    def _aggregate(values):
        import warnings
        import pandas as pd
        from neural_mi.analysis.assemble import aggregate
        runs = pd.DataFrame({'config_id': [0] * len(values), 'repeat_id': range(len(values)),
                             'estimate': values, 'test_mi': [v / 2 for v in values]})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            frame = aggregate(runs, ['config_id'], mean_cols=['test_mi'])
        return frame.iloc[0], [str(w.message) for w in caught]

    def test_zeros_are_left_out_of_the_mean_and_spread(self):
        row, messages = self._aggregate([2.0, 2.2, 0.0, 1.8])
        assert row['estimate_mean'] == pytest.approx(2.0) and row['n_zero_repeats'] == 1 and row['n_repeats'] == 4
        assert row['estimate_std'] == pytest.approx(0.2)
        assert row['test_mi_mean'] == pytest.approx(1.0)       # the same repeats
        assert len(messages) == 1 and messages[0].startswith("1 of 4 repeats produced nothing")

    def test_all_zeros_report_zero(self):
        row, messages = self._aggregate([0.0, 0.0, 0.0])
        assert row['estimate_mean'] == 0.0 and row['n_zero_repeats'] == 3
        assert "no repeat that produced a value" in messages[0]

    def test_one_repeat_is_reported_as_it_is(self):
        row, messages = self._aggregate([0.0])
        assert row['estimate_mean'] == 0.0 and messages == []

    def test_the_null_is_averaged_the_same_way(self):
        """A trial's row is summarised over the same repeats as the observed row."""
        from neural_mi.analysis.permutation import row_values
        produced = {'rows': [{'config_id': 0, 'repeat_id': r, 'estimate': v, 'train_mi_raw': v - 0.1}
                             for r, v in enumerate([0.3, 0.0, 0.5])],
                    'details': {}, 'axis_keys': []}
        mi, raw = row_values(produced)[(0,)]
        assert mi == pytest.approx(0.4) and raw == pytest.approx(0.3)

    def test_measured_repeats_count_whatever_their_sign(self):
        """A difference's repeats carry their measured value: a negative one is part of the mean and the
        spread, and a negative mean is reported as 0 and kept in estimate_raw_mean."""
        from neural_mi.analysis.assemble import aggregate
        runs = pd.DataFrame({'config_id': 0, 'repeat_id': range(3), 'estimate': [0.075, 0.0, 0.0],
                             'estimate_raw': [0.075, -0.25, -0.30], 'estimate_reverse': [0.1, 0.0, 0.2],
                             'estimate_reverse_raw': [0.1, -0.4, 0.2]})
        row = aggregate(runs, ['config_id'], mean_cols=['estimate_reverse']).iloc[0]
        assert row['estimate_raw_mean'] == pytest.approx(-0.475 / 3) and row['estimate_mean'] == 0.0
        assert row['estimate_std'] == pytest.approx(np.std([0.075, -0.25, -0.30], ddof=1)) and row['n_zero_repeats'] == 0
        assert row['estimate_reverse_mean'] == 0.0                                  # the mean of -0.1 is floored


# ---------------------------------------------------------------------------
# A result names its quantity and the terms that its figure shows
# ---------------------------------------------------------------------------

class TestNamedQuantityTitle:
    COMPONENTS = {'mi_xw_y': 1.25, 'mi_w_y': 0.43}

    def test_a_mi_rate_result_names_itself_and_its_terms(self, capsys):
        """A call of mi_rate runs the analysis of conditional MI. Its result draws and summarises the terms and
        the quantity of mi_rate with their own names."""
        import neural_mi as nmi
        rng = np.random.default_rng(0)
        x = rng.normal(size=(600, 1)).astype(np.float32)
        y = (x + 0.5 * rng.normal(size=x.shape)).astype(np.float32)
        r = nmi.mi_rate(x, y, history_window=1, half_window_x=1, model=nmi.Model(embedding_dim=4, hidden_dim=16),
                        training=nmi.Training(max_epochs=2, batch_size=256), show_progress=False, seed=0)
        assert r.view['quantity'] == {'name': 'mi_rate', 'symbol': 'I(X_all;Y_0|Y_past)',
                                      'title': 'MI rate components'}
        assert r.view['terms'] == [['mi_xw_y', 'I(X_all,Y_past;Y_0)'], ['mi_w_y', 'I(Y_past;Y_0)']]
        ax = r.plot(show=False)
        assert ax.get_title() == 'MI rate components'
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            'I(X_all,Y_past;Y_0)', 'I(Y_past;Y_0)', 'I(X_all;Y_0|Y_past)']
        plt.close('all')
        r.summary()
        out = capsys.readouterr().out
        assert 'I(X_all;Y_0|Y_past):' in out and 'I(Y_past;Y_0):' in out and 'I(W;Y)' not in out

    def test_summary_names_the_quantity_once(self, capsys):
        """The heading names the function of the call, and with it the quantity. No row repeats it."""
        rf.difference('mi_rate', self.COMPONENTS, 0.82, function='mi_rate').summary()
        out = capsys.readouterr().out
        assert "NeuralMI Results  |  mi_rate" in out
        assert out.count("mi_rate") == 1

    def test_conditional_result_without_a_quantity_is_unchanged(self, capsys):
        r = rf.difference('conditional_mi', self.COMPONENTS, 0.82)
        ax = r.plot(show=False)
        assert ax.get_title() == 'Conditional MI components'
        plt.close('all')
        r.summary()
        assert 'quantity' not in capsys.readouterr().out

    def test_the_quantity_of_the_analysis_itself_is_not_repeated_in_the_title(self):
        components = {'mi_xw_y': 1.25, 'mi_x_y': 0.6, 'mi_w_y': 0.43}
        r = rf.difference('interaction_information', components, 0.22, function='interaction_information')
        ax = r.plot(show=False)
        assert ax.get_title() == 'Interaction information components'
        plt.close('all')



def test_a_result_that_holds_no_figure_says_so():
    with pytest.raises(ValueError, match=r"This result has no figure to draw, because its view names none\."):
        Results().plot(show=False)


# ---------------------------------------------------------------------------
# A result loaded from a file draws itself
# ---------------------------------------------------------------------------

def test_a_result_of_a_function_of_the_caller_is_saved_and_loads_in_a_new_process(tmp_path):
    """The record holds the text that names a function of the caller, so a lambda is saved and a new process loads
    the result without the function."""
    import subprocess
    import sys
    import neural_mi as nmi
    x = np.random.default_rng(0).standard_normal((300, 2))
    result = nmi.mi(x, x + np.random.default_rng(1).standard_normal((300, 2)),
                    evaluation=nmi.Evaluation(custom_smoothing_fn=lambda curve: np.asarray(curve, dtype=float)),
                    model=nmi.Model(embedding_dim=2, hidden_dim=8), training=nmi.Training(max_epochs=2),
                    device='cpu', show_progress=False, seed=0)
    assert result.settings['custom_smoothing_fn'].endswith('<lambda>')
    path = result.save(str(tmp_path / 'smoothed.pkl'))
    done = subprocess.run([sys.executable, '-c', 'import sys, neural_mi as nmi; nmi.Results.load(sys.argv[1]); print("loaded")',
                           path], capture_output=True, text=True, timeout=300)
    assert 'loaded' in done.stdout, done.stderr


def test_a_saved_result_loads_and_draws_without_the_analysis_package(tmp_path):
    """A result describes itself in its view, so that loading it, drawing it and printing its summary import no
    module of neural_mi.analysis. The subprocess loads the package without its __init__, because the __init__
    imports the whole library."""
    import subprocess
    import sys
    import textwrap
    results = {
        'estimate': rf.estimate(),
        'rigorous': rf.rigorous(),
        'mi_rate': rf.difference('mi_rate', {'mi_xw_y': 1.25, 'mi_w_y': 0.43}, 0.82, function='mi_rate'),
        'transfer': rf.difference('transfer_entropy', {'mi_both_pasts_target_future': 0.9, 'mi_target_past_target_future': 0.4}, 0.5),
        'sweep': rf.sweep(),
        'precision': rf.precision(threshold_mi=1.0, coding_precision=0.6),
        'lag': rf.make_results('estimate', [{'config_id': i, 'lag': lag, 'repeat_id': 0, 'estimate': v}
                                            for i, (lag, v) in enumerate(((0, 0.5), (1, 1.0)))],
                               config_keys=('lag',)),
    }
    paths = [result.save(str(tmp_path / f'{name}.pkl')) for name, result in results.items()]
    script = textwrap.dedent("""
        import importlib.util, sys, types
        import matplotlib
        matplotlib.use('Agg')
        found = importlib.util.find_spec('neural_mi')
        package = types.ModuleType('neural_mi')
        package.__path__ = list(found.submodule_search_locations)
        sys.modules['neural_mi'] = package
        from neural_mi.results import Results
        for path in sys.argv[1:]:
            result = Results.load(path)
            result.plot(show=False)
            result.summary()
        print('ANALYSIS', sorted(name for name in sys.modules if name.startswith('neural_mi.analysis')))
    """)
    done = subprocess.run([sys.executable, '-c', script, *paths], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert 'ANALYSIS []' in done.stdout


# ---------------------------------------------------------------------------
# plot() of an estimate without a training history is a bar
# ---------------------------------------------------------------------------

class TestPlotWithoutTrainingHistory:
    @staticmethod
    def _ksg_estimate():
        rng = np.random.default_rng(0)
        x = rng.normal(size=(300, 1)).astype(np.float32)
        y = x + rng.normal(size=(300, 1)).astype(np.float32)
        import neural_mi as nmi
        return nmi.mi(x, y, estimator=nmi.Estimator('ksg'), seed=0, verbose=False, show_progress=False)

    def test_ksg_estimate_plots_one_bar(self):
        r = self._ksg_estimate()
        ax = r.plot(show=False)
        assert len(ax.patches) == 1
        assert ax.patches[0].get_height() == pytest.approx(r.estimate)
        plt.close('all')

    def test_spread_over_repeats_is_drawn(self):
        r = rf.estimate()
        r.repeats = r.repeats.drop(columns='test_mi_history')
        r.dataframe['estimate_std'] = 0.05
        ax = r.plot(show=False)
        assert len(ax.patches) == 1
        assert len(ax.collections) >= 1 or len(ax.lines) > 1
        plt.close('all')

    def test_a_result_with_neither_history_nor_value_still_raises(self):
        r = rf.estimate()
        r.repeats = r.repeats.drop(columns='test_mi_history')
        r.dataframe['estimate_mean'] = float('nan')
        with pytest.raises(ValueError, match='no training history'):
            r.plot(show=False)


def _summary(result, capsys):
    result.summary()
    return capsys.readouterr().out


def _pairs(matrix, pairs, n_channels, lags=(0,), units='bits'):
    """A result of pairs with one configuration for each lag. The matrix of configuration ``c`` holds ``matrix``
    times ``c + 1``. ``n_channels`` is one number for the pairs of one signal and two for the pairs of two signals,
    as the call writes it."""
    matrix = np.asarray(matrix, dtype=float)
    rows = [{'config_id': cid, 'lag': lag, 'channel_x': i, 'channel_y': j, 'repeat_id': 0,
             'estimate': float(matrix[i, j]) * (cid + 1)} for cid, lag in enumerate(lags) for i, j in pairs]
    details = {cid: {'estimate_matrix': matrix * (cid + 1), 'n_channels': n_channels} for cid in range(len(lags))}
    return rf.make_results('pairwise', rows, config_keys=('lag',) if len(lags) > 1 else (),
                           axis_keys=('channel_x', 'channel_y'), details=details, units=units)


class TestTheSummaryOfThePairs:
    """summary() gives the size of the matrix of the pairs and the range of the cells in which the figure of the
    matrix writes a number (visualize.figures.cells_without_estimate)."""

    ONE_SIGNAL = [[0.0, 0.2, 0.5], [0.2, 0.0, 0.3], [0.5, 0.3, 0.0]]

    def test_the_range_of_the_pairs_of_one_signal_leaves_out_the_diagonal(self, capsys):
        out = _summary(rf.pairwise(np.array(self.ONE_SIGNAL)), capsys)
        assert "  MI matrix   : 3 × 3, range 0.2000 to 0.5000 bits\n" in out

    def test_a_cell_of_the_diagonal_counts_where_the_rows_hold_its_pair(self, capsys):
        # Under a lag the pair of a channel with itself is estimated. The other two cells of the diagonal hold nothing.
        matrix = [[0.1, 0.2, 0.5], [0.2, 0.0, 0.3], [0.5, 0.3, 0.0]]
        out = _summary(_pairs(matrix, [(0, 0), (0, 1), (0, 2), (1, 2)], 3), capsys)
        assert "  MI matrix   : 3 × 3, range 0.1000 to 0.5000 bits\n" in out

    def test_the_pairs_of_two_signals_count_every_cell(self, capsys):
        matrix = [[0.4, 0.2, 0.5], [0.2, 0.1, 0.3], [0.5, 0.3, 0.6]]
        pairs = [(i, j) for i in range(3) for j in range(3)]
        assert "  MI matrix   : 3 × 3, range 0.1000 to 0.6000 bits\n" in _summary(_pairs(matrix, pairs, (3, 3)), capsys)

    def test_the_entries_that_a_list_of_pairs_leaves_at_0_do_not_count(self, capsys):
        """reference/USING.md says of a list of pairs that the other entries of the matrix stay 0. They are no
        estimates, so the range leaves them out."""
        matrix = np.zeros((3, 3))
        matrix[0, 0] = 0.5821
        out = _summary(_pairs(matrix, [(0, 0)], (3, 3)), capsys)
        assert "  MI matrix   : 3 × 3, range 0.5821 to 0.5821 bits\n" in out

    def test_an_estimate_of_0_counts(self, capsys):
        matrix = [[0.4, 0.0], [0.3, 0.2]]
        out = _summary(_pairs(matrix, [(0, 0), (0, 1)], (2, 2)), capsys)
        assert "  MI matrix   : 2 × 2, range 0.0000 to 0.4000 bits\n" in out

    def test_the_range_is_in_the_units_of_the_result(self, capsys):
        out = _summary(rf.pairwise(np.array(self.ONE_SIGNAL), units='nats'), capsys)
        assert "  MI matrix   : 3 × 3, range 0.2000 to 0.5000 nats\n" in out

    def test_each_configuration_has_its_line(self, capsys):
        out = _summary(_pairs(self.ONE_SIGNAL, [(0, 1), (0, 2), (1, 2)], 3, lags=(0, 1)), capsys)
        assert "  MI matrix   : 3 × 3, range 0.2000 to 0.5000 bits  (configuration 0)\n" in out
        assert "  MI matrix   : 3 × 3, range 0.4000 to 1.0000 bits  (configuration 1)\n" in out

    def test_the_summary_and_the_figure_read_the_same_cells(self, capsys):
        """The numbers that the figure writes are the values that the range covers."""
        for result in (rf.pairwise(np.array(self.ONE_SIGNAL)),
                       _pairs([[0.1, 0.2, 0.5], [0.2, 0.0, 0.3], [0.5, 0.3, 0.0]], [(0, 0), (0, 1), (0, 2), (1, 2)], 3),
                       _pairs([[0.4, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.6]], [(0, 0), (2, 2)], (3, 3))):
            ax = result.plot(show=False, fmt='.4f')
            written = [float(t.get_text()) for t in ax.texts]
            plt.close('all')
            assert f"range {min(written):.4f} to {max(written):.4f} bits" in _summary(result, capsys)


def _precision(configs, units='bits'):
    """A result of coding_precision() with one configuration for each entry of ``configs``, the details of that
    configuration."""
    rows = [{'config_id': cid, 'hidden_dim': 8 * (cid + 1), 'corruption_level': tau, 'estimate': 1.0}
            for cid in range(len(configs)) for tau in (0.0, 0.5)]
    return rf.make_results('coding_precision', rows, config_keys=('hidden_dim',) if len(configs) > 1 else (),
                           axis_keys=('corruption_level',), details=dict(enumerate(configs)), units=units)


class TestTheSummaryOfCodingPrecision:
    """summary() gives the MI on the clean data and the MI at the threshold with the units of the result, and the
    lines of each configuration."""

    ENTRY = {'baseline_mi': 1.2, 'coding_precision': 0.005, 'threshold_mi': 1.08}

    @pytest.mark.parametrize('units', ['bits', 'nats'])
    def test_the_two_values_of_mi_have_the_units_of_the_result(self, capsys, units):
        out = _summary(_precision([self.ENTRY], units=units), capsys)
        assert f"  Baseline MI : 1.2 {units}\n" in out and f"  Threshold MI: 1.08 {units}\n" in out
        # The precision is a corruption level, so it has no unit of information.
        assert "  Coding precision τ: 0.005\n" in out

    def test_each_configuration_has_its_lines(self, capsys):
        out = _summary(_precision([self.ENTRY, {'baseline_mi': 0.9, 'coding_precision': 0.02, 'threshold_mi': 0.81}]), capsys)
        for line in ("  Baseline MI : 1.2 bits  (configuration 0)", "  Coding precision τ: 0.005  (configuration 0)",
                     "  Threshold MI: 1.08 bits  (configuration 0)", "  Baseline MI : 0.9 bits  (configuration 1)",
                     "  Coding precision τ: 0.02  (configuration 1)", "  Threshold MI: 0.81 bits  (configuration 1)"):
            assert line + "\n" in out

    def test_a_value_that_the_result_does_not_have_reads_none(self, capsys):
        out = _summary(_precision([{'baseline_mi': 1.2, 'coding_precision': None, 'threshold_mi': None}]), capsys)
        for line in ("  Baseline MI : 1.2 bits", "  Coding precision τ: (none)", "  Threshold MI: (none)"):
            assert line + "\n" in out


class TestCompareNamesTheFiguresThatItsResultsDraw:
    """compare() refuses results that draw different figures and names the figure of each. A result over a swept key
    names no overlay in its view and draws curves."""

    @pytest.mark.parametrize('results, drawn', [
        (lambda: [rf.estimate(), rf.sweep()], 'curves, training'),
        (lambda: [rf.sweep(), rf.rigorous()], 'curves, extrapolations'),
        (lambda: [rf.estimate(), rf.rigorous()], 'extrapolations, training'),
    ])
    def test_the_refusal_names_each_figure(self, results, drawn):
        with pytest.raises(ValueError) as refused:
            Results.compare(results(), show=False)
        assert str(refused.value) == ("compare() overlays results that draw the same figure. These results draw "
                                      f"{drawn}.")
        plt.close('all')


def _strict(text):
    """``text`` read as JSON by a reader that takes neither NaN nor an infinity."""
    def refuse(word):
        raise ValueError(f"{word} is no value of JSON")
    return json.loads(text, parse_constant=refuse)


class TestTheExportHoldsValuesThatJSONCanStore:
    """reference/USING.md says that to_dict() converts every field into values that JSON can store. JSON has no value
    for NaN or for an infinity, so a number that is not finite becomes None."""

    @staticmethod
    def _with_numbers_that_are_not_finite():
        rows = [{'config_id': 0, 'repeat_id': 0, 'estimate': 0.5, 'curvature_t': float('inf')}]
        details = {0: {'plateau_mi': [float('nan'), 0.3], 'cells': np.array([[0.1, np.nan], [-np.inf, 0.2]]),
                       'one_number': np.float64('nan')}}
        return rf.make_results('estimate', rows, details=details, warn_held_out_shortfall_above=float('inf'))

    def test_a_number_that_is_not_finite_becomes_none(self):
        exported = self._with_numbers_that_are_not_finite().to_dict()
        # The spread of one repeat is NaN in the result.
        assert exported['dataframe'][0]['estimate_std'] is None
        assert exported['repeats'][0]['curvature_t'] is None
        assert exported['settings']['warn_held_out_shortfall_above'] is None
        assert exported['details']['0']['plateau_mi'] == [None, 0.3]
        assert exported['details']['0']['cells'] == [[0.1, None], [None, 0.2]]
        assert exported['details']['0']['one_number'] is None
        json.dumps(exported, allow_nan=False)

    def test_the_other_values_stay(self):
        exported = self._with_numbers_that_are_not_finite().to_dict()
        assert exported['estimate'] == 0.5 and exported['dataframe'][0]['estimate_mean'] == 0.5
        assert exported['dataframe'][0]['n_repeats'] == 1 and exported['settings']['units'] == 'bits'

    def test_the_result_keeps_its_numbers(self):
        result = self._with_numbers_that_are_not_finite()
        result.to_dict()
        assert math.isnan(result.dataframe['estimate_std'].iloc[0])
        assert result.settings['warn_held_out_shortfall_above'] == float('inf')
        assert np.isnan(result.details[0]['cells'][0, 1])

    @pytest.mark.parametrize('result', [
        lambda: rf.estimate(), lambda: rf.sweep(), lambda: rf.rigorous(), lambda: rf.precision(coding_precision=None),
        lambda: rf.pairwise(np.array([[0.0, 0.3], [0.3, 0.0]])),
        lambda: rf.difference('conditional_mi', {'mi_xw_y': 1.25, 'mi_w_y': 0.43}, 0.82),
    ], ids=['estimate', 'grid', 'rigorous', 'coding_precision', 'pairs', 'difference'])
    def test_a_strict_reader_takes_the_export_of_every_analysis(self, result, tmp_path):
        result = result()
        json.dumps(result.to_dict(), allow_nan=False)
        with open(result.to_json(str(tmp_path))) as f:
            assert set(_strict(f.read())) == {'estimate', 'settings', 'details', 'dataframe', 'repeats', 'view'}

    def test_a_strict_reader_takes_the_file_of_a_call(self, tmp_path):
        """One repeat of a call gives a spread of NaN, and a threshold that the caller turned off is an infinity."""
        import neural_mi as nmi
        import warnings
        rng = np.random.default_rng(0)
        x = rng.normal(size=(300, 2))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.mi(x, x + rng.normal(size=(300, 2)), training=nmi.Training(max_epochs=2, batch_size=64),
                            model=nmi.Model(hidden_dim=8, n_layers=1, embedding_dim=2), seed=0, show_progress=False,
                            evaluation=nmi.Evaluation(warn_held_out_shortfall_above=float('inf')))
        assert math.isnan(result.dataframe['estimate_std'].iloc[0])
        with open(result.to_json(str(tmp_path))) as f:
            data = _strict(f.read())
        assert data['dataframe'][0]['estimate_std'] is None
        assert data['settings']['warn_held_out_shortfall_above'] is None
        assert data['estimate'] == pytest.approx(result.estimate)
