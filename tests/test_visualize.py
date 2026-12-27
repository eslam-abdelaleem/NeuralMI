# tests/test_visualize.py
"""The plotting functions and the plot that ``Results`` makes for each analysis.

Covers:
  - the publication style, sweep curves and the bias-correction fit
  - the estimate plot and its conservative_epoch marker
  - the dimensionality plot: the MI against embedding dimension
  - conditional and transfer plots
  - Results.compare() for estimates
  - the rigorous plot's is_reliable=False annotation
  - the units that a call of plot() or of compare() names
"""
import functools
import sys
import warnings

import pytest
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.ticker import FixedLocator
from unittest.mock import patch

from neural_mi.results import Results
from neural_mi.visualize.animate import _fit_reducer
from tests import results_factory as rf
from neural_mi.visualize.plot import (
    set_publication_style,
    plot_sweep_curve,
    plot_rigorous_fit,
    plot_dimensionality_curve,
    plot_sweep_heatmap,
    plot_sweep_bar,
    plot_embeddings,
)


# ---------------------------------------------------------------------------
# Publication style, sweep curves and the bias-correction fit
# ---------------------------------------------------------------------------

def test_set_publication_style_runs_without_error():
    """Tests that set_publication_style can be called without raising an error."""
    try:
        set_publication_style()
    except Exception as e:
        pytest.fail(f"set_publication_style raised an exception: {e}")

@pytest.fixture
def sweep_results_df():
    """Provides a sample DataFrame from a parameter sweep."""
    data = {
        'embedding_dim': [4, 8, 16, 32],
        'estimate_mean': [0.5, 0.9, 1.2, 1.25],
        'estimate_std': [0.1, 0.12, 0.11, 0.15]
    }
    return pd.DataFrame(data)

@pytest.fixture
def rigorous_results_df():
    """Provides a sample DataFrame from a rigorous analysis."""
    gammas = np.repeat(np.arange(1, 6), 5)
    train_mi = 1.0 / gammas + 0.5 + np.random.randn(len(gammas)) * 0.1
    data = {'n_chunks': gammas, 'train_mi': train_mi}
    return pd.DataFrame(data)

@patch('matplotlib.pyplot.show')
def test_plot_sweep_curve_runs_without_error(mock_show, sweep_results_df):
    """Tests that plot_sweep_curve can be called without raising an error."""
    fig, ax = plt.subplots(1, 1)
    try:
        plot_sweep_curve(sweep_results_df, 'embedding_dim', ax=ax)
    except Exception as e:
        pytest.fail(f"plot_sweep_curve raised an exception: {e}")

@pytest.mark.parametrize('more, labels', [
    (dict(true_value=8), ['True Value = 8']),
    (dict(estimated_values=16), ['Estimated = 16']),
    (dict(estimated_values={'MLE': 8, 'MI': 16}), ['Est. (MLE) = 8', 'Est. (MI) = 16']),
])
def test_a_sweep_curve_draws_a_known_value_and_estimated_values(sweep_results_df, more, labels):
    """A known value of the swept setting is a dashed vertical line, and each estimated value a dotted one."""
    fig, ax = plt.subplots(1, 1)
    plot_sweep_curve(sweep_results_df, 'embedding_dim', ax=ax, show=False, **more)
    assert [line.get_label() for line in ax.get_lines()][1:] == labels
    plt.close(fig)

@patch('matplotlib.pyplot.show')
def test_plot_rigorous_fit_runs_without_error(mock_show, rigorous_results_df):
    """Tests that plot_rigorous_fit can be called without raising an error."""
    fig, ax = plt.subplots(1, 1)
    corrected_result = {
        'slope': -0.5,
        'estimate': 0.55,
        'estimate_error': 0.05,
        'n_chunks_used': list(range(1, 6))
    }
    try:
        plot_rigorous_fit(rigorous_results_df, corrected_result, ax=ax)
    except Exception as e:
        pytest.fail(f"plot_rigorous_fit raised an exception: {e}")

@patch('neural_mi.results.plot_sweep_curve')
def test_results_plot_dispatcher_for_sweep(mock_plot_sweep):
    """Results.plot() draws a result over several configurations as MI against the
    swept key."""
    rf.sweep().plot(show=False)
    mock_plot_sweep.assert_called_once()
    assert mock_plot_sweep.call_args.kwargs['param_col'] == 'embedding_dim'

@patch('neural_mi.visualize.plot.plot_rigorous_fit')
def test_results_plot_dispatcher_for_rigorous(mock_plot_bias):
    """Results.plot() draws a rigorous result's extrapolation, once per repeat."""
    rf.rigorous().plot(show=False)
    mock_plot_bias.assert_called_once()
    ladder, fit = mock_plot_bias.call_args.args[:2]
    assert set(ladder['n_chunks']) == {1, 2, 3, 4, 5}
    assert fit['estimate'] == 0.55


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rigorous_df():
    gammas = np.repeat(np.arange(1, 5), 4)
    train_mi = 1.0 / gammas + 0.5 + np.random.default_rng(0).normal(0, 0.05, len(gammas))
    return pd.DataFrame({'n_chunks': gammas, 'train_mi': train_mi})


@pytest.fixture
def rigorous_details():
    return {
        'slope': -0.4,
        'estimate': 0.52,
        'estimate_error': 0.04,
        'n_chunks_used': [1, 2, 3, 4],
    }


def _rigorous_result(fit=None, n_repeats=1):
    """A rigorous result with one ladder and fit per repeat."""
    base = {'estimate': 0.52, 'slope': -0.4, 'estimate_error': 0.04, 'n_chunks_used': [1, 2, 3, 4]}
    return rf.rigorous(fits=[{**base, **(fit or {})} for _ in range(n_repeats)],
                       gammas=range(1, 5))


def _dim_rows(splits=(0,)):
    """runs of a result of dimensionality(): two restarts at each embedding
    dimension of each split, saturating at 2 dimensions."""
    rows = []
    for s in splits:
        for k, curve in ((1, 1.0), (2, 1.9), (3, 2.0), (16, 2.0)):
            for r in range(2):
                rows.append({'config_id': 0, 'channel_split_id': s, 'embedding_dim': k, 'repeat_id': r,
                             'estimate': curve - 0.1 * r, 'best_restart_mi': curve, 'mi_running_max': curve})
    return rows


def _dim_details(splits=(0,)):
    return {'dimension_at_most': 2, 'dimension_at_most_per_split': {s: 2 for s in splits},
            'plateau_mi': {s: 2.0 for s in splits}, 'plateau_fraction': 0.95, 'reference_dim': 16,
            'participation_ratio_singular': 2.1}


# ---------------------------------------------------------------------------
# estimate plot: conservative_epoch marker
# ---------------------------------------------------------------------------

class TestAMissingPackageOfTheExtraViz:
    """Every refusal of a missing package of the extra ``viz`` gives the one instruction that installs the extra."""

    @pytest.mark.parametrize('method, module, package', [
        ('pca', 'sklearn', 'scikit-learn'), ('tsne', 'sklearn', 'scikit-learn'), ('umap', 'umap', 'umap-learn')])
    def test_plot_embeddings(self, monkeypatch, method, module, package):
        for name in (module, f'{module}.decomposition', f'{module}.manifold'):
            monkeypatch.setitem(sys.modules, name, None)
        with pytest.raises(ImportError) as error:
            plot_embeddings(np.zeros((20, 4)), reduction_method=method, show=False)
        assert str(error.value).endswith(f'requires {package}. Install it with: pip install "neural_mi[viz]"')

    @pytest.mark.parametrize('method, module, package', [
        ('pca', 'sklearn', 'scikit-learn'), ('umap', 'umap', 'umap-learn')])
    def test_the_animation(self, monkeypatch, method, module, package):
        for name in (module, f'{module}.decomposition'):
            monkeypatch.setitem(sys.modules, name, None)
        with pytest.raises(ImportError) as error:
            _fit_reducer([np.zeros((20, 4))], 2, method)
        assert str(error.value) == (f'{method.upper()} requires {package}. Install it with: '
                                    f'pip install "neural_mi[viz]"')


class TestEstimatePlotConservativeEpoch:

    @staticmethod
    def _vline_xs(ax):
        return [line.get_xdata()[0] for line in ax.lines
                if len(line.get_xdata()) == 2 and line.get_xdata()[0] == line.get_xdata()[1]]

    @patch('matplotlib.pyplot.show')
    def test_conservative_epoch_line_present(self, mock_show):
        """When the repeat records a conservative_epoch, a vertical line marks it."""
        r = rf.estimate(mi=0.48, history=(0.1, 0.3, 0.5, 0.48, 0.52, 0.50), best_epoch=4,
                        conservative_epoch=2)
        ax = r.plot(show=False)
        assert 2 in self._vline_xs(ax), self._vline_xs(ax)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_conservative_epoch_not_present_no_extra_line(self, mock_show):
        """Without conservative_epoch, only the best_epoch line appears."""
        ax = rf.estimate(mi=0.5, history=(0.1, 0.3, 0.5, 0.48), best_epoch=2).plot(show=False)
        assert self._vline_xs(ax) == [2]
        plt.close('all')

    @pytest.mark.parametrize('peak, lines', [(4, [2, 4]), (2, [2])], ids=['another epoch', 'the same epoch'])
    def test_the_peak_of_the_smoothed_curve_has_a_line_at_another_epoch(self, peak, lines):
        ax = rf.estimate(mi=0.5, history=(0.1, 0.3, 0.5, 0.48, 0.52), best_epoch=2, peak_epoch=peak).plot(show=False)
        assert self._vline_xs(ax) == lines
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert ('Peak of the smoothed curve (4)' in labels) == (peak == 4)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_several_repeats_draw_one_curve_each(self, mock_show):
        rows = [{'config_id': 0, 'repeat_id': rid, 'estimate': 0.4, 'test_mi_history': [0.1, 0.3, 0.4]}
                for rid in range(3)]
        ax = rf.make_results('estimate', rows).plot(show=False)
        labels = {t.get_text() for t in ax.get_legend().get_texts()}
        assert {'repeat 0', 'repeat 1', 'repeat 2'} <= labels
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_a_repeat_whose_network_failed_to_train_has_no_curve(self, mock_show):
        """The other repeats keep the colours that they have beside a network that trained."""
        def curves(failed):
            rows = [{'config_id': 0, 'repeat_id': rid, 'estimate': np.nan if rid == failed else 0.4,
                     **({} if rid == failed else {'test_mi_history': [0.1, 0.3, 0.4]})} for rid in range(3)]
            ax = rf.make_results('estimate', rows).plot(show=False)
            found = {line.get_label(): line.get_color() for line in ax.lines if len(line.get_xdata()) == 3}
            plt.close('all')
            return found
        every = curves(None)
        assert sorted(every) == ['repeat 0', 'repeat 1', 'repeat 2']
        for failed in range(3):
            assert curves(failed) == {name: c for name, c in every.items() if name != f'repeat {failed}'}


# ---------------------------------------------------------------------------
# dimensionality plot: the MI against embedding dimension
# ---------------------------------------------------------------------------

class TestDimensionalityPlot:

    @patch('matplotlib.pyplot.show')
    def test_dispatch_via_results_plot(self, mock_show):
        r = rf.make_results('dimensionality', _dim_rows(), details={0: _dim_details()},
                            axis_keys=('channel_split_id', 'embedding_dim'))
        ax = r.plot(show=False)
        assert 'at most 2' in ax.get_title()
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_the_curve_the_threshold_and_the_reading_are_drawn(self, mock_show):
        import pandas as pd
        ax = plot_dimensionality_curve(pd.DataFrame(_dim_rows()), _dim_details(), show=False)
        curve = [line for line in ax.lines if len(line.get_xdata()) == 4]
        assert list(curve[0].get_ydata()) == [1.0, 1.9, 2.0, 2.0]
        assert any(list(line.get_xdata()) == [2, 2] for line in ax.lines)
        assert any(list(line.get_ydata()) == [1.9, 1.9] for line in ax.lines)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_every_split_gets_its_own_curve(self, mock_show):
        import pandas as pd
        ax = plot_dimensionality_curve(pd.DataFrame(_dim_rows((0, 1, 2))), _dim_details((0, 1, 2)),
                                       show=False)
        labels = {t.get_text() for t in ax.get_legend().get_texts()}
        assert {'split 0', 'split 1', 'split 2'} <= labels
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_a_result_whose_every_network_failed_has_an_empty_figure(self, mock_show):
        import pandas as pd
        repeats = pd.DataFrame(_dim_rows()).assign(estimate=np.nan, best_restart_mi=np.nan, mi_running_max=np.nan)
        details = {'dimension_at_most': None, 'dimension_at_most_per_split': {0: None}, 'plateau_mi': {0: np.nan},
                   'plateau_fraction': 0.95, 'reference_dim': 16, 'participation_ratio_singular': np.nan}
        ax = plot_dimensionality_curve(repeats, details, show=False)
        ax.figure.canvas.draw()
        assert ax.get_xscale() == 'log' and list(ax.get_xticks()) == [1, 2, 3, 16]
        plt.close('all')

    def test_runs_without_a_curve_raise_a_clear_error(self):
        import pandas as pd
        with pytest.raises(ValueError, match=r"no fits of a curve of dimensionality\(\)"):
            plot_dimensionality_curve(pd.DataFrame(), {})

    @patch('matplotlib.pyplot.show')
    def test_accepts_external_axes(self, mock_show):
        import pandas as pd
        fig, ax_in = plt.subplots()
        ax_out = plot_dimensionality_curve(pd.DataFrame(_dim_rows()), _dim_details(), ax=ax_in,
                                           show=False)
        assert ax_out is ax_in
        plt.close('all')


# ---------------------------------------------------------------------------
# plot_rigorous_fit return value
# ---------------------------------------------------------------------------

@patch('matplotlib.pyplot.show')
def test_the_mean_per_gamma_uses_the_rungs_the_fit_used(mock_show, rigorous_df, rigorous_details):
    """A rung that the fit left out (the column left_out of the ladder) and a gamma the fit dropped show as
    points but stay out of the mean."""
    df = rigorous_df.assign(left_out=False)
    df.loc[df.index[0], ['train_mi', 'left_out']] = [9.0, True]   # at gamma 1
    fit = {**rigorous_details, 'n_chunks_used': [1, 2, 3]}
    fig, ax = plt.subplots()
    plot_rigorous_fit(df, fit, ax=ax)
    mean_line = next(line for line in ax.lines if line.get_label() == 'Mean MI per Gamma')
    kept = df[~df['left_out'].astype(bool) & df['n_chunks'].isin([1, 2, 3])]
    assert np.allclose(mean_line.get_ydata(), kept.groupby('n_chunks')['train_mi'].mean().to_numpy())
    plt.close('all')


class TestBiasCorrectionFitReturn:

    @patch('matplotlib.pyplot.show')
    def test_returns_axes(self, mock_show, rigorous_df, rigorous_details):
        """plot_rigorous_fit must return the axes it drew on."""
        fig, ax = plt.subplots()
        returned = plot_rigorous_fit(rigorous_df, rigorous_details, ax=ax)
        assert returned is ax
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_creates_axes_when_none(self, mock_show, rigorous_df, rigorous_details):
        """When ax=None, the function creates and returns a new axes."""
        returned = plot_rigorous_fit(rigorous_df, rigorous_details)
        assert isinstance(returned, plt.Axes)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_default_appearance_unchanged_without_label_or_color(
        self, mock_show, rigorous_df, rigorous_details
    ):
        """label=None, color=None give the single-result look: black mean line,
                red fit and marker, three descriptive legend entries.
        """
        ax = plot_rigorous_fit(rigorous_df, rigorous_details)
        colors = {l.get_color() for l in ax.lines}
        assert colors == {'black', 'red'}
        legend_labels = {l.get_label() for l in ax.lines if not l.get_label().startswith('_')}
        assert legend_labels == {'Mean MI per Gamma', 'WLS Extrapolation'}
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_color_kwarg_applied_to_all_elements(self, mock_show, rigorous_df, rigorous_details):
        """color= reaches every drawn element: the points, the mean line and the fit."""
        ax = plot_rigorous_fit(rigorous_df, rigorous_details, color='blue')
        colors = {l.get_color() for l in ax.lines}
        assert colors == {'blue'}, f"Expected all elements in 'blue', got {colors}"
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_label_kwarg_collapses_to_one_legend_entry(self, mock_show, rigorous_df, rigorous_details):
        """label= gives one legend entry per result, so the overlays in
        Results.compare() carry the caller's labels."""
        ax = plot_rigorous_fit(rigorous_df, rigorous_details, label='Condition A')
        legend_labels = [l.get_label() for l in ax.lines if not l.get_label().startswith('_')]
        assert legend_labels == ['Condition A'], f"Expected one clean entry, got {legend_labels}"
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_two_overlaid_calls_stay_visually_distinct(self, mock_show, rigorous_df, rigorous_details):
        """The actual compare() scenario: two calls on one shared ax must not
        collide into identical-looking, identically-labeled series."""
        fig, ax = plt.subplots()
        plot_rigorous_fit(rigorous_df, rigorous_details, ax=ax,
                                  label='A', color='blue', show=False)
        plot_rigorous_fit(rigorous_df, rigorous_details, ax=ax,
                                  label='B', color='green', show=False)
        legend_labels = [l.get_label() for l in ax.lines if not l.get_label().startswith('_')]
        assert legend_labels == ['A', 'B']
        colors = [l.get_color() for l in ax.lines if not l.get_label().startswith('_')]
        assert colors == ['blue', 'green']
        plt.close('all')


# ---------------------------------------------------------------------------
# plots of conditional MI and of transfer entropy
# ---------------------------------------------------------------------------

class TestConditionalPlot:

    @staticmethod
    def _result():
        return rf.difference('conditional_mi', {'mi_xw_y': 1.25, 'mi_w_y': 0.43}, 0.82)

    @patch('matplotlib.pyplot.show')
    def test_conditional_plot_returns_axes(self, mock_show):
        ax = self._result().plot(show=False)
        assert isinstance(ax, plt.Axes)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_conditional_plot_has_three_bars(self, mock_show):
        """Both components and their difference are drawn."""
        ax = self._result().plot(show=False)
        assert len(ax.patches) == 3
        assert [t.get_text() for t in ax.get_xticklabels()] == ['I(X,W;Y)', 'I(W;Y)', 'I(X;Y|W)']
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_interaction_plot_has_four_bars(self, mock_show):
        r = rf.difference('interaction_information', {'mi_xw_y': 1.0, 'mi_x_y': 0.5, 'mi_w_y': 0.4}, 0.1)
        ax = r.plot(show=False)
        assert len(ax.patches) == 4
        plt.close('all')


class TestTransferPlot:

    @staticmethod
    def _result(both_directions=True):
        comps = {'mi_both_pasts_target_future': 0.9, 'mi_target_past_target_future': 0.34}
        if both_directions:
            comps.update(estimate_reverse=0.12, directionality_index=0.65)
        return rf.difference('transfer_entropy', comps, 0.56)

    @patch('matplotlib.pyplot.show')
    def test_transfer_plot_returns_axes(self, mock_show):
        ax = self._result().plot(show=False)
        assert isinstance(ax, plt.Axes)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_transfer_two_bars_with_both_directions(self, mock_show):
        ax = self._result().plot(show=False)
        assert len(ax.patches) == 2
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_transfer_one_bar_when_unidirectional(self, mock_show):
        ax = self._result(both_directions=False).plot(show=False)
        assert len(ax.patches) == 1
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_transfer_di_in_title(self, mock_show):
        ax = self._result().plot(show=False)
        assert '0.65' in ax.get_title() or 'Directionality' in ax.get_title()
        plt.close('all')


# ---------------------------------------------------------------------------
# Results.compare() for estimates
# ---------------------------------------------------------------------------

class TestCompareEstimates:

    @patch('matplotlib.pyplot.show')
    def test_compare_estimate_returns_axes(self, mock_show):
        r1 = rf.estimate(history=(0.1, 0.3, 0.5, 0.48), best_epoch=2)
        r2 = rf.estimate(history=(0.05, 0.25, 0.45, 0.50), best_epoch=3)
        ax = Results.compare([r1, r2], labels=['Run A', 'Run B'], show=False)
        assert isinstance(ax, plt.Axes)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_compare_estimate_overlays_two_curves(self, mock_show):
        """Two estimate results give two history curves."""
        r1 = rf.estimate(history=(0.1, 0.3, 0.5, 0.48), best_epoch=None)
        r2 = rf.estimate(history=(0.05, 0.25, 0.45, 0.50), best_epoch=None)
        ax = Results.compare([r1, r2], show=False)
        assert len([l for l in ax.lines if len(l.get_xdata()) == 4]) == 2
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_compare_estimate_missing_history_raises(self, mock_show):
        r1 = rf.estimate(history=(0.1, 0.3))
        r2 = rf.estimate(history=None)
        with pytest.raises(ValueError, match="test_mi_history"):
            Results.compare([r1, r2], show=False)

    @patch('matplotlib.pyplot.show')
    def test_compare_refuses_a_result_with_several_repeats(self, mock_show):
        """compare() overlays one curve per result; drawing only the first repeat
        of a result would drop the others without saying so."""
        rows = [{'config_id': 0, 'repeat_id': rid, 'estimate': 0.4, 'test_mi_history': [0.1, 0.4]}
                for rid in range(2)]
        repeated = rf.make_results('estimate', rows)
        with pytest.raises(ValueError, match="holds 2 repeats"):
            Results.compare([rf.estimate(), repeated], show=False)

    @patch('matplotlib.pyplot.show')
    def test_compare_overlays_curves_over_one_swept_key(self, mock_show):
        """Each result's curve carries its own label. plot_sweep_curve once passed the label beside its own
        and every overlay of curves failed."""
        ax = Results.compare([rf.sweep(), rf.sweep(means=(0.4, 0.8, 1.0, 1.1))], labels=['a', 'b'], show=False)
        assert [line.get_label() for line in ax.get_lines()] == ['a', 'b']

    @patch('matplotlib.pyplot.show')
    def test_compare_needs_one_swept_key_for_other_analyses(self, mock_show):
        r1, r2 = rf.precision(), rf.precision()
        with pytest.raises(ValueError, match="exactly one swept key"):
            Results.compare([r1, r2], show=False)


# ---------------------------------------------------------------------------
# rigorous plot is_reliable=False annotation
# ---------------------------------------------------------------------------

class TestRigorousReliabilityAnnotation:

    @patch('matplotlib.pyplot.show')
    def test_unreliable_annotation_appears(self, mock_show):
        ax = _rigorous_result({'is_reliable': False, 'has_high_leverage': True}).plot(show=False)
        texts = [t.get_text() for t in ax.texts]
        assert any('unreliable' in t.lower() or '⚠' in t for t in texts), texts
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_reliable_annotation_appears(self, mock_show):
        ax = _rigorous_result({'is_reliable': True}).plot(show=False)
        texts = [t.get_text() for t in ax.texts]
        assert any('reliable' in t.lower() and 'unreliable' not in t.lower() for t in texts), texts
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_no_is_reliable_key_no_annotation(self, mock_show):
        ax = _rigorous_result().plot(show=False)
        assert not any('reliable' in t.get_text().lower() for t in ax.texts)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_unreliable_reason_reflects_actual_flags(self, mock_show):
        """The reason shown is the check that decided it, and only that one. A large residual decides nothing."""
        ax = _rigorous_result({'is_reliable': False, 'has_large_residual': True,
                               'has_high_leverage': True}).plot(show=False)
        texts = [t.get_text() for t in ax.texts]
        assert any('gamma=1 leverage' in t for t in texts), texts
        assert not any('residual' in t for t in texts), texts
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_unreliable_no_false_reason_when_neither_flag_set(self, mock_show):
        """is_reliable can be False from too few surviving gamma points alone."""
        ax = _rigorous_result({'is_reliable': False, 'has_large_residual': False,
                               'has_high_leverage': False}).plot(show=False)
        texts = [t.get_text() for t in ax.texts]
        assert any('unreliable' in t.lower() for t in texts)
        assert not any('leverage' in t or 'residual' in t for t in texts), texts
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_every_repeat_gets_its_own_annotation(self, mock_show):
        r = rf.rigorous(fits=[{'estimate': 0.5, 'is_reliable': True},
                              {'estimate': 0.6, 'is_reliable': False, 'has_high_leverage': True}],
                        gammas=range(1, 5))
        ax = r.plot(show=False)
        joined = '\n'.join(t.get_text() for t in ax.texts)
        assert 'repeat 0: extrapolation reliable' in joined
        assert 'repeat 1: extrapolation unreliable' in joined
        plt.close('all')

    def test_show_false_is_forwarded_to_the_bias_correction_plotter(self):
        """Every per-repeat call draws with show=False, so the figure is shown at
        most once, at the end, and only when the caller asked for it."""
        r = _rigorous_result()
        with patch('neural_mi.visualize.plot.plot_rigorous_fit') as mock_fn:
            mock_fn.return_value = plt.subplots()[1]
            r.plot(show=False)
            assert mock_fn.call_args.kwargs.get('show') is False
        plt.close('all')

    def test_show_true_shows_once_at_the_end(self):
        r = _rigorous_result()
        with patch('neural_mi.visualize.plot.plot_rigorous_fit') as mock_fn:
            mock_fn.return_value = plt.subplots()[1]
            with patch('matplotlib.pyplot.show') as mock_show:
                r.plot(show=True)
            assert mock_fn.call_args.kwargs.get('show') is False
            mock_show.assert_called_once()
        plt.close('all')


def test_a_ladder_of_several_terms_keeps_the_rungs_of_the_combined_value():
    """The figures read the ladder of one repeat from details. A quantity of several terms records a rung for each
    term and one for the combined value. The figure of one result and the overlay of several both draw the rungs of
    the combined value, the value that the fit extrapolates."""
    from neural_mi.visualize.figures import _ladder_and_fit
    trainings = pd.DataFrame([{'repeat_id': 0, 'n_chunks': g, 'chunk_id': 0, 'train_mi': mi, 'term': component}
                              for g in (1, 2) for component, mi in (('joint', 2.0), ('marginal', 1.0), ('combined', 1.0))])
    rep = pd.Series({'repeat_id': 0, 'estimate': 1.0, 'estimate_raw': 1.1, 'slope': -0.1, 'n_chunks_used': [1, 2]})
    ladder, fit = _ladder_and_fit(trainings, rep)
    assert set(ladder['term']) == {'combined'} and len(ladder) == 2
    assert fit['estimate_raw'] == 1.1 and fit['estimate'] == 1.0


class TestRigorousCompareReliability:

    def test_per_result_reliability_lines(self):
        """compare() labels each overlaid result's reliability."""
        r1 = _rigorous_result({'is_reliable': True})
        r2 = _rigorous_result({'is_reliable': False, 'has_high_leverage': True})
        ax = Results.compare([r1, r2], labels=['Cond A', 'Cond B'], show=False)
        joined = '\n'.join(t.get_text() for t in ax.texts)
        assert 'Cond A' in joined and 'reliable' in joined.lower()
        assert 'Cond B' in joined and 'unreliable' in joined.lower()
        plt.close('all')

    def test_loop_calls_never_show_even_when_outer_show_true(self):
        """Each per-result call inside the loop is show=False, so showing mid-loop
        cannot truncate the overlay."""
        r1, r2 = _rigorous_result(), _rigorous_result()
        with patch('neural_mi.visualize.plot.plot_rigorous_fit') as mock_fn:
            mock_fn.return_value = plt.subplots()[1]
            with patch('matplotlib.pyplot.show'):
                Results.compare([r1, r2], show=True)
            assert all(c.kwargs.get('show') is False for c in mock_fn.call_args_list)
        plt.close('all')

    def test_overlay_includes_all_results_not_just_first(self):
        """With the real plotter, both results' series land on the axes."""
        ax = Results.compare([_rigorous_result(), _rigorous_result()], labels=['A', 'B'],
                             show=False)
        # Each call draws 6 Line2D artists when a label is passed; two results give 12.
        assert len(ax.lines) == 12, f"Expected lines from both results, got {len(ax.lines)}"
        plt.close('all')

    def test_compare_refuses_several_repeats(self):
        with pytest.raises(ValueError, match="holds 2 repeats"):
            Results.compare([_rigorous_result(), _rigorous_result(n_repeats=2)], show=False)


# ---------------------------------------------------------------------------
# pairwise plot: channel-count-aware figure sizing
# ---------------------------------------------------------------------------

class TestPairwisePlotFigsize:
    """The default figure size of the plot of the pairs follows the number of channels.
    A size or an axis that the caller gives takes its place."""

    def _make_pairwise_result(self, n_channels):
        estimate_matrix = np.random.rand(n_channels, n_channels)
        np.fill_diagonal(estimate_matrix, 0)
        return rf.pairwise(estimate_matrix)

    def test_large_matrix_uses_channel_count_sizing_not_generic_default(self):
        result = self._make_pairwise_result(20)
        ax = result.plot(show=False)
        expected = (max(4, 20 * 0.65 + 1.2), max(3, 20 * 0.65 + 1.0))
        assert tuple(ax.figure.get_size_inches()) == pytest.approx(expected)
        plt.close('all')

    def test_explicit_figsize_still_overrides(self):
        result = self._make_pairwise_result(20)
        ax = result.plot(show=False, figsize=(5, 5))
        assert tuple(ax.figure.get_size_inches()) == pytest.approx((5.0, 5.0))
        plt.close('all')

    def test_existing_ax_is_not_replaced(self):
        result = self._make_pairwise_result(20)
        fig, ax = plt.subplots(figsize=(3, 3))
        result.plot(ax=ax, show=False)
        assert tuple(fig.get_size_inches()) == pytest.approx((3.0, 3.0))
        plt.close('all')


class TestTheMatrixOfAFunctionWithADirection:
    """The matrix of the pairs reads the names of its two columns from the view of the result. A function whose
    signals are a source and a target names them channel_source and channel_target."""

    def test_a_rigorous_transfer_entropy_draws_its_fit_errors_and_names_its_axes(self):
        import neural_mi as nmi
        rng = np.random.default_rng(0)
        x = rng.normal(size=(600, 3))
        x[1:, 1] += 0.8 * x[:-1, 0]
        result = nmi.transfer_entropy(x, history_window=2, pairwise=True, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]),
                                      estimator=nmi.Estimator('ksg'), seed=0, show_progress=False, verbose=False)
        ax = result.plot(show=False)
        assert (ax.get_ylabel(), ax.get_xlabel()) == ('Source channel', 'Target channel')
        assert any('±' in text.get_text() for text in ax.texts)
        plt.close('all')

    def test_the_matrix_of_mi_keeps_the_names_x_and_y(self):
        ax = rf.pairwise(np.array([[0.0, 0.5], [0.5, 0.0]])).plot(show=False)
        assert (ax.get_ylabel(), ax.get_xlabel()) == ('Channel X', 'Channel Y')
        plt.close('all')


# ---------------------------------------------------------------------------
# Multi-parameter sweep plotting: heatmap (2 params) / bar (3+ params)
# ---------------------------------------------------------------------------

@pytest.fixture
def sweep_df_2param():
    """Sweep results DataFrame over two swept parameters (int-valued)."""
    return pd.DataFrame({
        'embedding_dim': [4, 4, 8, 8],
        'hidden_dim': [16, 32, 16, 32],
        'estimate_mean': [0.10, 0.20, 0.30, 0.40],
        'estimate_std': [0.01, 0.02, 0.03, 0.04],
    })


@pytest.fixture
def sweep_df_3param():
    """Sweep results DataFrame over three swept parameters (mixed int/float)."""
    return pd.DataFrame({
        'embedding_dim': [4, 4, 8, 8],
        'hidden_dim': [16, 16, 32, 32],
        'dropout': [0.0, 0.1, 0.0, 0.1],
        'estimate_mean': [0.10, 0.20, 0.30, 0.40],
        'estimate_std': [0.01, 0.02, 0.03, 0.04],
    })


class TestPlotSweepHeatmap:

    def test_returns_axes_with_heatmap_mesh(self, sweep_df_2param):
        ax = plot_sweep_heatmap(sweep_df_2param, param_x='embedding_dim',
                                param_y='hidden_dim', show=False)
        assert isinstance(ax, plt.Axes)
        assert len(ax.collections) > 0  # pcolormesh draws a QuadMesh
        plt.close('all')

    def test_axis_labels_from_param_names(self, sweep_df_2param):
        ax = plot_sweep_heatmap(sweep_df_2param, param_x='embedding_dim',
                                param_y='hidden_dim', show=False)
        assert ax.get_xlabel() == 'Embedding Dim'
        assert ax.get_ylabel() == 'Hidden Dim'
        plt.close('all')


class TestPlotSweepBar:

    def test_returns_axes_with_one_bar_per_row(self, sweep_df_3param):
        ax = plot_sweep_bar(sweep_df_3param,
                            param_cols=['embedding_dim', 'hidden_dim', 'dropout'],
                            show=False)
        assert isinstance(ax, plt.Axes)
        assert len(ax.patches) == len(sweep_df_3param)
        plt.close('all')

    def test_labels_preserve_int_dtype_alongside_float_column(self, sweep_df_3param):
        """A mixed int/float row (embedding_dim int, dropout float) must not
        upcast the int column to '4.0' in the label -- see plot_sweep_bar's
        column-wise (not row-wise .apply) label construction."""
        ax = plot_sweep_bar(sweep_df_3param,
                            param_cols=['embedding_dim', 'hidden_dim', 'dropout'],
                            show=False)
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert any('embedding_dim=4,' in label for label in labels)
        assert not any('embedding_dim=4.0' in label for label in labels)
        plt.close('all')


class TestResultsPlotSweepKindDispatch:
    """Results.plot() on several configurations picks line, heatmap or bar from
    how many keys vary (result.settings['config_keys'])."""

    @staticmethod
    def _result(frame, keys):
        rows = [{'config_id': i, **{k: rec[k] for k in keys}, 'repeat_id': 0, 'estimate': rec['estimate_mean']}
                for i, rec in enumerate(frame.to_dict(orient='records'))]
        return rf.make_results('estimate', rows, config_keys=keys)

    def test_single_param_defaults_to_line(self, sweep_df_2param):
        df = sweep_df_2param[sweep_df_2param['hidden_dim'] == 16]
        ax = self._result(df, ['embedding_dim']).plot(show=False)
        assert len(ax.lines) > 0
        plt.close('all')

    def test_two_params_defaults_to_heatmap(self, sweep_df_2param):
        ax = self._result(sweep_df_2param, ['embedding_dim', 'hidden_dim']).plot(show=False)
        assert len(ax.collections) > 0
        plt.close('all')

    def test_three_params_defaults_to_bar(self, sweep_df_3param):
        result = self._result(sweep_df_3param, ['embedding_dim', 'hidden_dim', 'dropout'])
        ax = result.plot(show=False)
        assert len(ax.patches) == len(sweep_df_3param)
        plt.close('all')

    def test_kind_override_forces_bar_for_two_params(self, sweep_df_2param):
        ax = self._result(sweep_df_2param, ['embedding_dim', 'hidden_dim']).plot(show=False, kind='bar')
        assert len(ax.patches) == len(sweep_df_2param)
        plt.close('all')

    def test_heatmap_kind_rejects_three_params(self, sweep_df_3param):
        result = self._result(sweep_df_3param, ['embedding_dim', 'hidden_dim', 'dropout'])
        with pytest.raises(ValueError, match="needs exactly 2 swept keys"):
            result.plot(show=False, kind='heatmap')
        plt.close('all')

    def test_compare_rejects_multi_param_sweep_results(self, sweep_df_2param):
        a = self._result(sweep_df_2param, ['embedding_dim', 'hidden_dim'])
        b = self._result(sweep_df_2param, ['embedding_dim', 'hidden_dim'])
        with pytest.raises(ValueError, match="exactly one swept key"):
            Results.compare([a, b], show=False)
        plt.close('all')


# ---------------------------------------------------------------------------
# plot_embeddings takes show as the other plot functions do
# ---------------------------------------------------------------------------

class TestPlotEmbeddingsShow:
    def test_show_false_does_not_reach_matplotlib_and_does_not_show(self):
        from neural_mi.visualize.plot import plot_embeddings
        z = np.random.default_rng(0).normal(size=(30, 2))
        with patch('matplotlib.pyplot.show') as mock_show:
            ax = plot_embeddings(z, show=False)
        assert isinstance(ax, plt.Axes)
        mock_show.assert_not_called()
        plt.close('all')

    def test_show_true_calls_show_once(self):
        from neural_mi.visualize.plot import plot_embeddings
        z = np.random.default_rng(0).normal(size=(30, 2))
        with patch('matplotlib.pyplot.show') as mock_show:
            plot_embeddings(z)
        mock_show.assert_called_once()
        plt.close('all')


# ---------------------------------------------------------------------------
# The heatmap of the pairs writes every estimate
# ---------------------------------------------------------------------------

def _written(ax):
    """The text that a heatmap writes in each cell, by (row, column)."""
    return {(int(text.get_position()[1]), int(text.get_position()[0])): text.get_text().split('\n')[0]
            for text in ax.texts}


def _pairs(matrix, pairs, n_channels, first='channel_x', second='channel_y', kind=None):
    """A result of the pairs ``pairs`` with the matrix ``matrix``. ``n_channels`` is one number for the pairs of one
    signal and two for the pairs of two signals, as the call writes it."""
    matrix = np.asarray(matrix, dtype=float)
    rows = [{'config_id': 0, first: i, second: j, 'repeat_id': 0, 'estimate': float(matrix[i, j])} for i, j in pairs]
    return rf.make_results('pairwise', rows, axis_keys=(first, second), kind=kind,
                           details={0: {'estimate_matrix': matrix, 'n_channels': n_channels}})


class TestTheHeatmapOfThePairsWritesEveryEstimate:
    """A cell of the heatmap stays empty where the result has no estimate for it. The figure reads which cells these
    are from the rows of the result. It does not read them from the values of the matrix."""

    def test_a_list_of_pairs_of_two_signals_writes_the_listed_pairs(self):
        matrix = np.diag([0.5, 0.8, 0.0])
        ax = _pairs(matrix, [(0, 0), (1, 1)], (3, 3)).plot(show=False)
        assert _written(ax) == {(0, 0): '0.500', (1, 1): '0.800'}
        plt.close('all')

    def test_one_channel_against_one_channel_writes_its_estimate(self):
        ax = _pairs([[0.6]], [(0, 0)], (1, 1)).plot(show=False)
        assert _written(ax) == {(0, 0): '0.600'}
        plt.close('all')

    def test_the_pairs_of_one_signal_leave_the_diagonal_empty(self):
        ax = rf.pairwise(np.array([[0.0, 0.5, 0.2], [0.5, 0.0, 0.1], [0.2, 0.1, 0.0]])).plot(show=False)
        assert sorted(_written(ax)) == [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
        plt.close('all')

    @pytest.mark.parametrize('matrix', [[[0.0, 0.3, 0.2], [0.0, 0.0, 0.1], [0.0, 0.0, 0.0]], np.zeros((3, 3))],
                             ids=['values that differ in the two halves', 'values that are all zero'])
    def test_one_direction_writes_one_half_whatever_the_values_are(self, matrix):
        """A transfer entropy in one direction fills one half of the matrix. The other half and the diagonal are
        empty, with values that make the matrix symmetric and with values that do not. An estimate of 0 is written."""
        result = _pairs(matrix, [(0, 1), (0, 2), (1, 2)], 3, 'channel_source', 'channel_target', 'transfer_entropy')
        assert _written(result.plot(show=False)) == {(i, j): f'{matrix[i][j]:.3f}' for i, j in ((0, 1), (0, 2), (1, 2))}
        plt.close('all')

    def test_a_result_without_its_table_writes_every_cell_but_the_diagonal_of_one_signal(self):
        """The rows of ``dataframe`` name the pairs, so a result without them can leave out only the diagonal."""
        entry = {'estimate_matrix': np.array([[0.0, 0.2], [0.2, 0.0]])}
        for n_channels, cells in ((2, [(0, 1), (1, 0)]), ((2, 2), [(0, 0), (0, 1), (1, 0), (1, 1)])):
            result = Results(details={0: {**entry, 'n_channels': n_channels}}, view=rf.pairwise(np.zeros((2, 2))).view)
            assert sorted(_written(result.plot(show=False))) == cells
        plt.close('all')

    def test_a_channel_with_itself_under_a_lag_keeps_its_number(self):
        """The pairs of one recording under a lag can contain a channel with itself. Its cell is written and the
        other cells of the diagonal stay empty."""
        import neural_mi as nmi
        x = np.random.default_rng(0).normal(size=(400, 3))
        result = nmi.mi(x, pairwise=[(0, 0), (0, 1)], lag=1, estimator=nmi.Estimator('gaussian'), seed=0,
                        show_progress=False, verbose=False)
        assert sorted(_written(result.plot(show=False))) == [(0, 0), (0, 1)]
        plt.close('all')

    @pytest.mark.parametrize('rows', [
        [{'channel_source': 0, 'channel_target': 1, 'estimate_error': 0.077, 'estimate_reverse': 0.0,
          'estimate_reverse_error': 0.085}],
        [{'channel_x': 0, 'channel_y': 1, 'lag': 2, 'estimate_error': 0.077},
         {'channel_x': 1, 'channel_y': 0, 'lag': 2, 'estimate_error': 0.085}],
    ], ids=['two directions', 'two orders under a lag'])
    def test_the_two_orders_of_a_pair_keep_their_own_half_widths(self, rows):
        """The two orders of a pair have a fit each. Both estimates can be 0, and each cell still gives the half-width
        of its own fit."""
        first, second = list(rows[0])[:2]
        result = rf.make_results(
            'pairwise', [{'config_id': 0, 'repeat_id': 0, 'estimate': 0.0, **row} for row in rows],
            axis_keys=(first, second), kind='transfer_entropy' if first == 'channel_source' else None, rigorous=True,
            mean_cols=('estimate_reverse',), first_cols=('lag', 'estimate_error', 'estimate_reverse_error'),
            details={0: {'estimate_matrix': np.zeros((2, 2)), 'n_channels': 2}})
        texts = {(int(text.get_position()[1]), int(text.get_position()[0])): text.get_text().split('± ')[1]
                 for text in result.plot(show=False).texts}
        assert texts == {(0, 1): '0.077', (1, 0): '0.085'}
        plt.close('all')

    def test_a_call_with_listed_pairs_of_two_signals(self):
        import neural_mi as nmi
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 3))
        y = x + rng.normal(size=(400, 3))
        result = nmi.mi(x, y, pairwise=[(0, 0), (1, 1)], estimator=nmi.Estimator('ksg'), seed=0,
                        show_progress=False, verbose=False)
        matrix = result.get('estimate_matrix')
        written = _written(result.plot(show=False))
        assert matrix[0, 0] > 0.1 and matrix[1, 1] > 0.1
        assert written[(0, 0)] == f"{matrix[0, 0]:.3f}" and written[(1, 1)] == f"{matrix[1, 1]:.3f}"
        plt.close('all')


# ---------------------------------------------------------------------------
# compare() draws a result as plot() draws it
# ---------------------------------------------------------------------------

def _bands(ax):
    """The number of bands of ``ax`` that have a width."""
    wide = 0
    for collection in ax.collections:
        for path in collection.get_paths():
            heights = path.vertices[:, 1]
            wide += len(heights) > 4 and np.isfinite(heights).any() and np.nanmax(heights) > np.nanmin(heights)
    return wide


def _fits_over_a_key(key='lag', values=(0, 1, 2)):
    """A rigorous result over ``key``: one configuration and one fit for each value."""
    rows = [{'config_id': cid, key: value, 'repeat_id': 0, 'estimate': 0.5 + 0.1 * cid, 'estimate_error': 0.05,
             'slope': -0.1, 'is_reliable': True, 'n_chunks_used': [1, 2, 3]} for cid, value in enumerate(values)]
    return rf.make_results('estimate', rows, config_keys=(key,), rigorous=True,
                           row_scalars={cid: {'estimate_error': 0.05} for cid in range(len(values))},
                           sweep_grid={key: list(values)})


class TestCompareDrawsAResultAsPlotDrawsIt:

    def test_show_false_never_shows(self):
        with patch('matplotlib.pyplot.show') as mock_show:
            Results.compare([rf.sweep(), rf.sweep()], show=False)
        mock_show.assert_not_called()
        plt.close('all')

    def test_show_true_shows_once(self):
        with patch('matplotlib.pyplot.show') as mock_show:
            Results.compare([rf.sweep(), rf.sweep()])
        mock_show.assert_called_once()
        plt.close('all')

    def test_the_band_of_a_rigorous_result_is_the_half_width_of_its_fits(self):
        result = _fits_over_a_key()
        assert result.dataframe['estimate_std'].isna().all()
        assert _bands(result.plot(show=False)) == 1
        assert _bands(Results.compare([result, result], show=False)) == 2
        plt.close('all')

    def test_a_result_with_a_figure_for_each_configuration_has_no_curve_to_overlay(self):
        rows = [{'config_id': cid, 'lag': lag, 'channel_x': i, 'channel_y': j, 'repeat_id': 0, 'estimate': 0.1}
                for cid, lag in enumerate((0, 1)) for i, j in ((0, 1), (0, 2), (1, 2))]
        entry = {'estimate_matrix': np.zeros((3, 3)), 'n_channels': 3}
        pairs = rf.make_results('pairwise', rows, config_keys=('lag',), axis_keys=('channel_x', 'channel_y'),
                                details={0: dict(entry), 1: dict(entry)}, sweep_grid={'lag': [0, 1]})
        with pytest.raises(ValueError, match="has a figure for each configuration and no curve over lag"):
            Results.compare([pairs, pairs], show=False)
        plt.close('all')


# ---------------------------------------------------------------------------
# A figure reads every keyword of its call
# ---------------------------------------------------------------------------

def _figures_of_one_configuration():
    return {
        'a training curve': rf.estimate(),
        'a bar of one estimate': rf.estimate(history=None, best_epoch=None),
        'an extrapolation': rf.rigorous(),
        'the terms of a quantity': rf.difference('conditional_mi', {'mi_xw_y': 1.25, 'mi_w_y': 0.43}, 0.82),
        'the two directions': rf.difference('transfer_entropy',
                                            {'mi_both_pasts_target_future': 0.9, 'mi_target_past_target_future': 0.34,
                                             'estimate_reverse': 0.12, 'directionality_index': 0.65}, 0.56),
        'the MI against the corruption level': rf.precision(),
        'the curve of dimensionality()': rf.make_results('dimensionality', _dim_rows(), details={0: _dim_details()},
                                                         axis_keys=('channel_split_id', 'embedding_dim')),
    }


class TestAFigureReadsEveryKeywordOfItsCall:
    """plot() names title, figsize, kind and direction_band in its docstring. A figure reads the ones that belong
    to it. The call warns about one that the figure does not read and stops at a keyword that no figure reads."""

    @pytest.mark.parametrize('figure', list(_figures_of_one_configuration()))
    def test_every_figure_of_one_configuration_takes_a_title(self, figure):
        ax = _figures_of_one_configuration()[figure].plot(show=False, title='The title of the call')
        assert ax.get_title() == 'The title of the call'
        plt.close('all')

    @pytest.mark.parametrize('figure', list(_figures_of_one_configuration()))
    def test_every_figure_of_one_configuration_stops_at_a_keyword_that_it_does_not_read(self, figure):
        with pytest.raises(TypeError, match=r"plot\(\) of .* takes no `linewidth`\. .* reads .*`title`"):
            _figures_of_one_configuration()[figure].plot(show=False, linewidth=9)
        plt.close('all')

    def test_the_heatmap_of_the_pairs_gives_its_other_keywords_to_matplotlib(self):
        result = rf.pairwise(np.array([[0.0, 0.5], [0.5, 0.0]]))
        ax = result.plot(show=False, vmin=0.0, vmax=2.0, fmt='.1f', title='T')
        assert ax.get_title() == 'T' and _written(ax)[(0, 1)] == '0.5'
        with pytest.raises(AttributeError, match='nonsense'):
            result.plot(show=False, nonsense=1)
        plt.close('all')

    @pytest.mark.parametrize('kind, result', [('line', rf.sweep()), ('bar', rf.sweep())])
    def test_the_figure_over_the_swept_keys_takes_a_title(self, kind, result):
        assert result.plot(show=False, kind=kind, title='T').get_title() == 'T'
        plt.close('all')

    def test_the_figure_over_the_swept_keys_shows_once_and_after_its_title(self):
        seen = []
        with patch('matplotlib.pyplot.show', side_effect=lambda *a, **k: seen.append(plt.gca().get_title())):
            rf.sweep().plot(title='T')
        assert seen == ['T']
        plt.close('all')

    def test_a_figsize_beside_ax_is_not_read_and_the_call_says_so(self):
        for result in (rf.sweep(), rf.estimate(), rf.pairwise(np.array([[0.0, 0.5], [0.5, 0.0]]))):
            fig, ax = plt.subplots(figsize=(4, 4))
            with pytest.warns(UserWarning, match=r"plot\(\) does not read figsize=\(3, 3\)"):
                result.plot(ax=ax, show=False, figsize=(3, 3))
            assert tuple(fig.get_size_inches()) == pytest.approx((4.0, 4.0))
            plt.close('all')
        fig, ax = plt.subplots(figsize=(4, 4))
        with pytest.warns(UserWarning, match=r"compare\(\) does not read figsize=\(3, 3\)"):
            Results.compare([rf.sweep(), rf.sweep()], ax=ax, show=False, figsize=(3, 3))
        plt.close('all')

    def test_a_figsize_without_ax_sizes_the_new_figure(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            for result in (rf.sweep(), rf.estimate(), rf.rigorous()):
                ax = result.plot(show=False, figsize=(3, 3))
                assert tuple(ax.figure.get_size_inches()) == pytest.approx((3.0, 3.0))
            ax = Results.compare([rf.sweep(), rf.sweep()], show=False, figsize=(3, 3))
            assert tuple(ax.figure.get_size_inches()) == pytest.approx((3.0, 3.0))
        plt.close('all')

    def test_kind_is_not_read_for_one_configuration_and_the_call_says_so(self):
        with pytest.warns(UserWarning, match=r"plot\(\) does not read kind='heatmap' for the figure of one "
                                             r"configuration"):
            rf.estimate().plot(show=False, kind='heatmap')
        plt.close('all')

    def test_direction_band_is_read_by_the_figure_of_the_two_directions_only(self):
        import warnings
        directions = _figures_of_one_configuration()['the two directions']
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert '≈ symmetric' in directions.plot(show=False, direction_band=0.9).get_title()
        for result in (rf.estimate(), rf.sweep()):
            with pytest.warns(UserWarning, match=r"plot\(\) does not read direction_band=0.2"):
                result.plot(show=False, direction_band=0.2)
        plt.close('all')

    def test_compare_stops_at_a_keyword_that_its_figure_does_not_read(self):
        with pytest.raises(TypeError, match=r"compare\(\) of training curves takes no `nonsense`"):
            Results.compare([rf.estimate(), rf.estimate()], show=False, nonsense=1)
        with pytest.raises(TypeError, match=r"compare\(\) of extrapolations takes no `nonsense`"):
            Results.compare([rf.rigorous(), rf.rigorous()], show=False, nonsense=1)
        ax = Results.compare([rf.rigorous(), rf.rigorous()], show=False, title='T')
        assert ax.get_title() == 'T'
        plt.close('all')

    def test_the_fit_of_the_rigorous_correction_reads_figsize_and_title(self, rigorous_df, rigorous_details):
        ax = plot_rigorous_fit(rigorous_df, rigorous_details, show=False, title='T', figsize=(4, 3))
        assert ax.get_title() == 'T' and tuple(ax.figure.get_size_inches()) == pytest.approx((4.0, 3.0))
        with pytest.raises(TypeError, match=r"plot_rigorous_fit\(\) takes no `no_such_keyword`\. .*"
                                            r"plot_rigorous_fit\(\) reads `trainings`, `fit`, .*`figsize` and `title`"):
            plot_rigorous_fit(rigorous_df, rigorous_details, show=False, no_such_keyword=3, linewidth=9)
        with pytest.raises(TypeError, match=r"takes no `titel`\. Did you mean `title`\?"):
            plot_rigorous_fit(rigorous_df, rigorous_details, show=False, titel='T')
        plt.close('all')

    def test_the_curve_of_dimensionality_stops_at_a_keyword_that_it_does_not_read(self):
        with pytest.raises(TypeError, match=r"plot_dimensionality_curve\(\) takes no `nonsense`"):
            plot_dimensionality_curve(pd.DataFrame(_dim_rows()), _dim_details(), show=False, nonsense=1)
        fig, ax = plt.subplots()
        with pytest.warns(UserWarning, match=r"plot_dimensionality_curve\(\) does not read figsize"):
            plot_dimensionality_curve(pd.DataFrame(_dim_rows()), _dim_details(), ax=ax, show=False, figsize=(3, 3))
        plt.close('all')

    def test_the_heatmap_and_the_bars_say_that_a_figsize_beside_ax_is_not_read(self, sweep_df_2param,
                                                                              sweep_df_3param):
        fig, ax = plt.subplots()
        with pytest.warns(UserWarning, match=r"plot_sweep_heatmap\(\) does not read figsize"):
            plot_sweep_heatmap(sweep_df_2param, 'embedding_dim', 'hidden_dim', ax=ax, show=False, figsize=(3, 3))
        fig, ax = plt.subplots()
        with pytest.warns(UserWarning, match=r"plot_sweep_bar\(\) does not read figsize"):
            plot_sweep_bar(sweep_df_3param, ['embedding_dim', 'hidden_dim', 'dropout'], ax=ax, show=False,
                           figsize=(3, 3))
        plt.close('all')


# ---------------------------------------------------------------------------
# The figures over the swept keys draw every kind of value, in one order
# ---------------------------------------------------------------------------

# The text of a setting without a value. The column of a result has None there. A column that pandas makes from a list
# has NaN or None. That depends on the other values of the list and on the version of pandas.
NO_VALUE = 'None'
# The values of a swept key as a grid writes them, and the order in which a figure draws them. Values that can be
# compared rise, with a missing value last. A width beside a list of widths keeps the order of the rows. A result
# holds a list of widths as a tuple. A table of a caller can hold it as a list.
KINDS_OF_VALUES = {
    'integers': ([16, 4, 8], ['4', '8', '16']),
    'floats': ([0.5, 0.1, 0.25], ['0.1', '0.25', '0.5']),
    'True and False': ([True, False], ['False', 'True']),
    'names': (['relu', 'gelu', 'tanh'], ['gelu', 'relu', 'tanh']),
    'a name and no value': ([None, 'layer'], ['layer', NO_VALUE]),
    'a number and no value': ([float('nan'), 0.1], ['0.1', NO_VALUE]),
    'lists of widths': ([(16, 16), (16,)], ['(16,)', '(16, 16)']),
    'a width and lists of widths': ([16, (16, 16), (8,)], ['16', '(16, 16)', '(8,)']),
    'lists of widths as lists': ([[16, 16], [16]], ['[16]', '[16, 16]']),
    'a width and lists of widths as lists': ([16, [16, 16], [8]], ['16', '[16, 16]', '[8]']),
}


def _frame_over(*keys):
    """One row for each combination of the values of the swept keys, in the order of a grid. The estimate of a row
    is 0.1 times its number in that order, so a test reads from a drawn value which row it is."""
    import itertools
    rows = list(itertools.product(*keys))
    frame = pd.DataFrame({f'key{i}': pd.Series([row[i] for row in rows]) for i in range(len(keys))})
    frame['estimate_mean'] = [0.1 * (i + 1) for i in range(len(rows))]
    frame['estimate_std'] = 0.01
    return frame


def _text_of(value):
    """The text of ``value`` in a figure. NaN is the only value here that differs from itself."""
    return NO_VALUE if value is None or value != value else str(value)


def _estimates_in_drawn_order(values, labels):
    """The estimates of the rows of ``_frame_over(values)`` in the order ``labels``."""
    text = [_text_of(value) for value in values]
    return [0.1 * (text.index(label) + 1) for label in labels]


class TestTheFiguresOverTheSweptKeysDrawEveryKindOfValue:

    @pytest.mark.parametrize('kind', list(KINDS_OF_VALUES))
    def test_the_line(self, kind):
        values, labels = KINDS_OF_VALUES[kind]
        ax = plot_sweep_curve(_frame_over(values), 'key0', show=False)
        line = ax.lines[0]
        assert list(line.get_ydata()) == pytest.approx(_estimates_in_drawn_order(values, labels))
        if kind in ('integers', 'floats'):
            assert [str(x) for x in line.get_xdata()] == labels
        else:
            assert list(line.get_xdata()) == list(range(len(values)))
            assert [tick.get_text() for tick in ax.get_xticklabels()] == labels
        plt.close('all')

    @pytest.mark.parametrize('kind', list(KINDS_OF_VALUES))
    def test_the_heatmap(self, kind):
        values, labels = KINDS_OF_VALUES[kind]
        frame = _frame_over(values, [4, 2])
        ax = plot_sweep_heatmap(frame, 'key0', 'key1', show=False)
        assert [tick.get_text() for tick in ax.get_xticklabels()] == labels
        assert [tick.get_text() for tick in ax.get_yticklabels()] == ['2', '4']
        written = _written(ax)
        for column, label in enumerate(labels):
            first = 2 * [_text_of(value) for value in values].index(label)
            assert written[(0, column)] == f"{0.1 * (first + 2):.3f}"
            assert written[(1, column)] == f"{0.1 * (first + 1):.3f}"
        ax = plot_sweep_heatmap(frame, 'key1', 'key0', show=False)
        assert [tick.get_text() for tick in ax.get_yticklabels()] == labels
        plt.close('all')

    @pytest.mark.parametrize('kind', list(KINDS_OF_VALUES))
    def test_the_bars(self, kind):
        values, labels = KINDS_OF_VALUES[kind]
        ax = plot_sweep_bar(_frame_over([0.1, 0.0], values), ['key0', 'key1'], show=False)
        assert [tick.get_text() for tick in ax.get_xticklabels()] == [f"key0={first}, key1={label}"
                                                                      for first in (0.0, 0.1) for label in labels]
        plt.close('all')

    def test_a_missing_value_in_a_column_of_objects_has_one_text_in_the_three_figures(self):
        """The column of a result has None for a missing value. The line, the heatmap and the bars write the same text
        for it."""
        frame = _frame_over([None, 'layer'], [4, 2])
        frame['key0'] = pd.Series([None, None, 'layer', 'layer'], dtype=object)
        assert frame['key0'][0] is None
        ax = plot_sweep_heatmap(frame, 'key0', 'key1', show=False)
        assert [tick.get_text() for tick in ax.get_xticklabels()] == ['layer', 'None']
        ax = plot_sweep_bar(frame, ['key1', 'key0'], show=False)
        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            'key1=2, key0=layer', 'key1=2, key0=None', 'key1=4, key0=layer', 'key1=4, key0=None']
        ax = plot_sweep_curve(frame[frame['key1'] == 4], 'key0', show=False)
        assert [tick.get_text() for tick in ax.get_xticklabels()] == ['layer', 'None']
        plt.close('all')

    def test_a_number_beside_a_missing_value_keeps_every_point(self):
        ax = plot_sweep_curve(_frame_over([float('nan'), 0.1]), 'key0', show=False)
        assert list(ax.lines[0].get_xdata()) == [0, 1] and list(ax.lines[0].get_ydata()) == pytest.approx([0.2, 0.1])
        plt.close('all')

    def test_whole_numbers_keep_ticks_at_whole_numbers(self):
        ax = plot_sweep_curve(_frame_over([2, 1, 3]), 'key0', show=False)
        ax.figure.canvas.draw()
        assert all(float(tick.get_text().replace('−', '-')).is_integer() for tick in ax.get_xticklabels())
        plt.close('all')

    def test_a_result_over_a_key_that_is_not_sorted(self):
        ax = rf.sweep(values=(16, 4, 8), means=(1.2, 0.5, 0.9)).plot(show=False)
        assert list(ax.lines[0].get_xdata()) == [4, 8, 16]
        assert list(ax.lines[0].get_ydata()) == pytest.approx([0.5, 0.9, 1.2])
        plt.close('all')

    def test_a_call_over_lists_of_widths_and_over_a_setting_without_a_value(self):
        import neural_mi as nmi
        rng = np.random.default_rng(0)
        x = rng.normal(size=(200, 2))
        y = x + rng.normal(size=(200, 2))
        for grid in ({'hidden_dim': [[16], [16, 16]]}, {'norm_layer': [None, 'layer']}):
            result = nmi.mi(x, y, sweep_grid=grid, training=nmi.Training(max_epochs=2, batch_size=64), seed=0,
                            n_workers=1, show_progress=False, verbose=False)
            ax = result.plot(show=False)
            assert list(ax.lines[0].get_xdata()) == [0, 1] and len(ax.get_xticklabels()) == 2
            plt.close('all')

    def test_a_call_over_a_width_and_a_list_of_widths_beside_a_second_key(self):
        """The values of such a key cannot be compared, so the heatmap and the bars keep the order of the grid."""
        import neural_mi as nmi
        rng = np.random.default_rng(0)
        x = rng.normal(size=(200, 2))
        y = x + rng.normal(size=(200, 2))
        result = nmi.mi(x, y, sweep_grid={'hidden_dim': [16, [16, 16]], 'embedding_dim': [4, 2]},
                        training=nmi.Training(max_epochs=1, batch_size=64), seed=0, n_workers=1,
                        show_progress=False, verbose=False)
        ax = result.plot(show=False)
        assert [tick.get_text() for tick in ax.get_xticklabels()] == ['16', '(16, 16)']
        assert [tick.get_text() for tick in ax.get_yticklabels()] == ['2', '4']
        ax = result.plot(show=False, kind='bar')
        assert [tick.get_text() for tick in ax.get_xticklabels()] == [
            'hidden_dim=16, embedding_dim=2', 'hidden_dim=16, embedding_dim=4',
            'hidden_dim=(16, 16), embedding_dim=2', 'hidden_dim=(16, 16), embedding_dim=4']
        plt.close('all')


# ---------------------------------------------------------------------------
# plot_embeddings gives t-SNE its settings under the names of the installed scikit-learn
# ---------------------------------------------------------------------------

class TestTheSettingsOfTSNE:

    def test_the_number_of_iterations_goes_to_t_sne_under_the_name_that_scikit_learn_takes(self):
        import inspect
        from sklearn.manifold import TSNE
        from neural_mi.visualize.plot import plot_embeddings
        taken, other = (('max_iter', 'n_iter') if 'max_iter' in inspect.signature(TSNE).parameters
                        else ('n_iter', 'max_iter'))
        z = np.random.default_rng(0).normal(size=(60, 5))
        with patch.object(TSNE, 'fit_transform', autospec=True,
                          side_effect=lambda self, data: np.zeros((len(data), 2)) + getattr(self, taken)) as fit:
            ax = plot_embeddings(z, reduction_method='tsne', show=False, perplexity=10, **{taken: 300})
        fit.assert_called_once()
        assert ax.collections[0].get_offsets()[0, 0] == 300
        # scikit-learn 1.5 and 1.6 take both names. Every other version takes one, and the other name is refused.
        if other not in inspect.signature(TSNE).parameters:
            with pytest.raises(TypeError,
                               match=rf"takes no `{other}`.* It takes the number of iterations as `{taken}`"):
                plot_embeddings(z, reduction_method='tsne', show=False, **{other: 300})
        plt.close('all')


# ---------------------------------------------------------------------------
# A figure draws the units that its call names
# ---------------------------------------------------------------------------

def _two_repeats_without_a_network(output, **settings):
    """A result of two repeats with the values 1.0 and 1.4 bits and without a training curve."""
    from neural_mi.units import LN2
    rows = [{'config_id': 0, 'repeat_id': rid, 'estimate': value * (LN2 if output.units == 'nats' else 1.0)}
            for rid, value in enumerate((1.0, 1.4))]
    return rf.make_results('estimate', rows, units=output.units)


def _calls_of_every_figure():
    """A call for each kind of figure, with the options of ``plot()`` that choose the figure."""
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    shared = rng.standard_normal((400, 2))
    x, y = shared + 0.5 * rng.standard_normal((400, 2)), shared + 0.5 * rng.standard_normal((400, 2))
    w = shared[:, :1] + rng.standard_normal((400, 1))
    net = dict(model=nmi.Model(hidden_dim=8, n_layers=1, embedding_dim=2),
               training=nmi.Training(max_epochs=3, batch_size=64, learning_rate=3e-2))
    variational = dict(model=nmi.Model(hidden_dim=8, n_layers=1, embedding_dim=2, use_variational=True),
                       training=nmi.Training(max_epochs=40, batch_size=64, learning_rate=3e-2))
    ksg = dict(estimator=nmi.Estimator('ksg'))
    fit = dict(rigorous=nmi.Rigorous(n_chunks=range(1, 5), min_fit_points=2))
    sweep = {'hidden_dim': [4, 8], 'embedding_dim': [2, 3]}
    # The training MI beside the held-out curve, the peak of the smoothed curve and the conservative epoch.
    marks = {'track_train_mi': [True], 'max_epochs': [40], 'peak_fraction': [0.9]}
    # The second channel is the first channel one row later with noise.
    driven = np.column_stack([x[:, 0], np.roll(x[:, 0], 1) + 0.5 * y[:, 1]])
    of = functools.partial
    rate = of(nmi.mi_rate, x, y, history_window=[0, 1], half_window_x=1, **ksg)
    return {
        'a training curve': (of(nmi.mi, x, y, **net), {}),
        'a training curve with every mark': (of(nmi.mi, x, y, sweep_grid=marks, **net), {}),
        'two training curves': (of(nmi.mi, x, y, n_repeats=2, **net), {}),
        'a bar': (of(nmi.mi, x, y, **ksg), {}),
        'a bar with an error': (_two_repeats_without_a_network, {}),
        'a permutation test': (of(nmi.mi, x, y, permutation=nmi.Permutation(n_permutations=3), **ksg), {}),
        'a ladder': (of(nmi.mi, x, y, **fit, **ksg), {}),
        'two ladders of networks': (of(nmi.mi, x, y, n_repeats=2, **fit, **net), {}),
        'a ladder of a difference': (of(nmi.conditional_mi, x, y, given=w, **fit, **ksg), {}),
        'the terms of a conditional MI': (of(nmi.conditional_mi, x, y, given=w, **net), {}),
        'the terms of a signed quantity': (of(nmi.interaction_information, x, y, w, **ksg), {}),
        'two directions': (of(nmi.transfer_entropy, source=x, target=y, history_window=1, both_directions=True, **ksg),
                           {}),
        'the precision': (of(nmi.coding_precision, x, y, corruption_levels=[0.0, 0.5, 2.0], n_noise_draws=2,
                             corruption_method='noise', **net), {}),
        'the pairs': (of(nmi.mi, x, y, pairwise=[(0, 0), (0, 1)], **ksg), {}),
        'the pairs with their errors': (of(nmi.transfer_entropy, driven, history_window=1, pairwise=True,
                                           both_directions=True, **fit, **ksg), {}),
        'the curve of dimensionality()': (of(nmi.dimensionality, np.hstack([x, y]), n_restarts=2, reference_dim=4,
                                             embedding_dims=[1, 2], **net), {}),
        'a line': (of(nmi.mi, x, y, sweep_grid={'hidden_dim': [4, 8]}, n_repeats=2, **net), {}),
        'a line of fits': (of(nmi.mi, x, y, lag=[0, 1], **fit, **ksg), {}),
        'a line over mi_weight': (of(nmi.mi, x, y, sweep_grid={'mi_weight': [10.0, 1000.0]}, **variational), {}),
        'a line of another column': (of(nmi.transfer_entropy, source=x, target=y, history_window=[1, 2], **ksg),
                                     {'mean_col': 'mi_target_past_target_future_mean'}),
        'a heatmap': (of(nmi.mi, x, y, sweep_grid=sweep, **net), {}),
        'bars': (of(nmi.mi, x, y, sweep_grid=sweep, n_repeats=2, **net), {'kind': 'bar'}),
        'one configuration': (of(nmi.mi, x, y, sweep_grid=sweep, **net), {'config_id': 3}),
        'a configuration without terms': (rate, {'config_id': 0}),
        'a configuration with terms': (rate, {'config_id': 1}),
    }


_CALLS = _calls_of_every_figure()


@functools.lru_cache(maxsize=None)
def _in_bits_and_in_nats(which):
    """The options of the figure ``which`` and the result of its call in bits and in nats. Both calls train the same
    networks."""
    import neural_mi as nmi
    call, options = _CALLS[which]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return options, *(call(output=nmi.Output(units=units), seed=0, n_workers=1, show_progress=False, verbose=False)
                          for units in ('bits', 'nats'))


def _drawn(ax):
    """What a figure draws: the numbers of its lines, points, bands, bars, cells and places of texts, and its texts."""
    numbers, texts = [], []
    for axes in ax.figure.axes:
        numbers += [('line', line.get_xydata()) for line in axes.lines]
        numbers += [('bar', [bar.get_x(), bar.get_width(), bar.get_y(), bar.get_height()]) for bar in axes.patches]
        for drawn in axes.collections:
            if isinstance(drawn, QuadMesh):
                numbers.append(('cells', np.ma.filled(drawn.get_array(), np.nan)))
            elif isinstance(drawn, PathCollection):
                numbers.append(('points', drawn.get_offsets()))
            else:
                numbers += [('band', path.vertices) for path in drawn.get_paths()]
        numbers += [('text', text.get_position()) for text in axes.texts]
        legend = axes.get_legend()
        texts += [text.get_text() for text in (*axes.texts, *(legend.get_texts() if legend else ()))]
        texts += [axes.get_title(), axes.get_xlabel(), axes.get_ylabel()]
        # A figure over the swept keys names their values at ticks that it sets. matplotlib sets the other ticks.
        texts += [label.get_text() for axis in (axes.xaxis, axes.yaxis)
                  if isinstance(axis.get_major_locator(), FixedLocator) for label in axis.get_ticklabels()]
    plt.close(ax.figure)
    return [(what, np.asarray(values, dtype=float)) for what, values in numbers], texts


def _assert_same(figure, expected, rtol=1e-9):
    assert figure[1] == expected[1]
    assert [what for what, _ in figure[0]] == [what for what, _ in expected[0]]
    for (what, values), (_, wanted) in zip(figure[0], expected[0]):
        np.testing.assert_allclose(values, wanted, rtol=rtol, atol=rtol * 1e-3, err_msg=what)


class TestAFigureDrawsTheUnitsThatItsCallNames:
    """``units=`` of ``plot()`` and of ``compare()`` converts every value of information that the figure draws or
    writes. The functions of neural_mi.visualize that take values write ``units`` beside them as they are."""

    @pytest.mark.parametrize('which', list(_CALLS))
    def test_the_figure_is_the_one_of_the_call_in_these_units(self, which):
        options, bits, nats = _in_bits_and_in_nats(which)
        in_bits, in_nats = (_drawn(result.plot(show=False, **options)) for result in (bits, nats))
        assert any(text.endswith(('nats', 'nats)')) for text in in_nats[1]) and in_bits[1] != in_nats[1]
        _assert_same(_drawn(bits.plot(units='nats', show=False, **options)), in_nats)
        _assert_same(_drawn(nats.plot(units='bits', show=False, **options)), in_bits)

    @pytest.mark.parametrize('which', list(_CALLS))
    def test_the_result_stays_and_its_own_units_change_nothing(self, which):
        options, bits, _ = _in_bits_and_in_nats(which)
        before, record = _drawn(bits.plot(show=False, **options)), repr(bits.to_dict())
        _drawn(bits.plot(units='nats', show=False, **options))
        assert repr(bits.to_dict()) == record
        _assert_same(_drawn(bits.plot(units='bits', show=False, **options)), before, rtol=0)

    @pytest.mark.parametrize('which', list(_CALLS))
    def test_the_list_of_the_fields_names_every_value_of_information(self, which):
        """A value of information is LN2 times as large in nats as in bits, and every other number is the same. The
        list of ``neural_mi/units.py`` names the first and leaves out the second."""
        from neural_mi.units import LN2, is_information
        _, bits, nats = _in_bits_and_in_nats(which)
        checked = []

        def check(name, value, other):
            if isinstance(value, pd.DataFrame):
                value, other = value.to_dict('list'), other.to_dict('list')
            if isinstance(value, dict):
                for key, entry in value.items():
                    check(key if isinstance(key, str) else name, entry, other[key])
            elif isinstance(value, (list, tuple, np.ndarray)):
                for entry, other_entry in zip(value, other, strict=True):
                    check(name, entry, other_entry)
            elif isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and np.isfinite(value):
                assert other == pytest.approx(value * (LN2 if is_information(name) else 1), rel=1e-6), name
                checked.append(name)

        for table in ('dataframe', 'repeats', 'details'):
            check(table, getattr(bits, table), getattr(nats, table))
        assert {is_information(name) for name in checked} == {True, False}

    def test_the_list_of_the_fields_names_every_term_of_a_quantity(self):
        from neural_mi.analysis.quantity import QUANTITIES
        from neural_mi.units import is_information
        terms = {term.key for kind in QUANTITIES.values() if len(kind.terms) > 1 for term in kind.terms}
        assert len(terms) > 5 and all(is_information(key) for key in terms)

    def test_the_list_of_the_fields_names_no_setting(self):
        from neural_mi.defaults import BASE_PARAMS_SCHEMA, PROCESSOR_PARAMS_SCHEMA
        from neural_mi.units import is_information
        assert not [key for key in (*BASE_PARAMS_SCHEMA, *PROCESSOR_PARAMS_SCHEMA) if is_information(key)]

    @pytest.mark.parametrize('which', ['a training curve', 'a ladder', 'a line', 'a line of fits'])
    def test_compare_draws_every_result_in_one_unit(self, which):
        """The unit is the one that the call names, or else the one of the first result."""
        _, bits, nats = _in_bits_and_in_nats(which)

        def overlay(*results, **options):
            return _drawn(Results.compare(list(results), show=False, **options))

        in_bits, in_nats = overlay(bits, bits), overlay(nats, nats)
        assert in_bits[1] != in_nats[1]
        _assert_same(overlay(bits, nats), in_bits)
        _assert_same(overlay(nats, bits), in_nats)
        _assert_same(overlay(bits, nats, units='nats'), in_nats)
        _assert_same(overlay(nats, bits, units='bits'), in_bits)

    def test_units_left_unset_are_those_of_the_result(self):
        """``units=None`` leaves the setting unset, as ``nmi.Output(units=None)`` does."""
        _, bits, nats = _in_bits_and_in_nats('a training curve')
        assert bits.plot(units=None, show=False).get_ylabel() == 'MI (bits)'
        assert Results.compare([nats, bits], units=None, show=False).get_ylabel() == 'Test MI (nats)'
        plt.close('all')

    @pytest.mark.parametrize('value, error, text', [
        ('bit', ValueError, "must be one of 'bits' or 'nats'. It is 'bit'. Did you mean 'bits'?"),
        ('shannon', ValueError, "must be one of 'bits' or 'nats'. It is 'shannon'."),
        (1, TypeError, "must be one of 'bits' or 'nats'. It is 1."),
    ])
    def test_an_unknown_unit_is_refused_as_output_refuses_it(self, value, error, text):
        import neural_mi as nmi
        _, bits, _ = _in_bits_and_in_nats('a training curve')
        open_figures = plt.get_fignums()
        x = np.zeros((9, 1))
        for place, call in (('nmi.Output', lambda: nmi.mi(x, x, output=nmi.Output(units=value))),
                            ('plot', lambda: bits.plot(units=value, show=False)),
                            ('compare', lambda: Results.compare([bits, bits], units=value, show=False))):
            with pytest.raises(error) as refused:
                call()
            assert str(refused.value) == f'{place}(units=...) {text}'
        assert plt.get_fignums() == open_figures
