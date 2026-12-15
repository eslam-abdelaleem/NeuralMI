# tests/test_visualize.py
"""The plotting functions and the per-mode plots of ``Results``.

Covers:
  - the publication style, sweep curves and the bias-correction fit
  - the estimate plot and its conservative_epoch marker
  - the dimensionality plot: the MI against embedding dimension
  - conditional and transfer plots
  - Results.compare() for estimate mode
  - the rigorous plot's is_reliable=False annotation
"""
import pytest
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from unittest.mock import patch

from neural_mi.results import Results
from tests import results_factory as rf
from neural_mi.visualize.plot import (
    set_publication_style,
    plot_sweep_curve,
    plot_rigorous_fit,
    plot_dimensionality_curve,
    plot_sweep_heatmap,
    plot_sweep_bar,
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

    @patch('matplotlib.pyplot.show')
    def test_several_repeats_draw_one_curve_each(self, mock_show):
        rows = [{'config_id': 0, 'repeat_id': rid, 'estimate': 0.4, 'test_mi_history': [0.1, 0.3, 0.4]}
                for rid in range(3)]
        ax = rf.make_results('estimate', rows).plot(show=False)
        labels = {t.get_text() for t in ax.get_legend().get_texts()}
        assert {'run 0', 'run 1', 'run 2'} <= labels
        plt.close('all')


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
# conditional and transfer mode plots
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
# Results.compare() for estimate mode
# ---------------------------------------------------------------------------

class TestCompareEstimateMode:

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
        """The reason shown is the check that decided it, and only that one."""
        ax = _rigorous_result({'is_reliable': False, 'has_large_residual': True,
                               'has_high_leverage': True}).plot(show=False)
        texts = [t.get_text() for t in ax.texts]
        assert any('gamma=1 leverage' in t for t in texts), texts
        assert not any('fit_quality' in t for t in texts), texts
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_unreliable_no_false_reason_when_neither_flag_set(self, mock_show):
        """is_reliable can be False from too few surviving gamma points alone."""
        ax = _rigorous_result({'is_reliable': False, 'has_large_residual': False,
                               'has_high_leverage': False}).plot(show=False)
        texts = [t.get_text() for t in ax.texts]
        assert any('unreliable' in t.lower() for t in texts)
        assert not any('warning=True' in t for t in texts), texts
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_every_repeat_gets_its_own_annotation(self, mock_show):
        r = rf.rigorous(fits=[{'estimate': 0.5, 'is_reliable': True},
                              {'estimate': 0.6, 'is_reliable': False, 'has_high_leverage': True}],
                        gammas=range(1, 5))
        ax = r.plot(show=False)
        joined = '\n'.join(t.get_text() for t in ax.texts)
        assert 'run 0: extrapolation reliable' in joined
        assert 'run 1: extrapolation unreliable' in joined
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
    """Results.plot() for the pairs of channels must use its own channel-count-aware
    default figure size, not the generic (10, 6) every other mode gets --
    the generic top-level axes creation in plot() was pre-empting pairwise's
    own sizing logic before it ever ran (figsize was already consumed and ax
    was already non-None by the time the pairwise branch checked them)."""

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
