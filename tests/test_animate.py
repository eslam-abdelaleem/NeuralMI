# tests/test_animate.py
"""Tests for animate_training() and result.animate()."""
import warnings
import pytest
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as manim
from unittest.mock import patch

from neural_mi.visualize.animate import (
    animate_training,
    _auto_panels,
    _fit_reducer,
    _resolve_scatter_color,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_result(
    max_epochs=5,
    n_tracked=20,
    embedding_dim=4,
    include_spectral=False,
    include_spectrum=False,
    include_embeddings=True,
    include_train=False,
):
    """A one-repeat result with synthetic training history, in the shape the call returns."""
    from tests import results_factory as rf
    extra = {}
    if include_train:
        extra['train_mi_history'] = list(np.linspace(0.2, 1.1, max_epochs))
    if include_spectral or include_spectrum:
        spectral = []
        for e in range(max_epochs):
            entry = {'participation_ratio_singular': 1.0 + e * 0.1}
            if include_spectrum:
                entry['embedding_spectrum'] = list(np.linspace(1.0, 0.1, 8))
            spectral.append(entry)
        extra['embedding_spectrum_history'] = spectral
    embeddings = None
    if include_embeddings:
        embeddings = {
            'embedding_history_x': [np.random.randn(n_tracked, embedding_dim).astype(np.float32)
                                    for _ in range(max_epochs)],
            'embedding_history_y': [np.random.randn(n_tracked, embedding_dim).astype(np.float32)
                                    for _ in range(max_epochs)],
        }
    return rf.estimate(mi=1.0, history=tuple(np.linspace(0.1, 1.0, max_epochs)),
                       best_epoch=max_epochs - 1, embeddings=embeddings, **extra)


# ---------------------------------------------------------------------------
# _auto_panels
# ---------------------------------------------------------------------------

class TestAutoPanels:
    def test_mi_always_present(self):
        panels = _auto_panels({'test_mi_history': [1.0]})
        assert 'mi' in panels

    def test_spectral_metrics_detected(self):
        details = {
            'test_mi_history': [1.0],
            'embedding_spectrum_history': [{'participation_ratio_singular': 2.0}],
        }
        panels = _auto_panels(details)
        assert 'spectral_metrics' in panels

    def test_spectrum_detected(self):
        details = {
            'test_mi_history': [1.0],
            'embedding_spectrum_history': [{'participation_ratio_singular': 2.0, 'embedding_spectrum': [1, 2, 3]}],
        }
        panels = _auto_panels(details)
        assert 'spectrum' in panels

    def test_embeddings_detected(self):
        details = {
            'test_mi_history': [1.0],
            'embedding_history_x': [np.zeros((5, 4))],
        }
        panels = _auto_panels(details)
        assert 'embeddings' in panels

    def test_no_embeddings_when_absent(self):
        panels = _auto_panels({'test_mi_history': [1.0]})
        assert 'embeddings' not in panels


# ---------------------------------------------------------------------------
# _fit_reducer
# ---------------------------------------------------------------------------

class TestFitReducer:
    def test_no_reduction_when_embedding_dim_le_n_components(self):
        # embedding_dim=2, n_components=2 — no reduction needed
        history = [np.random.randn(10, 2) for _ in range(3)]
        reducer, reduced = _fit_reducer(history, n_components=2, reduction_method='pca')
        assert reducer is None
        assert len(reduced) == 3
        assert reduced[0].shape == (10, 2)

    def test_reduction_none_returns_first_n_components(self):
        history = [np.random.randn(10, 8) for _ in range(3)]
        reducer, reduced = _fit_reducer(history, n_components=2, reduction_method='none')
        assert reducer is None
        assert reduced[0].shape == (10, 2)

    def test_pca_reduction_shape(self):
        pytest.importorskip('sklearn')
        history = [np.random.randn(30, 8).astype(np.float32) for _ in range(4)]
        reducer, reduced = _fit_reducer(history, n_components=2, reduction_method='pca')
        assert reducer is not None
        assert len(reduced) == 4
        assert all(r.shape == (30, 2) for r in reduced)

    @pytest.mark.parametrize('rows', [[0, 41], range(120)], ids=['two rows', 'every row'])
    def test_a_row_that_is_not_finite_has_no_projection(self, rows):
        """The other rows get the coordinates that a fit on these rows alone gives."""
        pytest.importorskip('sklearn')
        stacked = np.random.default_rng(0).normal(size=(120, 8)).astype(np.float32)
        stacked[list(rows), 3] = np.nan
        _, reduced = _fit_reducer(list(stacked.reshape(4, 30, 8)), n_components=2, reduction_method='pca')
        points = np.concatenate(reduced)
        finite = np.isfinite(stacked).all(axis=1)
        assert points.shape == (120, 2) and points.dtype == np.float32
        assert np.isnan(points[~finite]).all()
        if finite.any():
            _, [alone] = _fit_reducer([stacked[finite]], n_components=2, reduction_method='pca')
            np.testing.assert_array_equal(points[finite], alone)


# ---------------------------------------------------------------------------
# _resolve_scatter_color
# ---------------------------------------------------------------------------

class TestResolveScatterColor:
    def test_none_has_no_colormap(self):
        # Without values there is nothing to map, and a colormap passed anyway
        # makes matplotlib warn that it is ignored.
        c, cmap, vmin, vmax, is_cat = _resolve_scatter_color(None)
        assert c is None
        assert cmap is None
        assert vmin is None

    def test_continuous_float_array(self):
        arr = np.array([0.1, 0.5, 0.9], dtype=float)
        c, cmap, vmin, vmax, is_cat = _resolve_scatter_color(arr)
        assert cmap == 'viridis'
        np.testing.assert_array_almost_equal(c, arr)
        assert vmin is None
        assert not is_cat

    def test_categorical_int_array(self):
        arr = np.array([0, 1, 2, 0, 1], dtype=int)
        c, cmap, vmin, vmax, is_cat = _resolve_scatter_color(arr)
        # vmin/vmax should be set for categorical
        assert vmin is not None
        assert vmax is not None
        # c should be float (mapped indices)
        assert c.dtype == float
        assert is_cat

    def test_categorical_string_array(self):
        arr = np.array(['a', 'b', 'a', 'c'])
        c, cmap, vmin, vmax, is_cat = _resolve_scatter_color(arr)
        assert vmin is not None
        assert len(c) == 4


# ---------------------------------------------------------------------------
# animate_training — basic smoke tests
# ---------------------------------------------------------------------------

class TestAnimateTraining:

    @patch('matplotlib.pyplot.show')
    def test_mi_only_returns_funcanimation(self, mock_show):
        result = _make_result(include_embeddings=False)
        anim = animate_training(result, panels=['mi'], show=False)
        assert isinstance(anim, manim.FuncAnimation)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_auto_panels_runs(self, mock_show):
        result = _make_result(include_embeddings=False)
        anim = animate_training(result, show=False)
        assert isinstance(anim, manim.FuncAnimation)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_spectral_metrics_panel(self, mock_show):
        result = _make_result(include_spectral=True, include_embeddings=False)
        anim = animate_training(result, panels=['mi', 'spectral_metrics'], show=False)
        assert isinstance(anim, manim.FuncAnimation)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_spectrum_panel(self, mock_show):
        result = _make_result(include_spectrum=True, include_embeddings=False)
        anim = animate_training(result, panels=['mi', 'spectrum'], show=False)
        assert isinstance(anim, manim.FuncAnimation)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_train_mi_overlay(self, mock_show):
        result = _make_result(include_train=True, include_embeddings=False)
        anim = animate_training(result, panels=['mi'], show=False)
        assert isinstance(anim, manim.FuncAnimation)
        plt.close('all')

    def test_missing_test_mi_history_raises(self):
        from tests import results_factory as rf
        result = rf.estimate(history=None, train_mi_history=[0.5, 0.6])
        with pytest.raises(ValueError, match="This result holds no training curve"):
            animate_training(result, show=False)

    def test_no_panels_raises(self):
        """If panels list leads to empty col_spec, should raise."""
        result = _make_result(include_embeddings=False)
        # 'embeddings' panel with no embedding data → warning then removed → empty
        with warnings.catch_warnings(record=True):
            warnings.simplefilter('always')
            with pytest.raises(ValueError, match="No panels"):
                animate_training(result, panels=['embeddings'], show=False)
        plt.close('all')


# ---------------------------------------------------------------------------
# animate_training — embedding panels
# ---------------------------------------------------------------------------

class TestAnimateEmbeddings:

    @patch('matplotlib.pyplot.show')
    def test_single_embedding_label_array(self, mock_show):
        pytest.importorskip('sklearn')
        result = _make_result(n_tracked=20, embedding_dim=8)
        labels = np.random.randint(0, 3, size=20)
        anim = animate_training(
            result,
            panels=['mi', 'embeddings'],
            embedding_labels=labels,
            show=False,
            reduction_method='pca',
        )
        assert isinstance(anim, manim.FuncAnimation)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_category_labels_get_a_legend_and_no_colorbar(self, mock_show):
        pytest.importorskip('sklearn')
        result = _make_result(n_tracked=20, embedding_dim=8)
        labels = np.array(['a', 'b'] * 10)
        anim = animate_training(result, panels=['embeddings'], embedding_labels=labels,
                                show=False, reduction_method='pca')
        axes = anim._fig.axes
        assert len(axes) == 1
        assert axes[0].get_legend() is not None
        assert [t.get_text() for t in axes[0].get_legend().get_texts()] == ['a', 'b']
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_continuous_labels_get_a_colorbar_and_no_legend(self, mock_show):
        pytest.importorskip('sklearn')
        result = _make_result(n_tracked=20, embedding_dim=8)
        labels = np.linspace(0.0, 1.0, 20)
        anim = animate_training(result, panels=['embeddings'], embedding_labels=labels,
                                show=False, reduction_method='pca')
        axes = anim._fig.axes
        assert len(axes) == 2
        assert axes[0].get_legend() is None
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_embeddings_of_y_are_not_reduced(self, mock_show):
        pytest.importorskip('sklearn')
        result = _make_result(n_tracked=20, embedding_dim=8)
        with patch('neural_mi.visualize.animate._fit_reducer',
                   wraps=_fit_reducer) as fit:
            animate_training(result, panels=['embeddings'], show=False, reduction_method='pca')
        assert fit.call_count == 1
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_dict_embedding_labels_multiple_subplots(self, mock_show):
        pytest.importorskip('sklearn')
        result = _make_result(n_tracked=20, embedding_dim=8)
        labels = {
            'category': np.random.randint(0, 3, size=20),
            'position': np.random.randn(20).astype(float),
        }
        anim = animate_training(
            result,
            panels=['mi', 'embeddings'],
            embedding_labels=labels,
            show=False,
            reduction_method='pca',
        )
        assert isinstance(anim, manim.FuncAnimation)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_embeddings_without_history_warns_and_removes_panel(self, mock_show):
        """When embedding panel is requested but no history, emit a warning."""
        result = _make_result(include_embeddings=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            anim = animate_training(
                result,
                panels=['mi', 'embeddings'],
                show=False,
            )
        messages = [str(w.message) for w in caught]
        assert any('embedding_history_x' in m or 'track_embeddings' in m
                   for m in messages), f"Expected embedding warning, got: {messages}"
        assert isinstance(anim, manim.FuncAnimation)
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_3d_embeddings(self, mock_show):
        pytest.importorskip('sklearn')
        result = _make_result(n_tracked=20, embedding_dim=8)
        anim = animate_training(
            result,
            panels=['embeddings'],
            n_components=3,
            show=False,
            reduction_method='pca',
        )
        assert isinstance(anim, manim.FuncAnimation)
        plt.close('all')

    @pytest.mark.parametrize('n_components', [2, 3])
    def test_each_frame_draws_its_epoch(self, n_components):
        """The curve ends at the epoch of the frame. The points are the embeddings of this epoch."""
        result = _make_result(embedding_dim=n_components)
        history = result.details[0]['embeddings'][0]['embedding_history_x']
        anim = result.animate(n_components=n_components, show=False)
        curve, (points,) = anim._fig.axes[0].lines[0], anim._fig.axes[-1].collections
        for epoch in range(len(history)):
            anim._draw_frame(epoch)
            assert list(curve.get_ydata()) == list(result.repeats['test_mi_history'][0])[:epoch + 1]
            drawn = points.get_offsets() if n_components == 2 else np.stack(points._offsets3d, axis=1)
            assert np.array_equal(drawn, history[epoch])
        plt.close('all')

    @patch('matplotlib.pyplot.show')
    def test_reduction_none(self, mock_show):
        """reduction='none' should use first n_components dimensions directly."""
        result = _make_result(n_tracked=20, embedding_dim=4)
        anim = animate_training(
            result,
            panels=['mi', 'embeddings'],
            n_components=2,
            reduction_method='none',
            show=False,
        )
        assert isinstance(anim, manim.FuncAnimation)
        plt.close('all')


# ---------------------------------------------------------------------------
# result.animate() — thin wrapper
# ---------------------------------------------------------------------------

class TestResultAnimate:
    @patch('neural_mi.results.animate_training')
    def test_result_animate_delegates_to_animate_training(self, mock_fn):
        mock_fn.return_value = MagicMock(spec=manim.FuncAnimation)
        result = _make_result(include_embeddings=False)
        result.animate(show=False, fps=5)
        mock_fn.assert_called_once_with(result, config_id=None, repeat_id=None, show=False, fps=5)


# Avoid matplotlib object import error in mock
from unittest.mock import MagicMock  # noqa: E402 (already imported via top-level, harmless)


# ---------------------------------------------------------------------------
# Picking one network
# ---------------------------------------------------------------------------

class TestAnEpochWithNaN:
    """reference/USING.md: an epoch whose values are NaN leaves a gap in the curves. The panels of the spectrum and of
    the embeddings are empty at this epoch."""

    @staticmethod
    def _with_nan(epochs, embedding_dim=4):
        result = _make_result(embedding_dim=embedding_dim, include_spectral=True, include_spectrum=True,
                              include_train=True)
        repeat, embeddings = result.repeats.iloc[0], result.details[0]['embeddings'][0]
        for epoch in epochs:
            repeat['test_mi_history'][epoch] = repeat['train_mi_history'][epoch] = np.nan
            repeat['embedding_spectrum_history'][epoch].update(participation_ratio_singular=np.nan,
                                                               embedding_spectrum=[np.nan] * 8)
            embeddings['embedding_history_x'][epoch][:] = np.nan
        return result

    @pytest.mark.parametrize('n_components', [2, 3])
    @pytest.mark.parametrize('embedding_dim', [3, 4], ids=['three dimensions', 'reduced'])
    def test_the_limits_are_those_of_the_other_epochs(self, n_components, embedding_dim):
        if embedding_dim > n_components:
            pytest.importorskip('sklearn')
        result = self._with_nan([2], embedding_dim)
        figure = result.animate(show=False, n_components=n_components)._fig
        _, points = _fit_reducer(result.details[0]['embeddings'][0]['embedding_history_x'], n_components, 'pca')
        points = np.concatenate([p for epoch, p in enumerate(points) if epoch != 2])
        of_embeddings = figure.axes[-1]
        limits = [of_embeddings.get_xlim(), of_embeddings.get_ylim()]
        limits += [of_embeddings.get_zlim()] if n_components == 3 else []
        for (low, high), values in zip(limits, points.T):
            assert low < values.min() and values.max() < high
        assert figure.axes[2].get_ylim() == pytest.approx((0, 1.12))
        plt.close('all')

    def test_a_network_without_a_finite_recording_has_empty_panels(self):
        figure = self._with_nan(range(5)).animate(show=False)._fig
        assert all(np.isfinite([*ax.get_xlim(), *ax.get_ylim()]).all() for ax in figure.axes)
        plt.close('all')

    def test_an_infinite_value_sets_no_limit(self):
        result = _make_result(include_embeddings=False, include_train=True)
        result.repeats.iloc[0]['train_mi_history'][3] = -np.inf
        low, high = result.animate(show=False)._fig.axes[0].get_ylim()
        assert -1 < low < 0.1 and 1.1 < high < 2
        plt.close('all')


def _axis_result(analysis, axis, kind=None):
    """A result whose networks differ along ``axis`` and in ``repeat_id``. ``kind`` is the quantity of its view."""
    import itertools
    import pandas as pd
    from neural_mi.analysis.analyses import view_of
    from neural_mi.results import Results
    names = list(axis)
    rows, embeddings = [], {}
    for values in itertools.product(*axis.values(), (0, 1)):
        *point, rid = values
        rows.append({'config_id': 0, **dict(zip(names, point)), 'repeat_id': rid, 'estimate': 1.0,
                     'test_mi_history': [0.1, float(sum(point) + rid)]})
        embeddings[(*point, rid)] = {'embedding_history_x': [np.zeros((4, 2))],
                                     'embedding_history_y': [np.zeros((4, 2))],
                                     'tag': (*point, rid)}
    return Results(settings={'axis_keys': names}, repeats=pd.DataFrame(rows),
                   details={0: {'embeddings': embeddings}}, view=view_of(analysis, kind))


class TestPickOneNetwork:
    def test_the_axis_values_and_repeat_id_pick_the_network(self):
        view = _axis_result('pairwise', {'channel_y': (0, 2)})._one_network(repeat_id=1, channel_y=2)
        assert view['tag'] == (2, 1) and view['test_mi_history'][-1] == 3.0

    def test_an_ambiguous_call_names_the_keys_to_pass(self):
        with pytest.raises(ValueError, match=r"Pass channel_y=\.\.\., repeat_id=\.\.\."):
            _axis_result('pairwise', {'channel_y': (0, 2)})._one_network()
        with pytest.raises(ValueError, match=r"Pass repeat_id=\.\.\. \(repeat_id in \[0, 1\]\)"):
            _axis_result('pairwise', {'channel_y': (0, 2)})._one_network(channel_y=0)

    def test_a_dimensionality_network_is_picked_by_split_size_and_restart(self):
        result = _axis_result('dimensionality', {'channel_split_id': (0, 1), 'embedding_dim': (2, 4)})
        assert result._one_network(channel_split_id=1, embedding_dim=4, repeat_id=0)['tag'] == (1, 4, 0)
        with pytest.raises(ValueError, match='embedding_dim=...'):
            result._one_network(channel_split_id=1, repeat_id=0)

    def test_a_network_without_recorded_embeddings_does_not_get_those_of_another(self):
        """A network that failed to train has none."""
        result = _axis_result('pairwise', {'channel_y': (0,)})
        del result.details[0]['embeddings'][(0, 0)]
        assert 'tag' not in result._one_network(channel_y=0, repeat_id=0)
        assert result._one_network(channel_y=0, repeat_id=1)['tag'] == (0, 1)

    def test_a_value_no_network_has_is_refused(self):
        with pytest.raises(ValueError, match='No network of configuration 0 has channel_y=5'):
            _axis_result('pairwise', {'channel_y': (0, 2)})._one_network(channel_y=5, repeat_id=0)

    def test_an_axis_of_another_analysis_is_refused(self):
        """A keyword that picks no network of this result gets the message of a name that a place does not
        have (neural_mi.places.name_error)."""
        with pytest.raises(TypeError, match="This figure takes no `channel_split_id`"):
            _axis_result('pairwise', {'channel_y': (0, 2)})._one_network(channel_split_id=0)

    def test_animate_forwards_the_axis_values(self):
        result = _axis_result('pairwise', {'channel_x': (0,), 'channel_y': (1, 2)})
        with pytest.raises(ValueError, match=r"animate\(\) shows one network"):
            animate_training(result, show=False)
        anim = animate_training(result, channel_x=0, channel_y=2, repeat_id=1, panels=['mi'], show=False)
        assert isinstance(anim, manim.FuncAnimation)
        plt.close('all')

    def test_animate_takes_the_axis_values_under_the_names_of_the_view(self):
        """A function whose signals are a source and a target names the channels of a pair channel_source and
        channel_target. animate() picks a network by these names and refuses the names of the pairs of mi()."""
        from neural_mi.analysis.quantity import QUANTITIES
        result = _axis_result('pairwise', {'channel_source': (0,), 'channel_target': (1, 2)},
                              kind=QUANTITIES['transfer_entropy'])
        anim = animate_training(result, channel_source=0, channel_target=2, repeat_id=1, panels=['mi'], show=False)
        assert isinstance(anim, manim.FuncAnimation)
        with pytest.raises(TypeError, match=r"animate\(\) takes no `channel_x`"):
            animate_training(result, channel_x=0, channel_y=2, repeat_id=1, panels=['mi'], show=False)
        plt.close('all')


def test_animate_names_the_terms_of_a_result_of_several_networks():
    """A conditional MI combines a network for each of its terms. Each network has its own curve, so animate()
    has no one network to draw, and the message says where the curves are."""
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x, y, w = rng.normal(size=(400, 2)), rng.normal(size=(400, 1)), rng.normal(size=(400, 1))
    result = nmi.conditional_mi(x, y, given=w, model=nmi.Model(hidden_dim=8, embedding_dim=4, n_layers=1),
                                training=nmi.Training(max_epochs=2), show_progress=False, seed=0)
    with pytest.raises(ValueError, match="combines the networks of 2 terms, mi_xw_y and mi_w_y. Each network has its "
                                         "own training curve"):
        result.animate(show=False)


def test_animate_refuses_a_keyword_that_it_does_not_take():
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 2))
    result = nmi.mi(x, x + rng.normal(size=(400, 2)), model=nmi.Model(hidden_dim=8, embedding_dim=4, n_layers=1),
                    training=nmi.Training(max_epochs=2), show_progress=False, seed=0)
    with pytest.raises(TypeError, match=r"animate\(\) takes no `dpi`"):
        result.animate(show=False, dpi=100)
    with pytest.raises(TypeError, match=r"animate\(\) takes no `figsze`. Did you mean `figsize`\?"):
        result.animate(show=False, figsze=(3, 3))


def test_animate_gives_the_reason_for_a_rigorous_result_and_for_an_estimator_without_a_network():
    """A rigorous result holds one network for each chunk of the ladder, each with its own curve. KSG trains no
    network, so its result holds no curve."""
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 2))
    y = x + rng.normal(size=(600, 2))
    rigorous = nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2]),
                      model=nmi.Model(hidden_dim=8, embedding_dim=4, n_layers=1),
                      training=nmi.Training(max_epochs=2), show_progress=False, seed=0)
    with pytest.raises(ValueError, match="combines 3 networks, one for each chunk of the rigorous correction"):
        rigorous.animate(show=False)
    with pytest.raises(ValueError, match="This result holds no training curve"):
        nmi.mi(x, y, estimator=nmi.Estimator('ksg'), show_progress=False).animate(show=False)


def test_animate_names_a_column_of_curves_only_where_the_result_has_it():
    """A rung of a rigorous difference keeps the combined value of its networks, and coding_precision() scores one
    network at each level. No table of these results has a training curve."""
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x, y, w = rng.normal(size=(400, 2)), rng.normal(size=(400, 1)), rng.normal(size=(400, 1))
    settings = dict(model=nmi.Model(hidden_dim=8, embedding_dim=4, n_layers=1), training=nmi.Training(max_epochs=2),
                    show_progress=False, seed=0)
    ladder = dict(rigorous=nmi.Rigorous(n_chunks=[1, 2]), **settings)
    for result in (nmi.conditional_mi(x, y, given=w, **ladder),
                   nmi.transfer_entropy(source=x, target=y, history_window=1, both_directions=True, **ladder),
                   nmi.conditional_mi(x, y, given=w, estimator=nmi.Estimator('gaussian')),
                   nmi.coding_precision(x, y, corruption_levels=[0.5], **settings)):
        tables = [result.repeats, result.details[0].get('trainings', result.repeats)]
        assert not any('test_mi_history' in table for table in tables)
        with pytest.raises(ValueError, match=r"This result holds no training curve, so animate\(\) has nothing to"):
            result.animate(show=False)


def test_animate_gives_the_error_that_stopped_the_training_of_a_failed_network():
    from tests import results_factory as rf
    rows = [{'config_id': 0, 'repeat_id': 0, 'estimate': np.nan, 'training_error': 'Training stopped after 3 NaN.'},
            {'config_id': 0, 'repeat_id': 1, 'estimate': 0.4, 'test_mi_history': [0.1, 0.3, 0.4]}]
    result = rf.make_results('estimate', rows)
    with pytest.raises(ValueError) as error:
        result.animate(repeat_id=0, show=False)
    assert str(error.value) == ("The network failed to train, so animate() has no training curve to draw. "
                                "Training stopped after 3 NaN.")
    assert isinstance(result.animate(repeat_id=1, show=False), manim.FuncAnimation)
    plt.close('all')


# ---------------------------------------------------------------------------
# animate() checks its arguments before it draws
# ---------------------------------------------------------------------------

def _said(call):
    """The value of ``call`` and the texts of the warnings of the library that it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        value = call()
    return value, [str(w.message) for w in caught if 'Animation was deleted' not in str(w.message)]


class TestAnimateChecksItsArguments:

    def test_a_panel_that_does_not_exist_is_refused(self):
        result = _make_result(include_spectrum=True)
        with pytest.raises(ValueError, match=r"animate\(panels=\.\.\.\) must be a list of the panels 'mi', "
                                             r"'spectral_metrics', 'spectrum' and 'embeddings'\. It is "
                                             r"\['mi', 'spectrm'\]\. Did you mean 'spectrum'\?"):
            animate_training(result, panels=['mi', 'spectrm'], show=False)
        assert not plt.get_fignums()

    def test_one_panel_can_be_given_by_its_name(self):
        anim, said = _said(lambda: animate_training(_make_result(), panels='mi', show=False))
        assert [ax.get_title() for ax in anim._fig.axes] == ['Training History'] and not said
        plt.close('all')

    @pytest.mark.parametrize('panel', ['spectral_metrics', 'spectrum'])
    def test_a_panel_without_its_recording_is_left_out_and_the_call_says_so(self, panel):
        """The repeat holds no spectrum of the embeddings. The embedding panel has the same warning."""
        anim, said = _said(lambda: animate_training(_make_result(), panels=['mi', panel], show=False))
        assert [ax.get_title() for ax in anim._fig.axes] == ['Training History']
        assert said == [f"panels includes '{panel}' but this repeat holds no 'embedding_spectrum_history'. Pass "
                        f"Output(track_embedding_spectrum=True) to record the spectrum of the embeddings per epoch. "
                        f"Removing the '{panel}' panel."]
        plt.close('all')

    def test_the_spectrum_panel_needs_the_spectrum_in_the_recording(self):
        """A recording with the participation ratio alone draws the spectral metrics and no spectrum."""
        anim, said = _said(lambda: animate_training(_make_result(include_spectral=True),
                                                    panels=['spectral_metrics', 'spectrum'], show=False))
        assert [ax.get_title() for ax in anim._fig.axes] == ['Spectral Dimensionality']
        assert len(said) == 1 and "panels includes 'spectrum'" in said[0]
        plt.close('all')

    def test_the_panels_that_hold_their_recordings_are_all_drawn(self):
        pytest.importorskip('sklearn')
        result = _make_result(include_spectrum=True, embedding_dim=8)
        anim, said = _said(lambda: animate_training(
            result, panels=['mi', 'spectral_metrics', 'spectrum', 'embeddings'], show=False))
        assert len(anim._fig.axes) == 4 and not said
        plt.close('all')

    @pytest.mark.parametrize('n_components', [1, 4])
    def test_n_components_is_2_or_3(self, n_components):
        with pytest.raises(ValueError,
                           match=rf"animate\(n_components=\.\.\.\) must be 2 or 3\. It is {n_components}\."):
            animate_training(_make_result(embedding_dim=8), n_components=n_components, show=False)
        assert not plt.get_fignums()

    def test_n_components_cannot_exceed_the_embedding_dimension(self):
        with pytest.raises(ValueError, match=r"animate\(n_components=3\) draws 3 dimensions of the embeddings, but "
                                             r"the embeddings of this network have only 2\."):
            animate_training(_make_result(embedding_dim=2), n_components=3, show=False)

    @pytest.mark.parametrize('embedding_dim, panels', [(2, None), (8, None), (8, ['mi'])],
                             ids=['no reduction is applied', 'a reduction is applied', 'no embedding panel'])
    def test_a_reduction_that_does_not_exist_is_refused_in_every_call(self, embedding_dim, panels):
        with pytest.raises(ValueError, match="It is 'pac'"):
            animate_training(_make_result(embedding_dim=embedding_dim), panels=panels, reduction_method='pac',
                             show=False)
        assert not plt.get_fignums()

    @pytest.mark.parametrize('embedding_dim, reduction_method, label', [(2, 'pca', 'Dim 1'), (8, 'none', 'Dim 1'),
                                                                        (8, 'pca', 'PCA-1')])
    def test_the_axes_name_the_reduction_that_was_applied(self, embedding_dim, reduction_method, label):
        pytest.importorskip('sklearn')
        anim, _ = _said(lambda: animate_training(_make_result(embedding_dim=embedding_dim), panels=['embeddings'],
                                                 reduction_method=reduction_method, show=False))
        assert anim._fig.axes[0].get_xlabel() == label
        plt.close('all')

    def test_the_first_labels_colour_the_rows_that_the_animation_draws(self):
        """The result holds the embeddings of its first 20 rows. An array with one label for each of 50 rows of the
        data colours them by its first 20 labels."""
        result = _make_result(n_tracked=20, embedding_dim=2)
        labels = np.linspace(0.0, 1.0, 50)
        anim, _ = _said(lambda: animate_training(result, panels=['embeddings'], embedding_labels=labels, show=False))
        assert np.allclose(anim._fig.axes[0].collections[0].get_array(), labels[:20])
        both = {'a': np.arange(50) % 3, 'b': labels}
        anim, _ = _said(lambda: animate_training(result, panels=['embeddings'], embedding_labels=both, show=False))
        assert np.allclose(anim._fig.axes[0].collections[0].get_array(), np.arange(20) % 3)
        assert np.allclose(anim._fig.axes[1].collections[0].get_array(), labels[:20])
        plt.close('all')

    def test_fewer_labels_than_drawn_rows_are_refused(self):
        result = _make_result(n_tracked=20, embedding_dim=2)
        with pytest.raises(ValueError, match=r"animate\(embedding_labels=\.\.\.\) holds 12 labels\. The animation "
                                             r"draws the first 20 rows of the data"):
            animate_training(result, panels=['embeddings'], embedding_labels=np.arange(12), show=False)
        with pytest.raises(ValueError, match=r"animate\(embedding_labels=\.\.\.\) of 'position' holds 12 labels"):
            animate_training(result, panels=['embeddings'], show=False,
                             embedding_labels={'kind': np.arange(20), 'position': np.arange(12)})
        plt.close('all')


class TestAnimateWritesItsFile:

    def test_a_path_without_an_extension_is_refused_before_the_figure_is_made(self, tmp_path):
        with pytest.raises(ValueError, match=r"animate\(output_path=\.\.\.\) must end in the extension of its format"):
            animate_training(_make_result(), panels=['mi'], output_path=str(tmp_path / 'training'), show=False)
        assert not plt.get_fignums() and not list(tmp_path.iterdir())

    def test_a_gif_is_written_without_ffmpeg(self, tmp_path):
        with patch.object(manim.writers, 'is_available', return_value=False):
            _, said = _said(lambda: animate_training(_make_result(), panels=['mi'], show=False,
                                                     output_path=str(tmp_path / 'training.gif')))
        assert not said and (tmp_path / 'training.gif').read_bytes()[:3] == b'GIF'
        plt.close('all')

    def test_without_ffmpeg_a_video_is_written_as_a_gif_and_the_call_says_where(self, tmp_path):
        with patch.object(manim.writers, 'is_available', return_value=False):
            _, said = _said(lambda: animate_training(_make_result(), panels=['mi'], show=False,
                                                     output_path=str(tmp_path / 'training.mp4')))
        written = tmp_path / 'training.gif'
        assert said == [f"FFMpeg was not found and the animation is written with PillowWriter as a GIF, to "
                        f"'{written}'. Install ffmpeg to export MP4."]
        assert [path.name for path in tmp_path.iterdir()] == ['training.gif'] and written.read_bytes()[:3] == b'GIF'
        plt.close('all')

    def test_with_ffmpeg_a_video_goes_to_the_writer_of_ffmpeg(self, tmp_path):
        path = str(tmp_path / 'training.mp4')
        with patch.object(manim.writers, 'is_available', return_value=True), \
                patch.object(manim.FuncAnimation, 'save') as save:
            _, said = _said(lambda: animate_training(_make_result(), panels=['mi'], show=False, output_path=path))
        assert not said and save.call_args.args == (path,)
        assert isinstance(save.call_args.kwargs['writer'], manim.FFMpegWriter)
        plt.close('all')


def test_plot_embeddings_names_the_axes_of_embeddings_without_a_reduction():
    from neural_mi.visualize.plot import plot_embeddings
    pytest.importorskip('sklearn')
    points = np.random.default_rng(0).normal(size=(30, 3))
    ax = plot_embeddings(points[:, :2], show=False)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ('Dim 1', 'Dim 2')
    ax = plot_embeddings(points, reduction_method='none', n_components=3, show=False)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ('Dim 1', 'Dim 2', 'Dim 3')
    ax = plot_embeddings(points, reduction_method='pca', show=False)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ('PCA-1', 'PCA-2')
    plt.close('all')
