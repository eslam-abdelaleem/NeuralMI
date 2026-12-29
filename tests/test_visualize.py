# tests/test_visualize.py
"""The figures: ``result.plot()``, ``Results.compare``, ``result.animate()`` and the functions of ``nmi.visualize``."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

import neural_mi as nmi
from tests.helpers import FAST, GAUSSIAN, KSG, noisy_copy, quietly, with_warnings

X, Y = noisy_copy(n=300)
W = np.random.default_rng(5).standard_normal((300, 1))
CORRECTED = dict(rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4, 5]), **GAUSSIAN)


@pytest.fixture(autouse=True)
def close_the_figures():
    yield
    plt.close('all')


def heights(ax):
    return [bar.get_height() for bar in ax.patches]


class TestTheFigureOfAResult:
    def test_the_training_of_a_network(self):
        r = quietly(nmi.mi, X, Y, n_repeats=2, **FAST)
        ax = r.plot(show=False)
        curves = [line.get_ydata() for line in ax.lines]
        for history in r.repeats['test_mi_history']:
            assert any(len(c) == len(history) and np.allclose(c, history, atol=1e-6) for c in curves)

    def test_an_estimate_without_a_network_is_a_bar(self):
        r = nmi.mi(X, Y, **KSG)
        assert heights(r.plot(show=False)) == pytest.approx([r.estimate])

    @pytest.mark.parametrize('lag', [0, 1])
    def test_one_swept_setting_is_a_curve(self, lag):
        """A lag that is a number is fixed."""
        r = nmi.mi(X, Y, lag=lag, sweep_grid={'n_neighbors': [3, 5, 7]}, **KSG)
        line = r.plot(show=False).lines[0]
        assert list(line.get_xdata()) == [3, 5, 7]
        np.testing.assert_allclose(line.get_ydata(), r.dataframe['estimate_mean'])

    def test_two_swept_settings_are_a_heatmap_and_three_are_bars(self):
        two = quietly(nmi.mi, X, Y, window_size=[1, 2], sweep_grid={'n_neighbors': [3, 5]}, **KSG)
        assert two.plot(show=False).collections
        with plt.rc_context({'figure.constrained_layout.use': True}):       # a style with a layout of its own
            assert two.plot(show=False).collections
        three = quietly(nmi.mi, X, Y, window_size=[1, 2], lag=[0, 1], sweep_grid={'n_neighbors': [3, 5]}, **KSG)
        assert len(heights(three.plot(show=False))) == 8
        assert len(heights(two.plot(kind='bar', show=False))) == 4

    def test_the_pairs_of_channels_are_a_matrix(self):
        r = nmi.mi(np.hstack([X, Y]), pairwise=True, **GAUSSIAN)
        texts = {text.get_text() for text in r.plot(show=False).texts}
        assert f"{r.dataframe['estimate_mean'].max():.2f}" in {text[:4] for text in texts}

    def test_the_correction_is_a_ladder_with_its_line(self):
        r = quietly(nmi.mi, X, Y, **CORRECTED)
        ax = r.plot(show=False)
        assert any(np.isclose(np.asarray(line.get_ydata(), dtype=float), r.repeats['estimate_raw'][0], atol=1e-6).any()
                   for line in ax.lines)

    @pytest.mark.parametrize('call, n_bars', [
        (lambda: nmi.conditional_mi(X, Y, given=W, **GAUSSIAN), 3),
        (lambda: nmi.interaction_information(X, Y, W, **GAUSSIAN), 4),
        (lambda: nmi.transfer_entropy(source=X, target=Y, history_window=1, both_directions=True, **GAUSSIAN), 2)],
        ids=['conditional', 'interaction', 'both directions'])
    def test_a_difference_is_drawn_beside_its_terms(self, call, n_bars):
        assert len(heights(quietly(call).plot(show=False))) == n_bars

    def test_the_two_measurements_are_curves(self):
        precision = quietly(nmi.coding_precision, X, Y, corruption_levels=[0, 1, 2], **FAST)
        dimensions = quietly(nmi.dimensionality, X, Y, embedding_dims=[1, 2], reference_dim=3, n_restarts=1, **FAST)
        for r in (precision, dimensions):
            assert r.plot(show=False).lines


class TestTheOptionsOfAFigure:
    def test_an_axis_of_the_caller_and_other_units(self):
        r, (_, ax) = nmi.mi(X, Y, **KSG), plt.subplots()
        assert r.plot(ax=ax, title='A title', units='nats', show=False) is ax and ax.get_title() == 'A title'
        assert heights(ax) == pytest.approx([r.estimate * np.log(2)])

    def test_an_unknown_option_is_refused(self):
        with pytest.raises(TypeError, match='figsize'):
            nmi.mi(X, Y, **KSG).plot(figsiz=(3, 3), show=False)
        grid = nmi.mi(X, Y, sweep_grid={'n_neighbors': [3, 5]}, **KSG)
        with pytest.raises(TypeError, match='labels'):
            nmi.Results.compare([grid, grid], lables=['a', 'b'], show=False)
        assert nmi.Results.compare([grid, grid], color='black', show=False).lines[0].get_color() == 'black'

    def test_one_configuration_of_a_grid(self):
        r = quietly(nmi.mi, X, Y, sweep_grid={'embedding_dim': [2, 4]}, **FAST)
        assert r.plot(config_id=1, show=False).lines


class TestSeveralResultsInOneFigure:
    def test_their_curves_have_their_labels(self):
        results = [quietly(nmi.mi, X, y, sweep_grid={'n_neighbors': [3, 5]}, **KSG) for y in (Y, W)]
        ax = nmi.Results.compare(results, labels=['a', 'b'], show=False)
        assert [text.get_text() for text in ax.get_legend().get_texts()] == ['a', 'b']

    def test_a_value_that_is_no_number_stands_over_its_own_text(self):
        results = [quietly(nmi.mi, X, Y, sweep_grid={'critic': names}, **FAST)
                   for names in (['hybrid', 'separable'], ['concat', 'separable'])]
        ax, warned = with_warnings(nmi.Results.compare, results, true_value='concat', show=False)
        texts = [tick.get_text() for tick in ax.get_xticklabels()]
        *curves, known = ax.lines
        for r, line in zip(results, curves, strict=True):
            assert [texts[int(at)] for at in line.get_xdata()] == sorted(r.dataframe['critic'])
        assert texts[int(known.get_xdata()[0])] == 'concat' and not warned

    @pytest.mark.parametrize('call', [lambda y: nmi.mi(X, y, **FAST), lambda y: nmi.mi(X, y, **CORRECTED)],
                             ids=['trainings', 'corrections'])
    def test_each_result_has_a_colour_of_its_own(self, call):
        results = [quietly(call, y) for y in (Y, W)]
        ax = nmi.Results.compare(results, labels=['a', 'b'], show=False)
        assert {'a', 'b'} <= {text.get_text() for text in ax.get_legend().get_texts()}
        assert len({line.get_color() for line in ax.lines}) >= 2

    def test_results_of_different_figures_are_refused(self):
        with pytest.raises(ValueError, match='same figure'):
            nmi.Results.compare([nmi.mi(X, Y, sweep_grid={'n_neighbors': [3, 5]}, **KSG),
                                 quietly(nmi.mi, X, Y, **CORRECTED)], show=False)


@pytest.mark.parametrize('method, n_components, labels', [
    ('pca', 2.0, np.arange(60.0)), ('none', 3, np.array(['left', 'right', 'up'] * 20)), ('tsne', 2, np.arange(60) % 3),
    ('auto', 2, None)], ids=['pca', 'three axes', 'tsne', 'the default'])
def test_the_embeddings_are_points(method, n_components, labels):
    z = np.random.default_rng(0).standard_normal((60, 4))
    ax = quietly(nmi.visualize.plot_embeddings, z, embedding_labels=labels, reduction_method=method,
                 n_components=n_components, show=False)
    assert sum(len(points.get_offsets()) for points in ax.collections) == 60
    if n_components == 3:
        assert {text.get_text() for text in ax.get_legend().get_texts()} == {'left', 'right', 'up'}


def test_the_animation_of_a_training_has_one_frame_for_each_epoch(tmp_path):
    output = nmi.Output(track_embeddings=True, track_embedding_spectrum=True, track_train_mi=True)
    r = quietly(nmi.mi, X, Y, output=output, **FAST)
    path = tmp_path / 'a new folder' / 'training.gif'
    r.animate(path=str(path), show=False, fps=np.int64(5))
    assert Image.open(path).n_frames == 3


def test_a_panel_without_its_recording_is_left_out_with_a_warning(tmp_path):
    r = quietly(nmi.mi, X, Y, **FAST)
    path = str(tmp_path / 'training.gif')
    _, texts = with_warnings(r.animate, panels=['mi', 'spectrum'], path=path, show=False)
    assert any('track_embedding_spectrum' in text for text in texts)


def test_the_style_of_a_publication():
    with matplotlib.rc_context():
        nmi.visualize.set_publication_style()
        assert matplotlib.rcParams['font.size'] == 16
