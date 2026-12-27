"""What the figures and ``best`` of a result refuse and how they write a missing value of a swept key."""
import inspect
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import neural_mi as nmi  # noqa: E402
from neural_mi.visualize import animate_training, plot_embeddings, plot_sweep_bar, plot_sweep_curve  # noqa: E402
from neural_mi.visualize import plot_sweep_heatmap  # noqa: E402

_rng = np.random.default_rng(0)
X = _rng.standard_normal((200, 2))
Y = X + _rng.standard_normal((200, 2))
W = _rng.standard_normal((200, 2))
NETWORK = dict(training=nmi.Training(max_epochs=2), seed=0, show_progress=False)
NO_NETWORK = dict(estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)
RIGOROUS = dict(rigorous=nmi.Rigorous(n_chunks=[1, 2]))


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close('all')


def _refusal(call, error=ValueError):
    with pytest.raises(error) as caught:
        call()
    return str(caught.value)


def _grid(grid):
    return nmi.mi(X, Y, sweep_grid=grid, **NETWORK)


@pytest.fixture(scope='module')
def two_keys():
    return _grid({'hidden_dim': [4, 8], 'embedding_dim': [2, 4]})


@pytest.fixture(scope='module')
def twice():
    return _grid({'hidden_dim': [4, 8, 4], 'embedding_dim': [2, 4]})


class TestAHeatmapHasOneCellForAPairOfValues:
    """The library refuses only what it cannot do, and the message of a refusal gives the reason."""

    MESSAGE = ("A heatmap has one cell for each pair of values of hidden_dim and embedding_dim, but 2 rows have "
               "hidden_dim=4 and embedding_dim=2. plot(kind='bar') and plot_sweep_bar() draw every row.")

    @pytest.mark.parametrize('kwargs', [{}, {'kind': 'heatmap'}])
    def test_a_value_written_twice_is_refused(self, twice, kwargs):
        assert _refusal(lambda: twice.plot(show=False, **kwargs)) == self.MESSAGE

    def test_the_public_function_refuses_it_too(self, twice):
        assert _refusal(lambda: plot_sweep_heatmap(twice.dataframe, 'hidden_dim', 'embedding_dim',
                                                   show=False)) == self.MESSAGE

    def test_bars_draw_every_row(self, twice):
        assert len(twice.plot(kind='bar', show=False).patches) == 6

    def test_one_row_for_each_pair_is_drawn(self, two_keys):
        assert len(two_keys.plot(show=False).texts) == 4


class TestALineNeedsOneSweptKey:
    """A line over one axis cannot show two swept keys. A key with one value needs no axis."""

    def test_two_keys(self, two_keys):
        assert _refusal(lambda: two_keys.plot(kind='line', show=False)) == (
            "kind='line' needs exactly 1 swept key with several values, found 2: ['hidden_dim', 'embedding_dim']. "
            "Use kind='heatmap' or kind='bar'.")

    def test_three_keys(self):
        result = _grid({'hidden_dim': [4, 8], 'embedding_dim': [2, 4], 'n_layers': [1, 2]})
        assert _refusal(lambda: result.plot(kind='line', show=False)) == (
            "kind='line' needs exactly 1 swept key with several values, found 3: ['hidden_dim', 'embedding_dim', "
            "'n_layers']. Use kind='bar'.")
        assert len(result.plot(show=False).patches) == 8

    @pytest.mark.parametrize('grid', [{'hidden_dim': [4, 8], 'embedding_dim': [2]},
                                      {'embedding_dim': [2], 'hidden_dim': [4, 8]}], ids=['second', 'first'])
    def test_a_key_with_one_value_needs_no_axis(self, grid):
        result = _grid(grid)
        for ax in (result.plot(kind='line', show=False), nmi.Results.compare([result, result], show=False)):
            assert list(ax.lines[0].get_xdata()) == [4, 8] and ax.get_xlabel() == 'Hidden Dim'

    @pytest.mark.parametrize('call', [
        lambda: _grid({'hidden_dim': [4, 8]}),
        lambda: nmi.mi(X, Y, lag=[0, 1], **NO_NETWORK),
        lambda: nmi.mi(X, Y, lag=[0, 1], **RIGOROUS, **NO_NETWORK),
    ], ids=['grid', 'lags', 'rigorous lags'])
    def test_one_key_draws_a_line(self, call):
        result = call()
        for kwargs in ({}, {'kind': 'line'}):
            assert len(result.plot(show=False, **kwargs).lines) == 1
            plt.close('all')

    def test_the_levels_of_a_corruption_draw(self):
        result = nmi.coding_precision(X, Y, corruption_levels=[0.5, 2.0], sweep_grid={'hidden_dim': [4, 8]},
                                      **NETWORK)
        assert result.plot(config_id=1, show=False).lines


class TestTheCurvesOfCompareShareOneAxis:
    """compare() overlays curves over the same swept key. A curve over another key would stand under a wrong name."""

    def test_two_keys(self):
        first, second = _grid({'hidden_dim': [4, 8]}), _grid({'embedding_dim': [2, 4]})
        assert _refusal(lambda: nmi.Results.compare([first, second], labels=['a', 'b'], show=False)) == (
            "compare() overlays curves over the same swept key. The key of result 'a' (index 0) is hidden_dim. The key "
            "of result 'b' (index 1) is embedding_dim. Call result.plot() on each result.")

    def test_a_refused_call_draws_nothing_into_the_axes_of_the_caller(self, two_keys):
        first, (_, ax) = _grid({'hidden_dim': [4, 8]}), plt.subplots()
        _refusal(lambda: nmi.Results.compare([first, two_keys], ax=ax, show=False))
        assert not ax.lines and plt.get_fignums() == [ax.figure.number]


class TestACallThatStopsLeavesNoFigureOpen:
    """plot() and compare() close the figure that they made, as animate() makes none before its refusals."""

    @pytest.mark.parametrize('call', [
        lambda result: result.plot(kind='pie', show=False),
        lambda result: result.plot(kind='line', show=False),
        lambda result: result.plot(config_id=9, show=False),
        lambda result: nmi.Results.compare([result, result], show=False),
    ], ids=['kind', 'line', 'config_id', 'compare'])
    def test_a_refusal(self, two_keys, call):
        _refusal(lambda: call(two_keys))
        assert not plt.get_fignums()

    def test_a_figure_that_makes_its_own_axes(self):
        pairs = nmi.mi(X, pairwise=True, **NO_NETWORK)
        _refusal(lambda: pairs.plot(show=False, no_such_keyword=1), AttributeError)
        assert not plt.get_fignums()

    def test_the_figure_of_the_caller_stays(self, two_keys):
        _, ax = plt.subplots()
        _refusal(lambda: two_keys.plot(ax=ax, kind='pie', show=False))
        assert plt.get_fignums() == [ax.figure.number]


class TestAChoiceOfAFigureHasTheOneFormOfAWrongValue:
    """A value that a setting does not take gets the message of places.wrong_value."""

    def test_kind(self, two_keys):
        assert _refusal(lambda: two_keys.plot(kind='Heatmap', show=False)) == (
            "plot(kind=...) must be one of 'line', 'heatmap' or 'bar'. It is 'Heatmap'. Did you mean 'heatmap'?")

    def test_the_reduction_of_embeddings(self):
        assert _refusal(lambda: plot_embeddings(X, reduction_method='pac', show=False)) == (
            "plot_embeddings(reduction_method=...) must be one of 'auto', 'none', 'pca', 'tsne' or 'umap'. It is "
            "'pac'.")
        assert _refusal(lambda: plot_embeddings(X, n_components=4, show=False)) == (
            "plot_embeddings(n_components=...) must be 2 or 3. It is 4.")

    def test_the_reduction_of_an_animation(self):
        result = nmi.mi(X, Y, **NETWORK)
        assert _refusal(lambda: animate_training(result, reduction_method='pac', show=False)) == (
            "animate(reduction_method=...) must be one of 'pca', 'umap' or 'none'. It is 'pac'.")

    @pytest.mark.parametrize('reduction_method', ['auto', 'none', 'pca'])
    def test_a_reduction_that_exists_draws(self, reduction_method):
        assert plot_embeddings(X, reduction_method=reduction_method, show=False).collections


class TestBestGivesTheReasonOfItsResult:
    """The message of a refusal gives the reason."""

    START = "best ranks the configurations by their held-out MI. "
    NO_NETWORK = START + "This result has none. An estimator without a network holds out no rows."
    LADDER = START + "This result has none. The gamma ladder reports a fit."

    def test_coding_precision(self):
        result = nmi.coding_precision(X, Y, corruption_levels=[0.5, 2.0], **NETWORK)
        assert _refusal(lambda: result.best) == self.START + (
            "This result has none. coding_precision() measures how the MI of a trained network falls as its inputs "
            "are corrupted. It records no held-out MI.")

    def test_no_network_gave_a_value(self):
        result = nmi.mi(X, Y, training=nmi.Training(max_epochs=2, learning_rate=1e30), seed=0, show_progress=False)
        assert _refusal(lambda: result.best) == self.START + (
            "This result has none. No network of this result gave a held-out MI.")

    def test_a_difference_without_a_network(self):
        result = nmi.conditional_mi(X, Y, given=W, **NO_NETWORK)
        assert _refusal(lambda: result.best) == self.NO_NETWORK

    def test_a_difference_of_the_rigorous_correction(self):
        result = nmi.conditional_mi(X, Y, given=W, **RIGOROUS, **NETWORK)
        assert _refusal(lambda: result.best) == self.LADDER

    def test_an_estimate_without_a_network(self):
        assert _refusal(lambda: nmi.mi(X, Y, **NO_NETWORK).best) == self.NO_NETWORK

    def test_an_estimate_of_the_rigorous_correction(self):
        assert _refusal(lambda: nmi.mi(X, Y, **RIGOROUS, **NETWORK).best) == self.LADDER

    def test_both_reasons(self):
        result = nmi.mi(X, Y, **RIGOROUS, **NO_NETWORK)
        assert _refusal(lambda: result.best) == self.NO_NETWORK + " The gamma ladder reports a fit."

    def test_a_difference_of_networks(self):
        result = nmi.conditional_mi(X, Y, given=W, **NETWORK)
        assert _refusal(lambda: result.best).startswith(self.START + "A difference quantity has a held-out MI")


# A missing value of a swept key, stored as None and stored as NaN.
MISSING = {'objects with None': pd.Series([None, 'layer'], dtype=object),
           'strings with NaN': pd.Series(['layer', 'layer'], dtype=object).where([False, True], np.nan)}


@pytest.mark.parametrize('column', list(MISSING.values()), ids=list(MISSING))
class TestAMissingValueOfASweptKeyReadsNone:
    """A text of a figure or of a summary writes a value as the grid writes it, under every version of pandas."""

    def _frame(self, column):
        return pd.DataFrame({'norm_layer': column, 'hidden_dim': [4, 4], 'estimate_mean': [0.1, 0.2],
                             'estimate_std': [0.0, 0.0]})

    def test_curve(self, column):
        ax = plot_sweep_curve(self._frame(column), 'norm_layer', show=False)
        assert [t.get_text() for t in ax.get_xticklabels()] == ['layer', 'None']

    def test_heatmap(self, column):
        ax = plot_sweep_heatmap(self._frame(column), 'norm_layer', 'hidden_dim', show=False)
        assert [t.get_text() for t in ax.get_xticklabels()] == ['layer', 'None']

    def test_bars(self, column):
        ax = plot_sweep_bar(self._frame(column), ['norm_layer'], show=False)
        assert [t.get_text() for t in ax.get_xticklabels()] == ['norm_layer=layer', 'norm_layer=None']


def test_the_summary_names_a_missing_value_none(capsys):
    result = _grid({'norm_layer': [None, 'layer']})
    result.settings['band_within_se'] = 1e9
    result.summary()
    printed = capsys.readouterr().out
    assert 'norm_layer=None' in printed and 'norm_layer=nan' not in printed


@pytest.mark.parametrize('grid, key, texts', [
    ({'critic': ['hybrid'], 'n_layers_head': [None, 2]}, 'n_layers_head', ['2', 'None']),
    ({'critic': ['hybrid'], 'use_bias': [None, True, False]}, 'use_bias', ['False', 'True', 'None']),
], ids=['a number', 'True and False'])
def test_the_values_beside_none_read_as_the_grid_writes_them(grid, key, texts, capsys):
    """A None in the list of a key changes no other value: 2 does not become 2.0 and True does not become 1.0."""
    result = _grid(grid)
    for ax in (result.plot(kind='line', show=False), nmi.Results.compare([result, result], show=False),
               result.plot(kind='heatmap', show=False)):
        labels = ax.get_yticklabels() if ax.get_ylabel() == key.replace('_', ' ').title() else ax.get_xticklabels()
        assert [t.get_text() for t in labels] == texts
    bars = result.plot(kind='bar', show=False)
    assert [t.get_text() for t in bars.get_xticklabels()] == [f'critic=hybrid, {key}={text}' for text in texts]
    result.settings['band_within_se'] = 1e9
    result.summary()
    printed = capsys.readouterr().out
    assert all(f'{key}={text} (' in printed for text in texts)


def test_the_summary_of_a_precision_says_that_no_level_was_found(capsys):
    """summary() writes "(none)" for a coding precision that does not exist, as it does for an estimate."""
    result = nmi.coding_precision(X, Y, corruption_levels=[1e-3], **NETWORK)
    assert result.get('coding_precision') is None
    result.summary()
    assert 'Coding precision τ: (none)\n' in capsys.readouterr().out


class TestTheFunctionsOfVisualizeAsThePageSaysThem:
    """reference/USING.md says which functions of neural_mi.visualize take ``ax`` and ``show``."""

    @pytest.mark.parametrize('name', [n for n in nmi.visualize.__all__ if n.startswith('plot_')])
    def test_a_plot_function_takes_ax_and_show(self, name):
        assert {'ax', 'show'} <= set(inspect.signature(getattr(nmi.visualize, name)).parameters)

    def test_the_page_names_every_function(self):
        page = (Path(__file__).parent.parent / 'reference' / 'USING.md').read_text(encoding='utf-8')
        assert all(f'\n| `{name}(' in page for name in nmi.visualize.__all__)

    def test_the_other_two(self):
        arguments = inspect.signature(nmi.visualize.animate_training).parameters
        assert 'show' in arguments and 'ax' not in arguments
        assert not inspect.signature(nmi.visualize.set_publication_style).parameters
