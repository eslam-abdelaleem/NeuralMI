# tests/test_pairwise.py
"""Tests for the MI matrix of the pairs of channels (``pairwise=True``)."""
import numpy as np
import pytest
import pandas as pd
import torch
import neural_mi as nmi
from neural_mi import Model, Training

# Minimal model/training configs
_MODEL = Model(embedding_dim=4, hidden_dim=16, n_layers=1)
_TRAINING = Training(max_epochs=3, learning_rate=1e-3, batch_size=64, patience=2)

N = 300   # samples
N_CH = 4  # channels


class TestPairwiseMI:
    """Tests for pairwise=."""

    def test_pairwise_self_returns_upper_triangle(self):
        """x_data only → upper triangle of (n_ch x n_ch) matrix = C(n_ch, 2) pairs."""
        x = torch.from_numpy(np.random.randn(N, N_CH).astype(np.float32))
        results = nmi.mi(x, pairwise=True, model=_MODEL, training=_TRAINING, n_workers=1)
        expected_pairs = N_CH * (N_CH - 1) // 2  # C(4, 2) = 6
        assert results.dataframe is not None
        assert isinstance(results.dataframe, pd.DataFrame)
        assert len(results.dataframe) == expected_pairs

    def test_pairwise_self_dataframe_columns(self):
        """Pairwise DataFrame must have channel_x, channel_y, estimate_mean, and estimate_std columns."""
        x = torch.from_numpy(np.random.randn(N, N_CH).astype(np.float32))
        results = nmi.mi(x, pairwise=True, model=_MODEL, training=_TRAINING, n_workers=1)
        for col in ('channel_x', 'channel_y', 'estimate_mean', 'estimate_std'):
            assert col in results.dataframe.columns, f"Missing column: {col}"

    def test_pairwise_cross_returns_full_matrix(self):
        """With x_data and y_data → (n_ch_x × n_ch_y) pairs."""
        N_CHX, N_CHY = 3, 2
        x = torch.from_numpy(np.random.randn(N, N_CHX).astype(np.float32))
        y = torch.from_numpy(np.random.randn(N, N_CHY).astype(np.float32))
        results = nmi.mi(x, y, pairwise=True, model=_MODEL, training=_TRAINING, n_workers=1)
        assert len(results.dataframe) == N_CHX * N_CHY

    def test_pairwise_all_estimates_finite(self):
        """Every MI mean in the pairwise matrix should be finite."""
        x = torch.from_numpy(np.random.randn(N, 3).astype(np.float32))
        results = nmi.mi(x, pairwise=True, model=_MODEL, training=_TRAINING, n_workers=1)
        assert np.all(np.isfinite(results.dataframe['estimate_mean'].values))
        # One run per pair: there is no spread to report, so estimate_std is NaN.
        assert results.dataframe['estimate_std'].isna().all()
        assert (results.dataframe['n_repeats'] == 1).all()

    def test_a_result_of_the_pairs_draws_their_matrix(self):
        """A pairwise result draws the matrix of its pairs."""
        x = torch.from_numpy(np.random.randn(N, 2).astype(np.float32))
        results = nmi.mi(x, pairwise=True, model=_MODEL, training=_TRAINING, n_workers=1)
        assert results.view['figure'] == 'matrix'

    def test_pairwise_deferred_windowing_preserves_channel_identity(self):
        """Under use_random_window_offset each pair windows its own raw per-channel
        slices, not a pre-windowed array. A slicing bug in that path could silently swap or misalign
        channels; a real, channel-selective correlation structure would catch
        it, unlike the finite-value-only checks above."""
        np.random.seed(0)
        torch.manual_seed(0)
        T = 4000
        shared = np.random.randn(T, 1).astype('float32')
        ch0 = shared + 0.05 * np.random.randn(T, 1).astype('float32')
        ch1 = shared + 0.05 * np.random.randn(T, 1).astype('float32')
        ch2 = np.random.randn(T, 1).astype('float32')  # independent of ch0/ch1
        x = np.concatenate([ch0, ch1, ch2], axis=1)

        training = Training(max_epochs=15, patience=5, batch_size=64, learning_rate=1e-3)
        results = nmi.mi(nmi.Continuous(x), pairwise=True, window_size=10, step_size=10, model=_MODEL, training=training, n_workers=1, show_progress=False, seed=0)

        df = results.dataframe.set_index(['channel_x', 'channel_y'])
        mi_01 = df.loc[(0, 1), 'estimate_mean']
        mi_02 = df.loc[(0, 2), 'estimate_mean']
        mi_12 = df.loc[(1, 2), 'estimate_mean']
        assert mi_01 > mi_02 and mi_01 > mi_12, (
            f"Correlated pair (0,1)={mi_01} should exceed independent pairs "
            f"(0,2)={mi_02}, (1,2)={mi_12} -- a channel-slicing bug in the "
            f"deferred windowing path would break this."
        )


class TestEmbeddingsAreKeptPerPair:
    """Every channel pair is its own network, so a pairwise repeat is one pair
    and one run, and that is what its embeddings are kept under."""

    @staticmethod
    def _x():
        rng = np.random.default_rng(0)
        latent = rng.standard_normal((N, 2))
        return (latent @ rng.standard_normal((2, N_CH))
                + 0.3 * rng.standard_normal((N, N_CH))).astype(np.float32)

    def test_embeddings_are_kept_per_pair_and_run(self):
        from neural_mi import Output
        result = nmi.mi(self._x(), pairwise=True, model=_MODEL, training=_TRAINING,
                        output=Output(return_embeddings=True), n_workers=1, show_progress=False)
        embeddings = result.details[0]['embeddings']
        pairs = [(i, j) for i in range(N_CH) for j in range(i + 1, N_CH)]
        assert sorted(embeddings) == sorted((i, j, 0) for i, j in pairs)
        for entry in embeddings.values():
            assert entry['embeddings_x'].shape[0] > 0
        # The matrix itself is unaffected.
        assert result.get('estimate_matrix').shape == (N_CH, N_CH)

    def test_no_embeddings_are_kept_unless_asked_for(self):
        result = nmi.mi(self._x(), pairwise=True, model=_MODEL, training=_TRAINING, n_workers=1,
                        show_progress=False)
        assert 'embeddings' not in result.details[0]


class TestPairsOfAQuantityWithADirection:
    """transfer_entropy with pairwise estimates each pair once, from its first channel to its second, and mirrors
    nothing. both_directions=True adds the other order of each pair. The rows of a pair are built from its own two
    channels, and the result names them channel_source and channel_target."""

    FAST = dict(model=Model(embedding_dim=8, hidden_dim=32), training=Training(max_epochs=10, batch_size=128),
                seed=0, show_progress=False, verbose=False)

    @staticmethod
    def _x():
        # Channel 0 drives channel 1, and channel 2 drives channel 0, each one step later.
        rng = np.random.default_rng(0)
        n = 1200
        x = rng.standard_normal((n, 4)).astype(np.float32)
        x[:, 0] = 0.9 * np.roll(x[:, 2], 1) + 0.3 * rng.standard_normal(n)
        x[:, 1] = 0.9 * np.roll(x[:, 0], 1) + 0.3 * rng.standard_normal(n)
        return x

    def test_true_estimates_each_pair_from_the_smaller_index_to_the_larger(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = nmi.transfer_entropy(self._x()[:, :3], history_window=2, pairwise=True, **self.FAST)
        assert r.dataframe[['channel_source', 'channel_target']].values.tolist() == [[0, 1], [0, 2], [1, 2]]
        matrix = r.get('estimate_matrix')
        assert np.all(matrix[np.tril_indices(3)] == 0)
        assert matrix[0, 1] > 0.1

    def test_both_directions_fills_the_other_half_and_gives_the_index_of_each_pair(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = nmi.transfer_entropy(self._x()[:, :3], history_window=2, pairwise=True, both_directions=True,
                                     **self.FAST)
        matrix = r.get('estimate_matrix')
        for _, row in r.dataframe.iterrows():
            i, j = int(row['channel_source']), int(row['channel_target'])
            assert matrix[i, j] == pytest.approx(row['estimate_mean'])
            assert matrix[j, i] == pytest.approx(row['estimate_reverse_mean'])
        assert r.dataframe['directionality_index_mean'].notna().all()
        assert matrix[2, 0] > 0.1

    def test_a_listed_pair_is_the_call_with_its_two_channels(self):
        import warnings
        x = self._x()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pair = nmi.transfer_entropy(x, history_window=2, pairwise=[(3, 0)], **self.FAST)
            alone = nmi.transfer_entropy(source=x[:, [3]], target=x[:, [0]], history_window=2, **self.FAST)
        assert pair.dataframe[['channel_source', 'channel_target']].values.tolist() == [[3, 0]]
        assert pair.repeats['estimate_raw'].tolist() == pytest.approx(alone.repeats['estimate_raw'].tolist(), rel=1e-9)

    def test_a_recording_together_with_source_is_refused(self):
        x = self._x()
        with pytest.raises(TypeError, match=r"transfer_entropy\(\) takes two signals as `source` and `target`, or "
                                            r"one recording alone with pairwise\. It got both forms\."):
            nmi.transfer_entropy(x, source=x, history_window=2, pairwise=True)


def test_a_lag_together_with_pairs():
    """Every lag of a list runs every pair, and the result names the lag and the two channels of each row. A lag
    other than 0 makes the two orders of a pair of one recording differ, so each order is a row. At the lag 0 each
    pair is one row, as in a call without a lag."""
    import warnings
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 3)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = nmi.mi(x, pairwise=True, lag=[0, 1], model=Model(embedding_dim=4, hidden_dim=8),
                   training=Training(max_epochs=1, batch_size=64), seed=0, show_progress=False, verbose=False)
    orders = [[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]]
    assert r.dataframe[['lag', 'channel_x', 'channel_y']].values.tolist() == (
        [[0, i, j] for i, j in ([0, 1], [0, 2], [1, 2])] + [[1, i, j] for i, j in orders])


@pytest.mark.parametrize('function', ['mi', 'transfer_entropy'])
def test_a_lag_moves_the_first_channel_of_each_pair_of_one_recording_against_the_second(function):
    """A pair of one recording at a lag is the call on its two channels at that lag, as a pair of two signals is.
    Channel 0 drives channel 1 one sample later. The pair (0, 1) of mi reads the dependence at lag 1, and the pair
    of transfer entropy at lag 0, because the past of its source holds the sample before."""
    import warnings
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3000, 3))
    x[1:, 1] += 2.0 * x[:-1, 0]
    common = dict(estimator=nmi.Estimator('gaussian'), seed=0, show_progress=False)
    if function == 'transfer_entropy':
        keys, extra = ['channel_source', 'channel_target'], {'history_window': 2}
        single = lambda i, j, lag: nmi.transfer_entropy(source=x[:, [i]], target=x[:, [j]], lag=lag, **extra,
                                                        **common).estimate
    else:
        keys, extra = ['channel_x', 'channel_y'], {}
        single = lambda i, j, lag: nmi.mi(x[:, [i]], x[:, [j]], lag=lag, **common).estimate
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = getattr(nmi, function)(x, pairwise=True, lag=[0, 1], **extra, **common)
        rows = r.dataframe[['lag'] + keys + ['estimate_mean']].values.tolist()
        for lag, i, j, value in rows:
            assert value == pytest.approx(single(int(i), int(j), int(lag)), abs=1e-9)
    by_pair = {(int(lag), int(i), int(j)): value for lag, i, j, value in rows}
    strong = 1 if function == 'mi' else 0
    assert by_pair[(strong, 0, 1)] > 1.0 and by_pair[(1 - strong, 0, 1)] < 0.05


# 1500 samples at 5 per second, a spike train of the same 300 seconds and rows with and without a window.
_VALUES, _NOISE = np.random.default_rng(0).normal(size=(2, 1500, 2))
_TRAIN = np.sort(np.random.default_rng(1).uniform(0, 300, 600))
_ROWS = np.random.default_rng(2).normal(size=(200, 2, 4))
_FORMS = {
    'samples and spike times': (lambda c: nmi.Continuous(_VALUES[:, c], sample_rate=5.0),
                                lambda c: nmi.Spikes([_TRAIN])),
    'spike times and samples': (lambda c: nmi.Spikes([_TRAIN]),
                                lambda c: nmi.Continuous(_VALUES[:, c], sample_rate=5.0)),
    'labels and spikes in bins': (lambda c: nmi.Categorical((_NOISE[:, c] > 0).astype(int), sample_rate=5.0),
                                  lambda c: nmi.Spikes([_TRAIN], bin_size=0.2)),
    'rows of windows and rows': (lambda c: _ROWS[:, c], lambda c: _ROWS[:, [0], 0]),
    'rows and rows of windows': (lambda c: _ROWS[:, [0], 0], lambda c: _ROWS[:, c]),
}


@pytest.mark.parametrize('moves', [True, False], ids=['windows that move', 'windows that stay'])
@pytest.mark.parametrize('forms', _FORMS)
def test_the_two_signals_of_the_pairs_can_have_different_forms(forms, moves):
    """One signal has two channels and the other one has a single channel. Each pair is the call of its two channels."""
    x, y = _FORMS[forms]
    settings = dict(estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)
    if 'rows' not in forms:
        settings.update(window_size=0.8, training=Training(use_random_window_offset=moves))
    pairs = nmi.mi(x([0, 1]), y([0, 1]), pairwise=True, **settings).dataframe
    of_x = 'channel_x' if pairs['channel_x'].nunique() == 2 else 'channel_y'
    assert sorted(pairs[of_x]) == [0, 1]
    for channel, estimate in zip(pairs[of_x], pairs['estimate_mean']):
        assert estimate == pytest.approx(nmi.mi(x([channel]), y([channel]), **settings).estimate, abs=1e-12)


@pytest.mark.parametrize('images', ['x', 'y'])
def test_an_image_has_no_pairs_of_channels(images):
    signals = {'x': _ROWS[..., 0], 'y': _ROWS[..., 0], images: np.zeros((200, 2, 4, 4))}
    with pytest.raises(ValueError, match=f'pairwise=True needs the signal `{images}` as an array of shape'):
        nmi.mi(**signals, pairwise=True, estimator=nmi.Estimator('ksg'), show_progress=False)


def test_one_signal_without_pairwise_is_refused():
    with pytest.raises(TypeError, match=r"mi\(\) needs a second signal `y`\. With one signal, pairwise=True "
                                        r"estimates every pair of its channels\."):
        nmi.mi(np.zeros((50, 3)))


class TestTheMatrixHoldsTheValuesOfTheDataframe:
    """``details[config_id]['estimate_matrix']`` arranges the values of the dataframe as a matrix. The mean over the
    repeats has one home, so a pair with a repeat that is reported as 0 has one value in both places."""

    @staticmethod
    def _entries(result, reverse=False):
        """The entry of the matrix and the value of the dataframe of each pair."""
        matrix, table = np.asarray(result.details[0]['estimate_matrix']), result.dataframe
        first, second = [c for c in table.columns if c.startswith('channel_')][:2]
        column = 'estimate_reverse_mean' if reverse else 'estimate_mean'
        return [(matrix[int(j), int(i)] if reverse else matrix[int(i), int(j)], value)
                for i, j, value in zip(table[first], table[second], table[column])]

    def test_mi_with_a_repeat_reported_as_0(self):
        x = np.random.default_rng(6).standard_normal((600, 3))
        result = nmi.mi(x, pairwise=True, n_repeats=3, training=Training(max_epochs=6, patience=6), seed=0,
                        show_progress=False, verbose=False)
        assert (result.repeats['estimate'] == 0).any()
        for entry, value in self._entries(result):
            assert entry == pytest.approx(value, abs=1e-12)

    def test_transfer_entropy_in_both_directions_with_a_repeat_reported_as_0(self):
        x = np.random.default_rng(6).standard_normal((600, 3))
        result = nmi.transfer_entropy(x, history_window=1, pairwise=True, both_directions=True, n_repeats=3,
                                      training=Training(max_epochs=6, patience=6), seed=0, show_progress=False,
                                      verbose=False)
        assert (result.repeats['estimate'] == 0).any()
        for entry, value in self._entries(result) + self._entries(result, reverse=True):
            assert entry == pytest.approx(value, abs=1e-12)


def test_the_cell_of_a_reverse_direction_shows_the_error_of_its_fit():
    """A rigorous transfer entropy in both directions has the half-width of the fit of each direction, and the
    matrix writes each under its cell."""
    import matplotlib
    matplotlib.use('Agg')
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1500, 2))
    x[1:, 1] += 0.8 * x[:-1, 0]
    result = nmi.transfer_entropy(x, history_window=2, pairwise=True, both_directions=True,
                                  rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), estimator=nmi.Estimator('ksg'),
                                  show_progress=False, seed=0)
    assert np.isfinite(result.dataframe['estimate_reverse_error']).all()
    ax = result.plot(show=False)
    ax = ax[0] if isinstance(ax, (list, tuple)) else ax
    assert sum('±' in text.get_text() for text in ax.texts) == 2


X_AND_Y = np.random.default_rng(0).standard_normal((400, 6)) + np.random.default_rng(1).standard_normal((400, 1))
_X, _Y, _W = X_AND_Y[:, :3], X_AND_Y[:, 3:5], X_AND_Y[:, 5:]
_FIT = dict(rigorous=nmi.Rigorous(n_chunks=range(1, 4), min_fit_points=2))
_OF_ONE = [(i, j) for i in range(3) for j in range(3) if i != j]
# Calls of pairs and the cells of the matrix of each configuration that have an estimate.
_CELLS = {
    'two signals': (lambda **s: nmi.mi(_X, _Y, pairwise=True, **s), [[(i, j) for i in range(3) for j in range(2)]]),
    'two signals, a list': (lambda **s: nmi.mi(_X, _Y, pairwise=[(0, 0), (2, 1)], **s), [[(0, 0), (2, 1)]]),
    'two signals, a list and two lags': (lambda **s: nmi.mi(_X, _Y, pairwise=[(0, 1)], lag=[0, 2], **s),
                                         [[(0, 1)], [(0, 1)]]),
    'two signals, a list with a fit': (lambda **s: nmi.mi(_X, _Y, pairwise=[(1, 0)], **_FIT, **s), [[(1, 0)]]),
    'one signal': (lambda **s: nmi.mi(_X, pairwise=True, **s), [_OF_ONE]),
    'one signal, a list': (lambda **s: nmi.mi(_X, pairwise=[(0, 1)], **s), [[(0, 1), (1, 0)]]),
    'one signal, a list with the larger channel first': (lambda **s: nmi.mi(_X, pairwise=[(2, 0)], **s),
                                                         [[(0, 2), (2, 0)]]),
    'one signal, a list with a fit': (lambda **s: nmi.mi(_X, pairwise=[(0, 1)], **_FIT, **s), [[(0, 1), (1, 0)]]),
    'one signal and a third, a list': (lambda **s: nmi.conditional_mi(_X, given=_W, pairwise=[(1, 2)], **s),
                                       [[(1, 2), (2, 1)]]),
    'a lag': (lambda **s: nmi.mi(_X, pairwise=True, lag=2, **s), [_OF_ONE]),
    'a lag and a list': (lambda **s: nmi.mi(_X, pairwise=[(0, 1)], lag=-2, **s), [[(0, 1)]]),
    'two lags and a list': (lambda **s: nmi.mi(_X, pairwise=[(0, 1)], lag=[0, 2], **s), [[(0, 1), (1, 0)], [(0, 1)]]),
    'one direction': (lambda **s: nmi.transfer_entropy(_X, history_window=2, pairwise=True, **s),
                      [[(0, 1), (0, 2), (1, 2)]]),
    'one direction, a list': (lambda **s: nmi.transfer_entropy(_X, history_window=2, pairwise=[(2, 0)], **s),
                              [[(2, 0)]]),
    'one direction, a list with a fit': (lambda **s: nmi.transfer_entropy(_X, history_window=2, pairwise=[(0, 1)],
                                                                          **_FIT, **s), [[(0, 1)]]),
    'both directions': (lambda **s: nmi.transfer_entropy(_X, history_window=2, pairwise=True, both_directions=True,
                                                         **s), [_OF_ONE]),
    'both directions, a list and two lags': (lambda **s: nmi.transfer_entropy(
        _X, history_window=2, pairwise=[(2, 0)], both_directions=True, lag=[0, 1], **s), [[(0, 2), (2, 0)]] * 2),
    'both directions of two signals, a list': (lambda **s: nmi.transfer_entropy(
        source=_X, target=_Y, history_window=2, pairwise=[(0, 1)], both_directions=True, **s), [[(0, 1)]]),
}


def _cells_of_the_figure(result, config_id=0):
    """The numbers that the figure of the matrix writes, by (row, column)."""
    import matplotlib
    matplotlib.use('Agg')
    ax = result.plot(show=False, config_id=config_id, fmt='.4f')
    written = {(int(text.get_position()[1]), int(text.get_position()[0])): text.get_text().split('\n')[0]
               for text in ax.texts}
    matplotlib.pyplot.close(ax.figure)
    return written


class TestTheFigureAndTheSummaryShowTheEstimates:
    """The matrix has 0 in a cell without an estimate: the pairs that a list leaves out, the diagonal of one signal and
    the half that a transfer entropy in one direction does not estimate. The figure leaves such a cell empty, and
    the range of the summary covers the estimates. A cell with an estimate of 0 is written and counts."""

    @staticmethod
    def _check(result, cells_of_each, capsys):
        result.summary()
        lines = [line for line in capsys.readouterr().out.splitlines() if 'MI matrix' in line]
        for config_id, (cells, line) in enumerate(zip(cells_of_each, lines, strict=True)):
            matrix = result.details[config_id]['estimate_matrix']
            assert _cells_of_the_figure(result, config_id) == {cell: f'{matrix[cell]:.4f}' for cell in sorted(cells)}
            values = [matrix[cell] for cell in cells]
            assert f'range {min(values):.4f} to {max(values):.4f} bits' in line

    @pytest.mark.parametrize('which', list(_CELLS))
    def test_the_cells_of_a_call(self, which, capsys):
        call, cells_of_each = _CELLS[which]
        result = call(estimator=nmi.Estimator('gaussian'), seed=0, show_progress=False, verbose=False)
        self._check(result, cells_of_each, capsys)
        for config_id, cells in enumerate(cells_of_each):
            matrix = result.details[config_id]['estimate_matrix']
            assert all(matrix[cell] == 0 for cell in np.ndindex(matrix.shape) if cell not in cells)

    def test_an_estimate_of_0_is_an_estimate(self, capsys):
        """The KSG estimator gives values below 0 for channels that do not depend on each other. The library reports
        them as 0."""
        x = np.random.default_rng(3).standard_normal((400, 3))
        result = nmi.transfer_entropy(x, history_window=2, pairwise=True, estimator=nmi.Estimator('ksg'), seed=0,
                                      show_progress=False, verbose=False)
        assert (result.dataframe['estimate_mean'] == 0).any()
        self._check(result, [[(0, 1), (0, 2), (1, 2)]], capsys)

    def test_a_pair_whose_network_fails_to_train_has_no_estimate(self, monkeypatch, capsys):
        """A pair of two repeats keeps the value of the repeat that trained. The cells of a pair without such a repeat
        are NaN."""
        import warnings
        import neural_mi.analysis.runner as runner
        from neural_mi.exceptions import TrainingError
        from neural_mi.training.trainer import Trainer
        real_task, real_train, failing = runner.run_training_task, Trainer.train, []

        def task(t):
            pair = (t.labels['channel_x'], t.labels['channel_y'])
            failing[:] = [pair == (0, 1) or (pair == (0, 2) and t.repeat_id == 1)]
            return real_task(t)

        def train(self, dataset, settings):
            if failing[0]:
                raise TrainingError("Training aborted: the test stops this network.")
            return real_train(self, dataset, settings)

        monkeypatch.setattr(runner, 'run_training_task', task)
        monkeypatch.setattr(Trainer, 'train', train)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.mi(_X, pairwise=[(0, 1), (0, 2)], n_repeats=2, model=_MODEL, training=_TRAINING, seed=0,
                            n_workers=1, show_progress=False, verbose=False)
        assert np.isnan(result.details[0]['estimate_matrix'][[0, 1], [1, 0]]).all()
        assert result.dataframe['n_failed_repeats'].tolist() == [2, 1]
        self._check(result, [[(0, 2), (2, 0)]], capsys)
