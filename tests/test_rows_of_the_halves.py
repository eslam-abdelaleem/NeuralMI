# tests/test_rows_of_the_halves.py
"""The windows that the two halves of ``dimensionality(x)`` read. The halves are channels of the rows of the whole
recording, so every fit reads the same rows and the choices that the library fits to the recording (its categories, its
spike slots and its bursty neurons) are those of the whole recording. The rule is the same whether the windows move at
each epoch or stay (``Training(use_random_window_offset=...)``). The lagged split counts samples in both cases."""
import warnings

import numpy as np
import pytest

import neural_mi as nmi
from tests.plan_factory import halves_of

SMALL = dict(model=nmi.Model(hidden_dim=8, n_layers=1, embedding_dim=2), device='cpu')
BOTH = pytest.mark.parametrize('moves', [True, False], ids=['windows that move', 'windows that stay'])
COUNTS = ['n_windows_built', 'n_windows_retained', 'retained_window_fraction', 'train_eval_rows', 'test_eval_rows']

# 600 samples of three channels, the same samples with noise, and time stamps with a pause for them.
VALUES = np.random.default_rng(0).normal(size=(600, 3))
NOISY = VALUES + np.random.default_rng(1).normal(size=(600, 3))
STAMPS = np.concatenate([np.arange(0.0, 300.0), np.arange(340.0, 640.0)])
# The channels of the labels have 2, 5 and 3 categories.
LABELS = np.stack([np.random.default_rng(k).integers(0, n, 600) for k, n in enumerate((2, 5, 3))], axis=1)


def _trains(rates, seed, length=120.0):
    """Spike trains of ``rates`` spikes per second. Each is silent in windows of its own."""
    rng = np.random.default_rng(seed)
    return [np.sort(rng.uniform(0, length, rng.poisson(rate * length))) for rate in rates]


SLOW, FAST = _trains((1.0, 4.0, 2.0), 0), _trains((3.0, 1.5, 5.0), 1)
# The second neuron of this recording fires 200 spikes within 0.2 seconds.
BURSTY = [SLOW[1], np.sort(np.concatenate([SLOW[0], 50.0 + 0.2 * np.random.default_rng(2).random(200)])), *FAST[::2]]


def _quietly(function, *signals, moves=True, **settings):
    """The result of a call without its warnings. ``moves`` says whether its windows move at each epoch."""
    training = nmi.Training(max_epochs=2, batch_size=32, use_random_window_offset=moves)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*signals, **{'seed': 0, 'show_progress': False, 'training': training, **settings})


def _assert_equal(one, other, columns):
    for column in columns:
        assert one[column].tolist() == pytest.approx(other[column].tolist(), rel=1e-9), column


# ---------------------------------------------------------------------------
# The halves of dimensionality(x)
# ---------------------------------------------------------------------------

FITS = dict(n_restarts=1, reference_dim=4, embedding_dims=[1], model=nmi.Model(hidden_dim=8, n_layers=1), device='cpu')
FOUR = {
    'samples': (np.column_stack([VALUES[:, :2], NOISY[:, :2]]), 4),
    'samples with a pause': (nmi.Continuous(np.column_stack([VALUES[:, :2], NOISY[:, :2]]), timestamps=STAMPS), 4),
    'labels of 2, 5, 3 and 2 categories': (nmi.Categorical(np.column_stack([LABELS, LABELS[:, :1]])), 4),
    'spike times': (nmi.Spikes([*SLOW[:2], *FAST[:2]]), 0.5),
    'spikes in bins': (nmi.Spikes([*SLOW[:2], *FAST[:2]], bin_size=0.1), 0.5),
    'silent windows kept': (nmi.Spikes([*SLOW[:2], *FAST[:2]], drop_empty_windows=False), 0.5),
}


class TestTheHalvesOfARecordingReadItsRows:

    @BOTH
    @pytest.mark.parametrize('split', [dict(n_channel_splits=2), dict(channel_split_method='spatial'),
                                       dict(first_side_channels=[0, 1, 3])], ids=['random', 'spatial', 'named'])
    @pytest.mark.parametrize('kind', FOUR)
    def test_every_fit_reads_the_windows_of_the_whole_recording(self, kind, split, moves):
        """The windows of a recording are those of the call that reads the recording as one signal."""
        x, window = FOUR[kind]
        whole = _quietly(nmi.mi, x, x, window_size=window, moves=moves, **SMALL).repeats
        halves = _quietly(nmi.dimensionality, x, window_size=window, moves=moves, **FITS, **split).repeats
        for column in COUNTS[:3]:
            assert set(halves[column]) == set(whole[column]), column
        assert set(halves['test_eval_rows']) == set(whole['test_eval_rows'])
        assert np.isfinite(halves['train_mi_raw'].astype(float)).all()

    @BOTH
    @pytest.mark.parametrize('named, without', [([0, 2], [0, 1]), ([3], [2]), ([1, 0], [0])])
    def test_a_named_half_counts_the_neurons_of_the_recording(self, named, without, moves):
        """The rows leave out the bursty neuron at place 1. The halves are then those of the recording without it."""
        split = [_quietly(nmi.dimensionality, nmi.Spikes(trains, drop_bursty_neurons=bursty), window_size=0.5,
                          moves=moves, first_side_channels=side, **FITS).repeats
                 for trains, bursty, side in ((BURSTY, True, named), ([BURSTY[0], *BURSTY[2:]], False, without))]
        _assert_equal(*split, ['train_mi_raw', *COUNTS])

    @BOTH
    def test_a_half_of_bursty_neurons_alone_is_refused(self, moves):
        for named, half in (([1], 'first'), ([0, 2, 3], 'second')):
            with pytest.raises(ValueError, match=rf'leaves out every neuron of the {half} half'):
                _quietly(nmi.dimensionality, nmi.Spikes(BURSTY, drop_bursty_neurons=True), window_size=0.5,
                         first_side_channels=named, moves=moves, **FITS)

    def test_too_few_neurons_beside_the_bursty_ones_are_refused(self):
        with pytest.raises(ValueError, match=r'needs at least 2 channels. `x` has 2 spike trains, and '
                                             r'nmi.Spikes\(drop_bursty_neurons=True\) leaves out 1 of them'):
            _quietly(nmi.dimensionality, nmi.Spikes([np.arange(0.0, 60.0, 0.5), *BURSTY[1:2]], drop_bursty_neurons=True,
                                                    burst_factor=1.5), window_size=0.5, **FITS)


class TestTheLaggedSplitCountsSamples:
    """``temporal_lag`` is a number of samples, with and without windows and whether the windows move or stay."""

    @BOTH
    def test_windows_that_share_samples_share_information(self, moves):
        """Each window has 4 samples of white noise. At a lag of 1 its later window shares 3 of them, and at a lag of
        4 it shares none."""
        x = np.random.default_rng(5).normal(size=(4000, 1))
        reference = {lag: _quietly(
            nmi.dimensionality, x, window_size=4, channel_split_method='lagged', temporal_lag=lag, embedding_dims=[2],
            n_restarts=1, reference_dim=4, device='cpu', model=nmi.Model(hidden_dim=32, n_layers=1),
            training=nmi.Training(max_epochs=25, batch_size=128, learning_rate=5e-3,
                                  use_random_window_offset=moves)).repeats['train_mi_raw'].max() for lag in (1, 4)}
        assert reference[1] > 1.5 and reference[4] < 0.1

    @BOTH
    @pytest.mark.parametrize('clock', [False, True], ids=['samples', 'samples with a pause'])
    def test_the_counts_are_those_of_the_pairs_of_samples(self, clock, moves):
        """The lagged split gives a recording of 597 pairs of samples at a lag of 3."""
        def record(values):
            return nmi.Continuous(values, timestamps=STAMPS[:len(values)]) if clock else values
        lagged = _quietly(nmi.dimensionality, record(VALUES), window_size=4, channel_split_method='lagged', moves=moves,
                          temporal_lag=3, **FITS).repeats
        by_hand = _quietly(nmi.dimensionality, record(VALUES[:-3]), record(VALUES[3:]), window_size=4, moves=moves,
                           model=FITS['model'], n_restarts=1, reference_dim=4, embedding_dims=[1], device='cpu').repeats
        for column in COUNTS:
            assert set(lagged[column]) == set(by_hand[column]), column

    @pytest.mark.parametrize('moves', [True, False])
    def test_spike_times_have_no_samples(self, moves):
        with pytest.raises(ValueError, match='Spike times have no samples'):
            _quietly(nmi.dimensionality, FOUR['spike times'][0], window_size=0.5, channel_split_method='lagged',
                     moves=moves, **FITS)

    def test_rows_built_already_are_the_samples(self):
        rows = VALUES[:20]
        [(first, second, _)] = halves_of(rows, channel_split_method='lagged', temporal_lag=6)
        assert np.array_equal(first[..., 0], rows[:-6].astype(np.float32))
        assert np.array_equal(second[..., 0], rows[6:].astype(np.float32))
