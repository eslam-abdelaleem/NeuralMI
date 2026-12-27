# tests/test_best_epoch.py
"""The network evaluated is the one at the reported best epoch.

The best epoch is read from the held-out curve smoothed after training: its
peak (epoch_selection_method='peak'), or the earliest epoch at its top ('plateau_start', the
default). The smoothed value at an epoch depends on the epochs after it, so the
trainer keeps copies of the network for every epoch that can still turn out to
be one that it evaluates (for peak_fraction < 1, the first epoch to reach that
fraction of the peak, and the two ends of the band), and evaluates that epoch's
network. These tests script the held-out curve, record the network at every
epoch, and check which network each reported value came from.
"""
import numpy as np
import pytest
import torch

from neural_mi.defaults import base_settings
from neural_mi.data.dataset import RowsDataset
from neural_mi.estimators import infonce_lower_bound
from neural_mi.models.critics import SeparableCritic
from neural_mi.models.embeddings import MLP
from neural_mi.training.epochs import choose_epoch, top_band
from neural_mi.training.trainer import Trainer

N, N_TEST, N_EPOCHS = 400, 40, 40          # a random split holds out 40 of 400 rows
# On 40 held-out rows a top must clear 3 standard errors, sqrt(2 I / 40), to be
# resolved (epochs.stands_above_zero): above 0.45 nats. The scripted plateaus
# below top out at 0.6.


def _curve(seed, nan_at=None):
    """A noisy held-out curve that rises to a peak and falls, in nats."""
    e = np.arange(N_EPOCHS)
    curve = 0.3 * np.exp(-0.5 * ((e - 12) / 4) ** 2) + 0.05 * np.random.default_rng(seed).standard_normal(N_EPOCHS)
    if nan_at is not None:
        curve[nan_at] = np.nan
    return curve


def _fingerprint(model):
    return float(sum(p.detach().double().sum() for p in model.parameters()))


def _train(monkeypatch, curve, custom_smoothing_fn=None, **kwargs):
    """Train with the held-out values replaced by `curve`. Returns the results, the network's
    fingerprint at every epoch, and the fingerprints behind every train-side evaluation, in order."""
    at_epoch, train_side = [], []
    evaluate, blocks = Trainer.evaluate, Trainer._eval_blocks

    def held_out(trainer, x, y, max_samples):
        if len(y) == N_TEST and len(at_epoch) < len(curve):
            at_epoch.append(_fingerprint(trainer.model))
            return float(curve[len(at_epoch) - 1])
        return evaluate(trainer, x, y, max_samples)

    def train(trainer, x, y, max_samples):
        if len(y) != N_TEST:
            train_side.append(_fingerprint(trainer.model))
        return blocks(trainer, x, y, max_samples)

    monkeypatch.setattr(Trainer, 'evaluate', held_out)
    monkeypatch.setattr(Trainer, '_eval_blocks', train)
    torch.manual_seed(0)
    net = MLP(input_dim=3, hidden_dim=8, embedding_dim=4, n_layers=1)
    trainer = Trainer(SeparableCritic(embedding_net_x=net), infonce_lower_bound,
                      torch.optim.Adam(net.parameters(), lr=1e-2), torch.device('cpu'),
                      custom_smoothing_fn=custom_smoothing_fn, split_seed=0)
    x = torch.randn(N, 3)
    results = trainer.train(RowsDataset(x, x + torch.randn(N, 3)), base_settings(dict(max_epochs=len(curve), batch_size=32, patience=1000, split_method='random', verbose=False, show_progress=False, **kwargs))).results
    return results, at_epoch, train_side


@pytest.mark.parametrize('seed', range(5))
def test_evaluated_network_is_the_one_at_best_epoch(monkeypatch, seed):
    curve = _curve(seed)
    results, at_epoch, train_side = _train(monkeypatch, curve, epoch_selection_method='peak')
    assert results['best_epoch'] == int(np.argmax(Trainer._smooth(None, list(curve), 1.0, 5)))
    assert train_side[-1] == at_epoch[results['best_epoch']]


def test_conservative_epoch_evaluates_its_own_network(monkeypatch):
    curve = _curve(0)
    results, at_epoch, train_side = _train(monkeypatch, curve, peak_fraction=0.5, epoch_selection_method='peak')
    smoothed = Trainer._smooth(None, list(curve), 1.0, 5)
    expected = int(np.flatnonzero(smoothed >= 0.5 * smoothed.max())[0])
    assert results['conservative_epoch'] == expected < results['best_epoch']
    assert at_epoch[expected] in train_side and at_epoch[results['best_epoch']] in train_side


def test_the_spectrum_describes_the_network_of_the_estimate(monkeypatch):
    """With peak_fraction < 1 the participation ratios come from the conservative network, the one that
    gives the reported estimate, and the best-epoch network is restored afterwards."""
    seen, extract = [], Trainer._extract_spectral_metrics

    def spectrum(trainer, x, y):
        seen.append(_fingerprint(trainer.model))
        return extract(trainer, x, y)

    monkeypatch.setattr(Trainer, '_extract_spectral_metrics', spectrum)
    results, at_epoch, _ = _train(monkeypatch, _curve(0), peak_fraction=0.5, epoch_selection_method='peak')
    assert results['conservative_epoch'] < results['best_epoch']
    assert seen == [at_epoch[results['conservative_epoch']]]


def test_a_nan_epoch_is_never_chosen(monkeypatch):
    curve = _curve(1, nan_at=12)
    results, at_epoch, train_side = _train(monkeypatch, curve, epoch_selection_method='peak')
    smoothed = Trainer._smooth(None, list(curve), 1.0, 5)
    assert results['best_epoch'] == int(np.nanargmax(smoothed)) != 12
    assert train_side[-1] == at_epoch[results['best_epoch']]


def test_custom_smoothing_keeps_every_epoch(monkeypatch):
    curve = _curve(2)
    results, at_epoch, train_side = _train(monkeypatch, curve, custom_smoothing_fn=np.asarray, epoch_selection_method='peak')
    assert results['best_epoch'] == int(np.argmax(curve))
    assert train_side[-1] == at_epoch[results['best_epoch']]


def test_plateau_start_reads_and_evaluates_the_start_of_the_top(monkeypatch):
    """The default rule reads the earliest epoch at the top of a plateau, and that epoch's network is evaluated."""
    e = np.arange(N_EPOCHS)
    curve = 0.6 * (1 - np.exp(-(e + 1) / 2)) + 0.005 * np.random.default_rng(4).standard_normal(N_EPOCHS)
    results, at_epoch, train_side = _train(monkeypatch, curve)
    smoothed = Trainer._smooth(None, list(curve), 1.0, 5)
    expected, peak, diagnosis, _ = choose_epoch(curve, smoothed, 'plateau_start',
                                                Trainer._smoothing_reach(1.0, 5), ran_to_limit=True,
                                                n_rows=N_TEST)
    assert results['best_epoch'] == expected < results['peak_epoch'] == peak
    assert results['curve_diagnosis'] in (diagnosis, 'flat_top')
    assert train_side[-1] == at_epoch[expected]


@pytest.mark.parametrize('rule', ['plateau_start', 'peak'])
@pytest.mark.parametrize('flat_top_change_fraction, diagnosis', [(0.0, 'flat_top'), (np.inf, 'ok')])
def test_the_band_reads_the_networks_at_its_first_and_last_epochs(monkeypatch, rule, flat_top_change_fraction, diagnosis):
    """The estimate is read at the first and the last epoch of the band, on the same rows, before the network
    reported. A band whose two readings differ by more than flat_top_change_fraction of the estimate is a flat top."""
    e = np.arange(N_EPOCHS)
    curve = 0.6 * (1 - np.exp(-(e + 1) / 4)) + 0.002 * np.random.default_rng(4).standard_normal(N_EPOCHS)
    results, at_epoch, train_side = _train(monkeypatch, curve, epoch_selection_method=rule, flat_top_change_fraction=flat_top_change_fraction)
    first, last = top_band(Trainer._smooth(None, list(curve), 1.0, 5), N_TEST)
    assert (results['band_first_epoch'], results['band_last_epoch']) == (first, last) and first < last
    assert at_epoch[first] in train_side and at_epoch[last] in train_side
    assert train_side[-1] == at_epoch[results['best_epoch']]
    assert results['band_train_mi_low'] < results['band_train_mi_high'] and results['curve_diagnosis'] == diagnosis


def test_a_curve_that_rises_at_once_is_not_read_at_its_first_epoch():
    """A curve that reaches its top within two epochs and then falls is read at the top, not at the first
    epoch. Mirrored ends gave the first epoch the median of the epochs after it."""
    curve = [0.497, 0.694, 0.716, 0.698, 0.668, 0.671, 0.664, 0.631, 0.578, 0.586, 0.511, 0.443, 0.339, 0.329]
    smoothed = Trainer._smooth(None, curve, 1.0, 5)
    epoch, peak, *_ = choose_epoch(curve, smoothed, 'plateau_start', Trainer._smoothing_reach(1.0, 5), False)
    assert 0 < epoch <= peak <= 3


def test_reach_covers_the_smoothing():
    """Changing epochs beyond the reach leaves an epoch's smoothed value unchanged."""
    rng = np.random.default_rng(0)
    for sigma, window in ((1.0, 5), (2.0, 3), (0.0, 5), (1.0, 1), (0.5, 4)):
        reach = Trainer._smoothing_reach(sigma, window)
        a = rng.standard_normal(60)
        b = a.copy()
        b[30 + reach + 1:] += 10 * rng.standard_normal(60 - 31 - reach)
        assert Trainer._smooth(None, list(a), sigma, window)[30] == Trainer._smooth(None, list(b), sigma, window)[30]


def test_peak_fraction_steps_back_from_a_saturating_top_under_either_rule(monkeypatch):
    """peak_fraction reads the first epoch at that fraction of the maximum when it is earlier than the epoch read,
    as on a curve that saturates at the estimator's ceiling."""
    e = np.arange(N_EPOCHS)
    curve = 0.3 * (1 - np.exp(-(e + 1) / 4)) + 0.002 * np.random.default_rng(5).standard_normal(N_EPOCHS)
    smoothed = Trainer._smooth(None, list(curve), 1.0, 5)
    expected = int(np.flatnonzero(smoothed >= 0.8 * smoothed.max())[0])
    for rule in ('plateau_start', 'peak'):
        results, at_epoch, train_side = _train(monkeypatch, curve, peak_fraction=0.8, epoch_selection_method=rule)
        assert results['conservative_epoch'] == expected < results['best_epoch']
        assert at_epoch[expected] in train_side


def _peak_at_the_third_epoch(history):
    """A smoothing of the caller: a curve whose top is the third epoch, whatever the held-out values are."""
    return [1.0 if epoch == 2 else 0.0 for epoch in range(len(history))]


def test_a_call_chooses_its_epoch_from_the_smoothing_function_of_the_caller():
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 2))
    y = x + 0.5 * rng.normal(size=(600, 2))
    result = nmi.mi(x, y, evaluation=nmi.Evaluation(custom_smoothing_fn=_peak_at_the_third_epoch,
                                                    epoch_selection_method='peak'),
                    training=nmi.Training(max_epochs=6, patience=100), model=nmi.Model(hidden_dim=8, embedding_dim=4),
                    show_progress=False, seed=0)
    assert result.repeats['best_epoch'].tolist() == [2]


@pytest.mark.parametrize('function, text', [
    (3, r"Evaluation\(custom_smoothing_fn=\.\.\.\) must be a function\. It is 3\."),
    (lambda history: [0.0], r"must return one finite value for each epoch\. On the held-out values \[0\.1, 0\.3, 0\.2\] "
                            r"of three epochs it returns \[0\.0\]\."),
])
def test_the_smoothing_function_is_checked_before_any_work(function, text):
    import neural_mi as nmi
    x = np.random.default_rng(0).normal(size=(200, 2))
    with pytest.raises((TypeError, ValueError), match=text):
        nmi.mi(x, x, evaluation=nmi.Evaluation(custom_smoothing_fn=function), show_progress=False)


def test_the_two_filters_beside_the_smoothing_function_have_no_effect():
    import warnings
    import neural_mi as nmi
    x = np.random.default_rng(0).normal(size=(300, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(x, x, evaluation=nmi.Evaluation(custom_smoothing_fn=_peak_at_the_third_epoch, curve_median_window=3),
               training=nmi.Training(max_epochs=3), model=nmi.Model(hidden_dim=8, embedding_dim=2), show_progress=False)
    assert any("Evaluation(curve_median_window=...) (Evaluation(custom_smoothing_fn=...) smooths the held-out curve in "
               "their place)" in str(w.message) for w in caught)
