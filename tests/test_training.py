# tests/test_training.py
"""The training of a network: when it stops, which epoch gives the estimate and what a failed training returns."""
import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.data.dataset import RowsDataset
from neural_mi.defaults import AUGMENTATION_DEFAULTS, base_settings
from neural_mi.estimators.bounds import infonce_lower_bound
from neural_mi.exceptions import TrainingError
from neural_mi.models.critics import SeparableCritic
from neural_mi.models.embeddings import MLP
from neural_mi.training.augmentations import apply_augmentations
from neural_mi.training.split import training_batches
from neural_mi.training.trainer import Trainer
from tests.helpers import FAST, noisy_copy, quietly, with_warnings

N, N_HELD_OUT = 200, 20


def train_with_curve(monkeypatch, curve, **settings):
    """Train a network whose held-out value at each epoch is the next one of ``curve``, in nats. Returns the results,
    the sum of the weights at each epoch and the sum of the weights of the network that gives the estimate."""
    at_epoch, evaluated = [], []
    evaluate, on_training_rows = Trainer.evaluate, Trainer._eval_blocks

    def weights(trainer):
        return float(sum(p.detach().double().sum() for p in trainer.model.parameters()))

    def held_out(trainer, x, y, max_samples):
        if len(y) == N_HELD_OUT and len(at_epoch) < len(curve):
            at_epoch.append(weights(trainer))
            return float(curve[len(at_epoch) - 1])
        return evaluate(trainer, x, y, max_samples)

    def training_rows(trainer, x, y, max_samples):
        if len(y) != N_HELD_OUT:
            evaluated.append(weights(trainer))
        return on_training_rows(trainer, x, y, max_samples)

    monkeypatch.setattr(Trainer, 'evaluate', held_out)
    monkeypatch.setattr(Trainer, '_eval_blocks', training_rows)
    torch.manual_seed(0)
    x = torch.randn(N, 3)
    network = MLP(input_dim=3, hidden_dim=8, embedding_dim=4, n_layers=1)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-2)
    trainer = Trainer(SeparableCritic(encoder=network), infonce_lower_bound, optimizer,
                      torch.device('cpu'), split_seed=0)
    settings = {'max_epochs': len(curve), 'batch_size': 32, 'patience': 1000, 'split_method': 'random', **settings}
    results = quietly(trainer.train, RowsDataset(x, x + torch.randn(N, 3)), base_settings(settings)).results
    return results, at_epoch, evaluated[-1]


PEAK = 0.8 * np.exp(-0.5 * ((np.arange(40) - 15) / 5) ** 2)
PLATEAU = 0.6 * (1 - np.exp(-np.arange(1, 41) / 2)) + 0.005 * np.random.default_rng(4).standard_normal(40)


class TestTheEpochOfTheEstimate:
    def test_the_network_at_the_peak_of_the_held_out_curve_gives_the_estimate(self, monkeypatch):
        results, at_epoch, evaluated = train_with_curve(monkeypatch, PEAK)
        assert 12 <= results['best_epoch'] <= 17 and evaluated == at_epoch[results['best_epoch']]

    def test_a_flat_top_is_read_at_its_start(self, monkeypatch):
        """Further training raises the value on the training rows and not the held-out value."""
        results, at_epoch, evaluated = train_with_curve(monkeypatch, PLATEAU)
        assert results['best_epoch'] < 15 < results['peak_epoch'] and evaluated == at_epoch[results['best_epoch']]

    def test_peak_fraction_reads_an_earlier_epoch(self, monkeypatch):
        results, _, _ = train_with_curve(monkeypatch, PEAK, peak_fraction=0.7)
        assert results['conservative_epoch'] == pytest.approx(15 - 5 * np.sqrt(-2 * np.log(0.7)), abs=1)

    def test_one_high_epoch_is_no_peak(self, monkeypatch):
        """The held-out curve is smoothed before its peak is read. Without the filters the high epoch is the peak."""
        curve = PEAK.copy()
        curve[33] = 2.0
        smoothed, _, _ = train_with_curve(monkeypatch, curve, epoch_selection_method='peak')
        plain, _, _ = train_with_curve(monkeypatch, curve, epoch_selection_method='peak', curve_median_window=1,
                                       curve_smoothing_sigma=0.0)
        assert smoothed['best_epoch'] == pytest.approx(15, abs=1) and plain['best_epoch'] == 33

    def test_a_held_out_curve_that_never_rises_above_zero_gives_zero(self, monkeypatch):
        results, _, _ = train_with_curve(monkeypatch, -np.linspace(0.01, 0.5, 20))
        assert results['train_mi'] == 0 and results['is_all_negative']


class TestTheEndOfATraining:
    def test_it_stops_when_the_held_out_curve_has_not_improved_for_patience_epochs(self, monkeypatch):
        results, _, _ = train_with_curve(monkeypatch, np.r_[PEAK, np.zeros(60)], patience=10)
        assert 22 < len(results['test_mi_history']) < 40

    def test_values_that_are_not_finite_for_many_epochs_stop_it(self, monkeypatch):
        with pytest.raises(TrainingError, match='max_nan_epochs'):
            train_with_curve(monkeypatch, np.full(40, np.nan), max_nan_epochs=5)

    def test_one_epoch_without_a_value_is_left_out(self, monkeypatch):
        curve = PEAK.copy()
        curve[15] = np.nan
        results, _, _ = train_with_curve(monkeypatch, curve)
        assert 12 <= results['best_epoch'] <= 18 and results['best_epoch'] != 15

    @pytest.mark.parametrize('curve, settings', [
        (np.r_[np.linspace(0.2, 1, 5), np.nan, 1 - 0.02 * np.arange(1, 35)], {}),
        ([1, 1, 0.75, 0.72, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], {'curve_smoothing_sigma': 0.0})],
        ids=['no value at the top', 'a top at the first epoch'])
    def test_the_last_network_of_the_top_is_kept(self, monkeypatch, curve, settings):
        """The curve falls slowly from its top. The network of the last epoch of the top is read after the training."""
        results, _, _ = train_with_curve(monkeypatch, curve, **settings)
        assert results['best_epoch'] < results['band_last_epoch'] and np.isfinite(results['band_train_mi_low'])

    def test_a_value_at_the_ceiling_of_the_estimator_gives_a_warning(self):
        """InfoNCE cannot exceed the logarithm of the number of held-out rows. Y is a copy of X."""
        x = np.random.default_rng(0).standard_normal((300, 3))
        _, texts = with_warnings(nmi.mi, x, x, seed=0, device='cpu', show_progress=False,
                                 training=nmi.Training(max_epochs=40, learning_rate=5e-3, batch_size=64))
        assert any('ceiling' in text for text in texts)

    @pytest.mark.parametrize('max_epochs, words', [(6, 'noise units since its first epoch'), (2, 'to its second')])
    def test_a_curve_that_still_rises_at_the_last_epoch_gives_a_warning(self, max_epochs, words):
        """A curve of two epochs has too few values to show its noise."""
        _, texts = with_warnings(nmi.mi, *noisy_copy(n=2000, noise=0.3), seed=0, device='cpu', show_progress=False,
                                 training=nmi.Training(max_epochs=max_epochs, learning_rate=5e-3))
        assert any('still rising' in text and words in text for text in texts), texts


class TestAFailedTraining:
    BROKEN = {**FAST, 'training': nmi.Training(max_epochs=5, batch_size=64, learning_rate=1e30)}

    def test_a_call_reports_no_value_and_says_so(self):
        r, texts = with_warnings(nmi.mi, *noisy_copy(n=400), **self.BROKEN)
        assert np.isnan(r.dataframe['estimate_mean'][0]) and any('failed to train' in text for text in texts)

    def test_the_other_configurations_of_a_grid_keep_their_values(self):
        r = quietly(nmi.mi, *noisy_copy(n=400), sweep_grid={'learning_rate': [1e-3, 1e30]}, **FAST)
        assert np.isfinite(r.dataframe['estimate_mean']).tolist() == [True, False]


class TestTheSettingsOfATraining:
    @pytest.mark.parametrize('training', [
        dict(optimizer='sgd', learning_rate=0.01), dict(scheduler='cosine'),
        dict(optimizer=torch.optim.AdamW, optimizer_params={'weight_decay': 5.0}),
        dict(scheduler='plateau', scheduler_params={'patience': 0, 'threshold': 10.0}), dict(scheduler='cosine_warmup'),
        dict(max_gradient_norm=0.01), dict(learning_rate_factor_head=2.0),
        dict(augmentation_params={'gaussian_noise': {'std': 0.1}})], ids=lambda t: ' '.join(map(str, t)))
    def test_each_changes_the_training(self, training):
        x, y = noisy_copy(n=400)
        model = nmi.Model(embedding_dim=4, hidden_dim=16, n_layers=1, critic='hybrid')
        plain, changed = (
            quietly(nmi.mi, x, y, model=model, training=nmi.Training(max_epochs=4, batch_size=64, **extra), seed=0,
                    device='cpu', show_progress=False).estimate for extra in ({}, training))
        assert np.isfinite(changed) and changed != plain

    @pytest.mark.parametrize('method', ['blocked', 'random'])
    def test_an_estimate_can_read_a_part_of_the_training_rows(self, method):
        """The network trains on every training row either way, so its held-out curve stays the same."""
        part, plain = (quietly(nmi.mi, *noisy_copy(n=600), evaluation=nmi.Evaluation(train_eval_rows=n_rows),
                               split=nmi.Split(split_method=method), **FAST).repeats.iloc[0] for n_rows in (100, None))
        assert part['train_eval_rows'] == 100 and list(part['test_mi_history']) == list(plain['test_mi_history'])

    def test_the_caller_can_smooth_the_held_out_curve(self):
        """The smoothed curve of this function has its peak at the third epoch."""
        third = lambda curve: [1.0 / (1 + abs(i - 2)) for i in range(len(curve))]
        evaluation = nmi.Evaluation(custom_smoothing_fn=third, epoch_selection_method='peak')
        call = {**FAST, 'training': nmi.Training(max_epochs=6, batch_size=64)}
        assert quietly(nmi.mi, *noisy_copy(n=300), evaluation=evaluation, **call).repeats['best_epoch'][0] == 2

    @pytest.mark.parametrize('function, words', [
        (np.gradient, 'stops on the held-out values'), (np.mean, 'one finite value')],
        ids=['it needs two epochs', 'it returns one number'])
    def test_a_smoothing_function_that_does_not_fit_is_refused(self, function, words):
        with pytest.raises(ValueError, match=words):
            quietly(nmi.mi, *noisy_copy(n=300), evaluation=nmi.Evaluation(custom_smoothing_fn=function), **FAST)

    def test_the_number_of_evaluated_rows(self):
        call = dict(evaluation=nmi.Evaluation(train_eval_rows='full', max_eval_rows=50), **FAST)
        row = quietly(nmi.mi, *noisy_copy(n=400), split=nmi.Split(split_method='random'), **call).repeats.iloc[0]
        assert row['train_eval_rows'] == 360 and row['n_train_eval_blocks'] == 8

    def test_what_a_training_keeps_of_its_epochs(self):
        r = quietly(nmi.mi, *noisy_copy(n=300), output=nmi.Output(track_train_mi=True, track_embedding_spectrum=True,
                                                                  track_embeddings=True), **FAST)
        row = r.repeats.iloc[0]
        histories = [row[name] for name in ('test_mi_history', 'train_mi_history', 'embedding_spectrum_history')]
        assert [len(history) for history in histories] == [3, 3, 3]

    @pytest.mark.parametrize('each_epoch, independent', [(True, [True, True, True]), (False, [False, False, True])])
    def test_rotated_embeddings_have_independent_columns(self, each_epoch, independent):
        """Each epoch has a rotation of its own, or every epoch has the rotation of the best one, the third here."""
        output = nmi.Output(return_embeddings=True, track_embeddings=100, return_rotated_embeddings=True,
                            rotate_each_epoch=each_epoch, embedding_whitening_method='none')
        r = quietly(nmi.mi, *noisy_copy(n=500), output=output, **FAST)
        kept = r.details[0]['embeddings'][0]

        def are_independent(x, y):
            """Whether each column of X follows one column of Y and no other."""
            cross = (x - x.mean(axis=0)).T @ (y - y.mean(axis=0))
            return np.abs(cross - np.diag(np.diag(cross))).max() < 1e-3 * np.abs(cross).max()
        assert are_independent(kept['embeddings_x_rotated'], kept['embeddings_y_rotated'])
        assert not are_independent(kept['embeddings_x'], kept['embeddings_y'])
        epochs = zip(kept['embedding_history_x_rotated'], kept['embedding_history_y_rotated'])
        assert r.repeats['best_epoch'][0] == 2 and [are_independent(*epoch) for epoch in epochs] == independent


def test_no_batch_has_one_row():
    """A batch of one row has no pair of rows that do not belong together."""
    batches = training_batches(torch.arange(129), 64)
    assert [len(batch) for batch in batches] == [64, 65] and sorted(torch.cat(batches).tolist()) == list(range(129))


class TestAugmentations:
    ROWS = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)

    @pytest.mark.parametrize('name', AUGMENTATION_DEFAULTS)
    def test_each_changes_the_rows_and_keeps_their_shape(self, name):
        torch.manual_seed(1)
        sure = {'prob': 1.0} if 'prob' in AUGMENTATION_DEFAULTS[name] else {}
        rows = torch.randn(64, 1, 16, 16)
        out = apply_augmentations(rows, {name: sure})
        assert out.shape == rows.shape and not torch.equal(out, rows)

    @pytest.mark.parametrize('settings, expected', [
        ({'random_flip_horizontal': {'prob': 1}}, ROWS.flip(3)), ({'random_flip_vertical': {'prob': 1}}, ROWS.flip(2)),
        ({'intensity_scale': {'lo': 2, 'hi': 2}}, 2 * ROWS), ({'channel_dropout': {'prob': 1}}, 0 * ROWS),
        ({'custom': lambda x: 0 * x + 7, 'random_flip_vertical': {'prob': 1}}, 0 * ROWS + 7)],
        ids=['a flip left to right', 'a flip upside down', 'a scale', 'channel dropout', 'a function of the caller'])
    def test_the_rows_after_a_change(self, settings, expected):
        torch.testing.assert_close(apply_augmentations(self.ROWS, settings), expected)
