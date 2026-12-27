"""What a training says about its epochs, its settings and its augmentations, and what an epoch with NaN does."""
import logging
import sys
import warnings

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.messages import logger
from neural_mi.training.augmentations import apply_augmentations
from neural_mi.training.spectrum import WHITENING_METHODS
from neural_mi.training.trainer import Trainer

X = np.random.default_rng(0).standard_normal((200, 2))
Y = X + np.random.default_rng(1).standard_normal((200, 2))
RISING = 0.05 * np.arange(12)


def _train(monkeypatch, curve, training=None, epochs=None, **kwargs):
    """mi() whose held-out value of epoch k is ``curve[k]``. The evaluation after the training keeps its value.
    Returns the result and the messages of its warnings."""
    real, count = Trainer.evaluate, [0]

    def evaluate(self, x, y, max_rows):
        value = real(self, x, y, max_rows)
        if curve is None or sys._getframe(1).f_code.co_name != 'train':
            return value
        count[0] += 1
        return float(curve[count[0] - 1])

    monkeypatch.setattr(Trainer, 'evaluate', evaluate)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.mi(X, Y, model=nmi.Model(hidden_dim=8, embedding_dim=4),
                        training=nmi.Training(max_epochs=epochs or (4 if curve is None else len(curve)),
                                              **(training or {})),
                        seed=0, n_workers=1, device='cpu', show_progress=False, **kwargs)
    return result, [str(w.message) for w in caught]


def _with(curve, **values):
    """``curve`` with the values at the epochs ``values`` names as ``e<epoch>``."""
    out = np.array(curve, dtype=float)
    for name, value in values.items():
        out[int(name[1:])] = value
    return out


class TestAnEpochWithNaNIsSkippedForEarlyStopping:
    """reference/PARAMETERS.md, max_nan_epochs: the call skips an epoch with a NaN value for early stopping."""

    def test_a_network_that_recovers_trains_on(self, monkeypatch):
        result, _ = _train(monkeypatch, _with(RISING, e2=np.nan), {'patience': 1})
        assert len(result.repeats['test_mi_history'][0]) == len(RISING)

    def test_patience_still_stops_a_curve_that_does_not_improve(self, monkeypatch):
        """Pins the behaviour without a NaN."""
        result, _ = _train(monkeypatch, np.full(12, 0.1), {'patience': 2})
        assert len(result.repeats['test_mi_history'][0]) == 3

    def test_max_nan_epochs_bounds_a_run_of_such_epochs(self, monkeypatch):
        curve = _with(RISING, **{f'e{k}': np.nan for k in range(4, 12)})
        result, messages = _train(monkeypatch, curve, {'patience': 1, 'max_nan_epochs': 5})
        assert '(epochs 4 to 8)' in result.repeats['training_error'][0]


RECORDINGS = dict(track_embeddings=True, return_embeddings=True, track_embedding_spectrum=True, track_train_mi=True,
                  return_rotated_embeddings=True, rotate_each_epoch=True, return_rotation_matrices=True)


def _critic(epochs=(), row=None):
    """A critic of two linear layers. In evaluation its embeddings of x are NaN for every row at the ``epochs``, and
    at every epoch for the row of x with the values ``row``. The factor that makes them NaN is part of the state of
    the network, so the network of an epoch without NaN gives finite embeddings once it is loaded again."""

    class Critic(torch.nn.Module):
        def __init__(self, input_dim_x, input_dim_y, embedding_dim):
            super().__init__()
            self.x_side = torch.nn.Linear(input_dim_x, embedding_dim)
            self.y_side = torch.nn.Linear(input_dim_y, embedding_dim)
            self.register_buffer('factor', torch.ones(()))
            self.epoch, self.was_training = -1, False

        def train(self, mode=True):
            if mode and not self.was_training:
                self.epoch += 1
                self.factor.fill_(np.nan if self.epoch in epochs else 1.0)
            self.was_training = mode
            return super().train(mode)

        def get_embeddings(self, x, y):
            zx = self.x_side(x.flatten(1))
            if not self.training:
                zx = zx * self.factor
            if not self.training and row is not None:
                here = (x.flatten(1) == torch.as_tensor(row, dtype=x.dtype)).all(dim=1, keepdim=True)
                zx = zx.masked_fill(here, np.nan)
            return zx, self.y_side(y.flatten(1))

        def forward(self, x, y):
            zx, zy = self.get_embeddings(x, y)
            return zx @ zy.T, torch.zeros((), device=x.device)

    return Critic


class TestANetworkThatDivergesDoesNotStopTheCall:
    """reference/PARAMETERS.md, max_nan_epochs: the result records a network that stays at NaN as failed, and the call
    goes on with its other networks. The recordings of the embeddings make no difference."""

    @pytest.mark.parametrize('recordings', [{}, *({name: True} for name in RECORDINGS), RECORDINGS],
                             ids=['none', *RECORDINGS, 'every'])
    def test_the_other_configuration_of_a_grid_keeps_its_estimate(self, monkeypatch, recordings):
        output = nmi.Output(**recordings)
        grid, _ = _train(monkeypatch, None, epochs=5, sweep_grid={'learning_rate': [1e-3, 1e30]}, output=output)
        alone, _ = _train(monkeypatch, None, {'learning_rate': 1e-3}, epochs=5, output=output)
        assert grid.dataframe['n_failed_repeats'].tolist() == [0, 1]
        assert grid.dataframe['estimate_mean'][0] == alone.estimate
        assert 'NaN values of the held-out MI' in grid.repeats['training_error'][1]

    @pytest.mark.parametrize('epochs', [(3,), (6, 7)], ids=['in the middle', 'at the end'])
    @pytest.mark.parametrize('whitening', WHITENING_METHODS)
    def test_an_epoch_with_nan_records_nan(self, epochs, whitening):
        """The other epochs keep their values, and the network has an estimate."""
        result = nmi.mi(X, Y, model=nmi.Model(custom_critic=_critic(epochs), embedding_dim=2),
                        training=nmi.Training(max_epochs=8, patience=8),
                        output=nmi.Output(embedding_whitening_method=whitening, **RECORDINGS), seed=0,
                        device='cpu', show_progress=False)
        repeat, embeddings = result.repeats.iloc[0], result.details[0]['embeddings'][0]
        spectra = repeat['embedding_spectrum_history']
        recorded = {'test_mi_history': repeat['test_mi_history'], 'train_mi_history': repeat['train_mi_history'],
                    **{name: [entry[name] for entry in spectra] for name in (
                        'embedding_spectrum', 'participation_ratio_eig', 'participation_ratio_singular')},
                    **{name: embeddings[name] for name in (
                        'embedding_history_x', 'embedding_history_x_rotated', 'embedding_history_y_rotated',
                        'embedding_rotation_history_x', 'embedding_rotation_history_y',
                        'embedding_rotation_singular_values')}}
        for name, values in recorded.items():
            assert [epoch for epoch, value in enumerate(values) if np.isnan(value).any()] == list(epochs), name
            assert len(values) == 8, name
        assert result.dataframe['n_failed_repeats'][0] == 0 and np.isfinite(result.estimate)
        assert np.isfinite(repeat['participation_ratio_eig'])

    @pytest.mark.parametrize('recordings', [{}, RECORDINGS], ids=['none', 'every'])
    def test_a_training_row_without_a_finite_embedding_leaves_the_network_without_an_estimate(self, recordings):
        """The held-out rows give a finite value at each epoch, so the training goes to its end. The training rows
        give NaN, so the result counts the network as failed."""
        result = nmi.mi(X, Y, model=nmi.Model(custom_critic=_critic(row=X[0]), embedding_dim=2),
                        training=nmi.Training(max_epochs=4), output=nmi.Output(**recordings), seed=0,
                        split=nmi.Split(train_indices=range(150), test_indices=range(150, 200)),
                        device='cpu', show_progress=False)
        assert result.estimate is None and result.dataframe['n_failed_repeats'][0] == 1
        assert np.isfinite(result.repeats['test_mi_history'][0]).all()
        assert np.isnan(result.repeats['participation_ratio_eig'][0])


class TestTheMessagesCountEpochsAsBestEpochDoes:
    """best_epoch counts from 0, and so does every message that names an epoch."""

    def test_the_warning_of_a_nan_epoch(self, monkeypatch):
        _, messages = _train(monkeypatch, _with(RISING, e0=np.nan))
        text = next(m for m in messages if 'NaN MI detected' in m)
        assert 'at epoch 0 (' in text and 'This epoch will be skipped' in text

    def test_the_line_of_early_stopping(self, monkeypatch, caplog):
        monkeypatch.setattr(logger, 'propagate', True)
        level, handlers = logger.level, [h.level for h in logger.handlers]
        with caplog.at_level(logging.DEBUG, logger='neural_mi'):
            _train(monkeypatch, np.full(12, 0.1), {'patience': 2})
        assert logger.level == level and [h.level for h in logger.handlers] == handlers
        assert 'Early stopping at epoch 2.' in caplog.text


class TestAMessagePairsAValueWithTheEpochOfThatValue:
    """The epoch that a message states is the epoch of the value that the message is about."""

    E = np.arange(30)

    @pytest.mark.parametrize('rule', ['plateau_start', 'peak'])
    def test_a_top_that_comes_too_fast_states_the_earliest_epoch_at_the_top(self, monkeypatch, rule):
        curve = np.where(self.E <= 4, 1 - 0.02 * (4 - self.E), 1 - 0.08 * (self.E - 4))
        curve[0] = 0.7
        curve = curve + np.random.default_rng(0).normal(0, 0.03, 30)
        result, messages = _train(monkeypatch, curve, evaluation=nmi.Evaluation(epoch_selection_method=rule))
        assert result.repeats['peak_epoch'][0] == 3
        assert any('reached its top at epoch 2 and fell' in m for m in messages)

    def test_a_curve_below_zero_states_the_epoch_of_its_largest_value(self, monkeypatch):
        curve = -0.01 - 0.001 * np.abs(self.E - 5) + np.where(self.E == 17, 0.02, 0.0)
        result, messages = _train(monkeypatch, curve)
        assert result.repeats['best_epoch'][0] == 5
        assert any('bits at epoch 17)' in m for m in messages)


class _Closeness(torch.nn.Module):
    """A critic whose score is highest where x and y are equal. Its weight takes no part in the score."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x, y):
        return -(x.flatten(1) - y.flatten(1).T) ** 2 + 0 * self.weight, torch.zeros((), device=x.device)


@pytest.mark.parametrize('training, causes', [
    ({'max_epochs': 3}, 'too few epochs or too few samples'), ({'max_epochs': 20, 'patience': 1}, 'too few samples')],
    ids=['every epoch', 'stopped by patience'])
def test_a_training_value_below_zero_beside_a_held_out_value_above_it(training, causes):
    """reference/MESSAGES.md: the two values of the network contradict each other. The call reports 0 and keeps the
    measured value. Here y has the opposite sign of x in the rows of the training."""
    x = np.random.default_rng(0).standard_normal((400, 1))
    y = np.where(np.arange(400)[:, None] < 300, -x, x)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.mi(x, y, model=nmi.Model(custom_critic=_Closeness), training=nmi.Training(**training),
                        split=nmi.Split(train_indices=range(300), test_indices=range(300, 400)), seed=0, device='cpu',
                        show_progress=False)
    row = result.repeats.iloc[0]
    assert result.estimate == row['train_mi'] == 0 and row['train_mi_raw'] < 0 < row['test_mi']
    message = next(str(w.message) for w in caught
                   if str(w.message).startswith('The training MI at the reported epoch is negative ('))
    assert 'stands more than Evaluation(above_zero_se=3) standard errors above zero on its 100 rows.' in message
    assert f'This usually means {causes} for the network to learn the dependence.' in message


class TestASettingThatIsAcceptedIsRead:
    """A setting that the chosen path does not read produces a warning that names it."""

    def test_mixed_precision_on_the_cpu_warns(self, monkeypatch):
        _, messages = _train(monkeypatch, None, {'use_mixed_precision': True})
        assert any(m.startswith('Training(use_mixed_precision=True) has no effect here') for m in messages)

    @pytest.mark.parametrize('value', ['auto', False])
    def test_the_other_values_do_not_warn(self, monkeypatch, value):
        _, messages = _train(monkeypatch, None, {'use_mixed_precision': value})
        assert not any('use_mixed_precision' in m for m in messages)


def test_the_warning_of_tracked_embeddings_states_the_memory_of_both_signals(monkeypatch):
    _, messages = _train(monkeypatch, None, output=nmi.Output(track_embeddings='full'))
    assert any('200 × (embedding_dim + embedding_dim_y) × max_epochs × 4 bytes' in m for m in messages)


class TestThePairOfAJointTermFollowsTheOrderOfTheAugmentations:
    """training/augmentations.py: spatial, then non-spatial, then custom."""

    def test_custom_comes_after_the_shared_intensity_scale(self):
        x, w = torch.ones(5, 2, 3), torch.ones(5, 1, 3)
        torch.manual_seed(0)
        out = apply_augmentations((x, w), {'intensity_scale': True, 'custom': lambda t: t + 1.0})
        torch.manual_seed(0)
        scale = torch.empty(5).uniform_(0.8, 1.2).view(5, 1, 1)
        assert torch.equal(out[0], x * scale + 1.0) and torch.equal(out[1], w * scale + 1.0)

    def test_without_custom_the_draws_keep_their_order(self):
        """Pins the pair without a custom augmentation: noise and dropout of each part, then the shared scale."""
        x, w = torch.ones(5, 2, 3), torch.ones(5, 1, 3)
        torch.manual_seed(0)
        out = apply_augmentations((x, w), {'intensity_scale': True, 'gaussian_noise': True, 'channel_dropout': True})
        torch.manual_seed(0)
        parts = [apply_augmentations(part, {'gaussian_noise': True, 'channel_dropout': True}) for part in (x, w)]
        scale = torch.empty(5).uniform_(0.8, 1.2).view(5, 1, 1)
        assert torch.equal(out[0], parts[0] * scale) and torch.equal(out[1], parts[1] * scale)

    def test_a_list_of_custom_functions_runs_in_its_order(self):
        """Pins the custom augmentations of one tensor."""
        out = apply_augmentations(torch.ones(2, 2), {'custom': [lambda t: t + 1.0, lambda t: t * 3.0]})
        assert torch.equal(out, torch.full((2, 2), 6.0))
