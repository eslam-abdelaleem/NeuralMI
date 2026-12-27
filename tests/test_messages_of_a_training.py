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
