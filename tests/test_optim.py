# tests/test_optim.py
"""The optimizer and the scheduler of a training (neural_mi/training/optim.py).
"""

import pytest

from neural_mi.validation import check_values
import torch
from neural_mi.training.optim import build_optimizer_and_scheduler
from neural_mi.models.factory import build_critic


# A dummy set of parameters for building models
# Must include all defaults enforced by strict validation
DUMMY_EMBEDDING_PARAMS = {
    'input_dim_x': 10, 'input_dim_y': 10, 'embedding_dim': 4,
    'hidden_dim': 16, 'n_layers': 1, 'n_channels_x': 2, 'n_channels_y': 2,
    'window_size': 5,
    'use_variational': False, 'encoder': 'mlp', 'max_rows_at_once': 512,
    'kernel_size': 3, 'use_bidirectional': False, 'n_heads': 4
}


# --- build_optimizer_and_scheduler (called by task.py for every training) ---

class TestBuildOptimizerAndScheduler:
    def _critic(self):
        return build_critic('separable', DUMMY_EMBEDDING_PARAMS)

    def test_default_adam_optimizer(self):
        critic = self._critic()
        optimizer, scheduler = build_optimizer_and_scheduler({'learning_rate': 1e-3}, critic)
        assert isinstance(optimizer, torch.optim.Adam)
        assert scheduler is None

    def test_named_optimizer_string(self):
        critic = self._critic()
        optimizer, _ = build_optimizer_and_scheduler(
            {'learning_rate': 1e-3, 'optimizer': 'sgd'}, critic)
        assert isinstance(optimizer, torch.optim.SGD)

    def test_unknown_optimizer_raises_with_helpful_message(self):
        """A call refuses an optimiser that the library does not have before any work."""
        with pytest.raises(ValueError, match=r"nmi.Training\(optimizer=...\) must be one of 'adam', 'adamw', 'sgd', "
                                             r"'rmsprop' or 'adagrad' or a class. It is 'nonexistent'."):
            check_values(settings={'optimizer': 'nonexistent'})

    def test_missing_learning_rate_raises_keyerror(self):
        """Strict access: must not silently substitute a different default
        than BASE_PARAMS_SCHEMA's (the drift this extraction reconciled)."""
        critic = self._critic()
        with pytest.raises(KeyError):
            build_optimizer_and_scheduler({}, critic)

    def test_cosine_scheduler(self):
        critic = self._critic()
        _, scheduler = build_optimizer_and_scheduler(
            {'learning_rate': 1e-3, 'max_epochs': 20, 'scheduler': 'cosine'}, critic)
        assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)

    def test_scheduler_params_override_the_library_values(self):
        """A key that the library also sets (``T_max``, ``step_size``, ``mode``) is overridden,
        and it must not raise "multiple values"."""
        sched = torch.optim.lr_scheduler
        base = {'learning_rate': 1e-3, 'max_epochs': 30}
        _, s = build_optimizer_and_scheduler(
            {**base, 'scheduler': 'cosine', 'scheduler_params': {'T_max': 7}}, self._critic())
        assert isinstance(s, sched.CosineAnnealingLR) and s.T_max == 7
        _, s = build_optimizer_and_scheduler(
            {**base, 'scheduler': 'step', 'scheduler_params': {'step_size': 5}}, self._critic())
        assert isinstance(s, sched.StepLR) and s.step_size == 5
        _, s = build_optimizer_and_scheduler(
            {**base, 'scheduler': 'plateau', 'scheduler_params': {'mode': 'min'}}, self._critic())
        assert isinstance(s, sched.ReduceLROnPlateau) and s.mode == 'min'
        _, s = build_optimizer_and_scheduler(
            {**base, 'scheduler': 'cosine_warmup', 'scheduler_params': {'total_iters': 6}}, self._critic())
        assert isinstance(s, sched.SequentialLR)
        assert s._milestones == [6]

    def test_cosine_warmup_refuses_an_unknown_scheduler_param(self):
        """A call refuses a setting that its scheduler does not take before any work."""
        with pytest.raises(TypeError, match=r"nmi.Training\(scheduler_params=...\) takes no setting `gamma` beside "
                                            r"nmi.Training\(scheduler='cosine_warmup'\)."):
            check_values(settings={'scheduler': 'cosine_warmup', 'scheduler_params': {'gamma': 0.5}})

    def test_unknown_scheduler_raises_with_helpful_message(self):
        """A call refuses a scheduler that the library does not have before any work."""
        with pytest.raises(ValueError, match=r"nmi.Training\(scheduler=...\) must be one of None, 'cosine', 'step', "
                                             r"'plateau' or 'cosine_warmup' or a class. It is 'nonexistent'."):
            check_values(settings={'scheduler': 'nonexistent'})

    def test_decoder_params_included_in_optimizer(self):
        """Decoder parameters (task.py's use case) must be part of the
        optimized parameter set when provided."""
        import torch.nn as nn
        critic = self._critic()
        decoder = nn.Linear(4, 4)
        optimizer, _ = build_optimizer_and_scheduler(
            {'learning_rate': 1e-3}, critic, decoder_x=decoder)
        optimized_ids = {id(p) for group in optimizer.param_groups for p in group['params']}
        assert all(id(p) in optimized_ids for p in decoder.parameters())

    def test_no_decoders_by_default(self):
        """A training without decoders: omitting decoder_x/decoder_y must work
        (they default to None) and not error."""
        critic = self._critic()
        optimizer, _ = build_optimizer_and_scheduler({'learning_rate': 1e-3}, critic)
        n_critic_params = sum(1 for _ in critic.parameters())
        n_optimized = sum(len(g['params']) for g in optimizer.param_groups)
        assert n_optimized == n_critic_params

    def test_lr_head_multiplier_splits_param_groups(self):
        """hybrid critic + learning_rate_factor_head must produce two param groups
        with different learning rates."""
        params = {**DUMMY_EMBEDDING_PARAMS}
        critic = build_critic('hybrid', params)
        optimizer, _ = build_optimizer_and_scheduler(
            {'learning_rate': 1e-3, 'learning_rate_factor_head': 5.0}, critic)
        assert len(optimizer.param_groups) == 2
        lrs = sorted(g['lr'] for g in optimizer.param_groups)
        assert lrs[0] == pytest.approx(1e-3)
        assert lrs[1] == pytest.approx(5e-3)
