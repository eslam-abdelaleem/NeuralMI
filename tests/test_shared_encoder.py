# tests/test_shared_encoder.py
"""Tests for shared-encoder (siamese) networks."""
import pytest
import neural_mi as nmi
from neural_mi import Model, Training
from neural_mi.models.factory import build_critic

# Minimal fully-populated params for build_critic()
_BUILD = {
    'use_variational': False,
    'encoder': 'mlp',
    'hidden_dim': 8,
    'n_layers': 1,
    'embedding_dim': 4,
    'max_rows_at_once': 512,
    'input_dim_x': 6,
    'input_dim_y': 6,
    'n_channels_x': 6,
    'n_channels_y': 6,
}

# The groups of settings of the tests below that run a call.
_MODEL = Model(embedding_dim=4, hidden_dim=8, n_layers=1)
_TRAINING = Training(max_epochs=1, learning_rate=1e-4, batch_size=8, patience=1)


# ---------------------------------------------------------------------------
# Shared-encoder weight tests
# ---------------------------------------------------------------------------

def test_shared_encoder_same_object():
    """use_shared_encoder=True: SeparableCritic.net_x is net_y."""
    params = {**_BUILD, 'use_shared_encoder': True}
    critic = build_critic('separable', params)
    assert critic.embedding_net_x is critic.embedding_net_y, (
        "Expected the same embedding network instance for both X and Y."
    )


def test_independent_encoders_different_objects():
    """use_shared_encoder=False (default): net_x and net_y are different objects."""
    params = {**_BUILD, 'use_shared_encoder': False}
    critic = build_critic('separable', params)
    assert critic.embedding_net_x is not critic.embedding_net_y, (
        "Expected independent embedding networks for X and Y."
    )


def test_shared_encoder_half_parameters():
    """use_shared_encoder=True should produce roughly half the parameters."""
    p_shared = {**_BUILD, 'use_shared_encoder': True}
    p_indep = {**_BUILD, 'use_shared_encoder': False}
    n_shared = sum(p.numel() for p in build_critic('separable', p_shared).parameters())
    n_indep = sum(p.numel() for p in build_critic('separable', p_indep).parameters())
    # Shared encoder uses one network instead of two — ratio should be close to ~0.5
    ratio = n_shared / n_indep
    assert ratio < 0.75, (
        f"Expected shared encoder to use < 75% of independent params, got ratio={ratio:.2f}"
    )


# ---------------------------------------------------------------------------
# Guard: use_shared_encoder=True + critic='concat'
# ---------------------------------------------------------------------------

def test_shared_encoder_under_the_concat_critic_is_ignored_with_a_warning():
    """The concat critic builds no encoder to share, so use_shared_encoder=True has no effect: the
    settings warning says so before any work, and the critic builds as without it."""
    from neural_mi import Model
    from neural_mi.models.critics import ConcatCritic
    from neural_mi.validation import warn_ineffective_settings
    with pytest.warns(UserWarning, match="use_shared_encoder.*builds no encoder"):
        warn_ineffective_settings('estimate', Model(critic='concat', use_shared_encoder=True), None)
    assert isinstance(build_critic('concat', {**_BUILD, 'use_shared_encoder': True}), ConcatCritic)


def test_the_hybrid_critic_shares_one_encoder():
    """use_shared_encoder=True with critic='hybrid' gives both sides one encoder."""
    critic = build_critic('hybrid', {**_BUILD, 'use_shared_encoder': True})
    assert critic.embedding_net_y is critic.embedding_net_x


# ---------------------------------------------------------------------------
# A call with a shared encoder
# ---------------------------------------------------------------------------

def test_run_shared_encoder_shortcut():
    """Model(use_shared_encoder=True) should build a siamese critic without error."""
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=200, dim=4, mi=0.5)
    results = nmi.mi(
        x, y, model=Model(embedding_dim=4, hidden_dim=8, n_layers=1, use_shared_encoder=True), training=_TRAINING,
        n_workers=1)
    assert isinstance(results.estimate, float)
