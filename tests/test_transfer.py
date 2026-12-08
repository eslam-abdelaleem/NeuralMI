# tests/test_transfer.py
"""Tests for the transfer entropy analysis mode."""
import warnings

import pytest
import numpy as np
import torch
import neural_mi as nmi
from neural_mi import Rigorous
from neural_mi import Model, Training, Transfer, Output
from neural_mi.data.offsets import build_rows
from neural_mi.analysis.quantity import te_spec


def _build_te_arrays(x, y, history_window, prediction_horizon=1, stride=1):
    """X's and Y's pasts and Y's future as transfer entropy builds them, through the one builder."""
    joint, y_future, y_past, _ = build_rows({'x': x, 'y': y}, te_spec(history_window, prediction_horizon),
                                            stride=stride)
    n_x = np.shape(x)[1]
    return joint[:, :n_x], y_past, y_future

# Minimal model/training configs for fast tests
_MODEL = Model(embedding_dim=4, hidden_dim=16, n_layers=1)
_TRAINING = Training(n_epochs=3, learning_rate=1e-3, batch_size=64, patience=2)

N = 300  # time samples
H = 10   # history_window


class TestBuildTeArrays:
    """The rows transfer entropy builds from its spec (te_spec)."""

    def test_output_shapes(self):
        x = np.random.randn(N, 2)
        y = np.random.randn(N, 3)
        x_past, y_past, y_future = _build_te_arrays(x, y, history_window=H, prediction_horizon=1)
        # n_valid = T - H - h + 1: all valid starting positions i where
        # history [i, i+H) and future [i+H, i+H+h) both fit within [0, T).
        n_valid = N - H - 1 + 1  # = N - H = 290
        assert x_past.shape == (n_valid, 2, H)
        assert y_past.shape == (n_valid, 3, H)
        assert y_future.shape == (n_valid, 3, 1)

    def test_tensors_returned(self):
        x = np.random.randn(N, 1)
        y = np.random.randn(N, 1)
        x_past, y_past, y_future = _build_te_arrays(x, y, history_window=H)
        assert isinstance(x_past, torch.Tensor)
        assert isinstance(y_past, torch.Tensor)
        assert isinstance(y_future, torch.Tensor)

    def test_prediction_horizon(self):
        x = np.random.randn(N, 1)
        y = np.random.randn(N, 1)
        h = 1
        x_past, _, y_future = _build_te_arrays(x, y, history_window=H, prediction_horizon=h)
        n_valid = N - H - h + 1  # correct: T - H - h + 1 valid windows
        assert x_past.shape[0] == n_valid


class TestTransferEntropy:
    """Integration tests for the mode='transfer' dispatch."""

    def test_te_returns_results_object(self):
        x = np.random.randn(N, 1)
        y = np.random.randn(N, 1)
        results = nmi.run(
            x, y,
            mode='transfer',
            transfer=Transfer(history_window=H, prediction_horizon=1),
            model=_MODEL, training=_TRAINING,
            n_workers=1,
        )
        assert results is not None
        assert results.mode == 'transfer'
        assert results.mi_estimate is not None
        assert isinstance(results.mi_estimate, float)
        assert np.isfinite(results.mi_estimate)

    def test_te_details_keys(self):
        x = np.random.randn(N, 1)
        y = np.random.randn(N, 1)
        results = nmi.run(
            x, y,
            mode='transfer',
            transfer=Transfer(history_window=H),
            model=_MODEL, training=_TRAINING,
            n_workers=1,
        )
        assert 'i_xypast_yfuture_mean' in results.dataframe.columns
        assert 'i_ypast_yfuture_mean' in results.dataframe.columns
        assert results.get('n_samples') > 0

    def test_te_estimate_equals_difference(self):
        """TE is the difference of its components, reported as 0 when that comes
        out negative, with the measured difference kept as mi_raw."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((N, 1))
        y = rng.standard_normal((N, 1))
        results = nmi.run(
            x, y,
            mode='transfer',
            transfer=Transfer(history_window=H),
            model=_MODEL, training=_TRAINING,
            n_workers=1,
        )
        expected = (results.get('i_xypast_yfuture_mean')
                    - results.get('i_ypast_yfuture_mean'))
        assert results.runs['mi_raw'].iloc[0] == pytest.approx(expected, abs=1e-6)
        assert results.mi_estimate == pytest.approx(max(expected, 0.0), abs=1e-6)

    def test_return_embeddings_is_refused(self):
        """No single network of the two describes the transfer entropy."""
        x = np.random.randn(N, 1)
        y = np.random.randn(N, 1)
        with pytest.raises(ValueError, match="not available for mode='transfer'"):
            nmi.run(x, y, mode='transfer', transfer=Transfer(history_window=H, bidirectional=True),
                    model=_MODEL, training=_TRAINING, output=Output(return_embeddings=True),
                    n_workers=1)

    def test_te_missing_history_window_raises(self):
        """mode='transfer' without history_window should raise ValueError."""
        x = np.random.randn(N, 1)
        y = np.random.randn(N, 1)
        with pytest.raises((ValueError, TypeError)):
            nmi.run(
                x, y,
                mode='transfer',   # no Transfer config -> history_window missing
                model=_MODEL, training=_TRAINING,
                n_workers=1,
            )


class _SharedLatentTripleOracle:
    """Z_t=phi*Z_{t-1}+eta; X_t=a*Z_t+eps_x; Y_t=b*Z_t+eps_y; W_t=c*Z_t+eps_w.

    All three driven by one shared latent, so conditioning on W's history
    should explain away most of TE(X->Y) -- X's predictive power on Y comes
    entirely through Z, and W is an equally good proxy for Z.
    """

    def __init__(self, phi=0.85, a=1.0, b=1.0, c=1.0, sx=0.5, sy=0.5, sw=0.5):
        self.phi = phi
        self._loadings = {'x': a, 'y': b, 'w': c}
        self._noises = {'x': sx, 'y': sy, 'w': sw}

    def _cz(self, h):
        return (self.phi ** abs(h)) / (1 - self.phi ** 2)

    def _cov_entry(self, var_i, off_i, var_j, off_j):
        h = off_j - off_i
        v = self._loadings[var_i] * self._loadings[var_j] * self._cz(h)
        if var_i == var_j and h == 0:
            v += self._noises[var_i] ** 2
        return v

    def _cov_matrix(self, spec):
        n = len(spec)
        M = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                M[i, j] = self._cov_entry(spec[i][0], spec[i][1], spec[j][0], spec[j][1])
        return M

    def mi_bits(self, spec_a, spec_b):
        joint = self._cov_matrix(spec_a + spec_b)
        ca = self._cov_matrix(spec_a)
        cb = self._cov_matrix(spec_b)
        _, ld_j = np.linalg.slogdet(joint)
        _, ld_a = np.linalg.slogdet(ca)
        _, ld_b = np.linalg.slogdet(cb)
        return float((ld_a + ld_b - ld_j) / (2 * np.log(2)))

    def cond_mi_bits(self, spec_a, spec_b, spec_c):
        """I(A;B|C) = I(A,C;B) - I(C;B)."""
        return self.mi_bits(spec_a + spec_c, spec_b) - self.mi_bits(spec_c, spec_b)

    def te_exact(self, k):
        return self.cond_mi_bits([('x', s) for s in range(-k, 0)], [('y', 0)],
                                  [('y', s) for s in range(-k, 0)])

    def cte_exact(self, k):
        """Conditional TE(X->Y|W)."""
        return self.cond_mi_bits([('x', s) for s in range(-k, 0)], [('y', 0)],
                                  [('y', s) for s in range(-k, 0)] + [('w', s) for s in range(-k, 0)])

    def sample(self, T, seed=0, burn=200):
        rng = np.random.default_rng(seed)
        z, Z = 0.0, np.zeros(T + burn)
        for t in range(T + burn):
            z = self.phi * z + rng.normal()
            Z[t] = z
        Z = Z[burn:]
        x = (self._loadings['x'] * Z + self._noises['x'] * rng.normal(size=T)).astype(np.float32)
        y = (self._loadings['y'] * Z + self._noises['y'] * rng.normal(size=T)).astype(np.float32)
        w = (self._loadings['w'] * Z + self._noises['w'] * rng.normal(size=T)).astype(np.float32)
        return x.reshape(-1, 1), y.reshape(-1, 1), w.reshape(-1, 1)


class TestConditionalTransferEntropy:
    """Tests for Transfer's w_data extension (conditional TE)."""

    def test_w_data_none_is_regression_safe(self):
        """Omitting w_data (or passing None explicitly) must reproduce exactly
        the same result as before this parameter existed -- same seed, same
        everything else."""
        x = np.random.randn(N, 1).astype(np.float32)
        y = np.random.randn(N, 1).astype(np.float32)
        r_default = nmi.run(x, y, mode='transfer', transfer=Transfer(history_window=H),
                            model=_MODEL, training=_TRAINING, n_workers=1, seed=7,
                            show_progress=False)
        r_explicit_none = nmi.run(x, y, mode='transfer',
                                  transfer=Transfer(history_window=H, w_data=None),
                                  model=_MODEL, training=_TRAINING, n_workers=1, seed=7,
                                  show_progress=False)
        assert r_default.mi_estimate == r_explicit_none.mi_estimate

    def test_w_past_joins_the_conditioning_set_of_the_pair(self):
        """A is the source's past alone and C the target's past followed by W's, each part on the same
        window of rows, so the joint term reads the pair (A, C) and the conditioning term C."""
        x = np.random.randn(N, 2)
        y = np.random.randn(N, 3)
        w = np.random.randn(N, 1)
        source, _, conditioning, _ = build_rows({'x': x, 'y': y, 'w': w},
                                                te_spec(H, conditioned_on_w=True))
        assert source.shape == (N - H, 2, H)
        assert conditioning.shape == (N - H, 3 + 1, H)
        row = 7                                           # its past is the samples [row, row + H)
        as_rows = lambda a: torch.as_tensor(a[row:row + H].T, dtype=torch.float32)
        assert torch.equal(source[row], as_rows(x))
        assert torch.equal(conditioning[row], torch.cat([as_rows(y), as_rows(w)]))

    def test_w_data_joins_the_conditioning_set(self, monkeypatch):
        """W's past joins the conditioning set: the joint term's pair is (X's past, Y's and W's past)."""
        from neural_mi.analysis import task as task_module
        build, channels = task_module.build_critic, []

        def spy(critic_type, params, custom_cls=None):
            channels.append(params.get('n_channels_x'))
            return build(critic_type, params, custom_cls)
        monkeypatch.setattr(task_module, 'build_critic', spy)
        oracle = _SharedLatentTripleOracle()
        x, y, w = oracle.sample(600, seed=1)
        for w_data in (None, w):
            nmi.run(x, y, mode='transfer', transfer=Transfer(history_window=5, w_data=w_data),
                    model=_MODEL, training=_TRAINING, n_workers=1, seed=0, show_progress=False)
        pairs = sorted({c for c in channels if isinstance(c, tuple)})
        assert pairs == [(x.shape[1], y.shape[1]), (x.shape[1], y.shape[1] + w.shape[1])]

    @pytest.mark.slow
    def test_conditional_te_explains_away_shared_latent(self):
        """W driven by the same latent as X should explain away most of
        TE(X->Y) -- checked at the exact level (always true) and, loosely,
        at the estimated level (conditional-MI-family quantities are known
        to be a fragile, small-residual estimation target, see THEORY.md
        and the amplification-factor discussion, so this is a qualitative
        direction check, not a tight numeric match)."""
        k = 5
        oracle = _SharedLatentTripleOracle()
        te_exact = oracle.te_exact(k)
        cte_exact = oracle.cte_exact(k)
        assert cte_exact < te_exact * 0.5  # exact-math sanity check on the oracle itself

        x, y, w = oracle.sample(6000, seed=2)
        r_te = nmi.run(x, y, mode='transfer', transfer=Transfer(history_window=k),
                       n_workers=1, seed=0, show_progress=False)
        r_cte = nmi.run(x, y, mode='transfer', transfer=Transfer(history_window=k, w_data=w),
                        n_workers=1, seed=0, show_progress=False)
        # Both should be non-negative-ish (small negative noise is expected,
        # per THEORY.md's TE-is-a-difference discussion) and CTE should come
        # in below plain TE, matching the exact-math direction above.
        assert r_te.mi_estimate > -0.2
        assert r_cte.mi_estimate < r_te.mi_estimate + 0.2

    def test_conditional_te_rigorous_runs(self):
        """rigorous=True accepts w_data. The histories of W join the plan that the ladder cuts, so every rung
        conditions on W."""
        oracle = _SharedLatentTripleOracle()
        x, y, w = oracle.sample(1500, seed=3)
        r = nmi.run(x, y, mode='transfer',
                   transfer=Transfer(history_window=5, w_data=w), rigorous=Rigorous(gamma_range=range(1, 4)),
                   model=_MODEL, training=_TRAINING, n_workers=1, show_progress=False)
        assert r.runs['n_tasks_created'].iloc[0] == 6      # gamma 1 to 3, every subset with W


def test_directionality_index_rule():
    import math
    from neural_mi.analysis.quantity import directionality_index
    assert math.isnan(directionality_index(math.nan, 0.5))
    assert math.isnan(directionality_index(0.5, math.nan))
    assert directionality_index(0.0, 0.0) == 0.0
    assert directionality_index(0.3, 0.1) == pytest.approx(0.5)
    assert directionality_index(0.0, 0.2) == pytest.approx(-1.0)


def test_a_failed_reverse_direction_is_counted_apart(monkeypatch):
    """With bidirectional=True a repeat whose reverse direction failed has no te_yx. n_failed counts the repeats
    of the value from X to Y, and n_failed_repeats_reverse those of the reverse direction."""
    import neural_mi.analysis.runner as runner
    from neural_mi.exceptions import TrainingError
    from neural_mi.training.trainer import Trainer
    real_task, real_train, state = runner.run_training_task, Trainer.train, {'fail': False}

    def task(t):
        # The network of one term of the reverse direction in the second repeat fails to train.
        state['fail'] = t.labels.get('component') == 'i_yxpast_xfuture' and t.run_id == 1
        return real_task(t)

    def train(self, dataset, settings):
        if state['fail']:
            raise TrainingError("Training aborted: the test stops this network.")
        return real_train(self, dataset, settings)

    monkeypatch.setattr(runner, 'run_training_task', task)
    monkeypatch.setattr(Trainer, 'train', train)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 1))
    y = np.roll(x, 1, axis=0) + 0.5 * rng.standard_normal((300, 1))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.run(x, y, mode='transfer', transfer=nmi.Transfer(history_window=2, bidirectional=True),
                         sweep_grid={'run_id': [0, 1]}, model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                         training=nmi.Training(n_epochs=1, batch_size=64), n_workers=1, show_progress=False, seed=0)
    row = result.dataframe.iloc[0]
    assert row['n_failed'] == 0 and row['n_failed_repeats_reverse'] == 1
    assert result.runs['te_yx'].isna().sum() == 1
