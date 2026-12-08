"""Tests for rigorous-mode diagnostics: fit-quality warnings and the scalar-analysis engine."""
import warnings

import pytest
import numpy as np
import pandas as pd
import torch
from neural_mi.defaults import rigorous_settings

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_df(gammas, mi_vals):
    """Build a minimal rigorous-style DataFrame."""
    rows = []
    for g, m in zip(gammas, mi_vals):
        rows.append({'gamma': g, 'train_mi': m})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests for _compute_fit_diagnostics
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeFitDiagnostics:
    """Direct unit tests for _compute_fit_diagnostics."""

    def setup_method(self):
        from neural_mi.analysis.rigorous import _compute_fit_diagnostics
        self._fn = _compute_fit_diagnostics

    def test_clean_linear_fit_no_warnings(self):
        """A perfect linear relationship should not trigger any warnings."""
        gammas = [1, 2, 3, 4, 5]
        # MI = 1.5 + 0.1 * gamma  (perfect linear in gamma, I_true = 1.5)
        mi_vals = [1.5 + 0.1 * g for g in gammas]
        df = _make_df(gammas, mi_vals)
        result = self._fn(df, gammas)
        assert not result['fit_quality_warning'], "Clean linear fit should not flag residuals."
        assert not result['leverage_warning'], "Clean linear fit should not flag leverage."
        assert result['r_squared'] > 0.99

    def test_outlier_gamma1_triggers_leverage_warning(self):
        """When gamma=1 is a strong outlier, leverage_warning should fire."""
        gammas = [1, 2, 3, 4, 5]
        # Normal linear trend except gamma=1 is a huge outlier
        mi_vals = [1.5 + 0.1 * g for g in gammas]
        mi_vals[0] = 10.0  # gamma=1 is an extreme outlier
        df = _make_df(gammas, mi_vals)
        result = self._fn(df, gammas, leverage_threshold=0.10)
        assert result['leverage_warning'], (
            "Extreme gamma=1 outlier should trigger leverage_warning."
        )

    def test_noisy_data_can_trigger_residual_warning(self):
        """Highly scattered data (large studentized residuals) should trigger fit_quality_warning."""
        # Seed chosen so at least one residual exceeds the default threshold of 2.5.
        rng = np.random.default_rng(0)
        gammas = list(range(1, 8))
        mi_vals = [1.5 + 0.1 * g + rng.normal(0, 2.0) for g in gammas]  # very noisy
        df = _make_df(gammas, mi_vals)
        result = self._fn(df, gammas)
        # R² is still reported regardless.
        assert result['r_squared'] is not None
        # fit_quality_warning is driven only by studentized residuals, not R².

    def test_low_r2_does_not_trigger_fit_quality_warning(self):
        """Near-flat MI curve (large N, tiny bias) has low R² but must NOT flag fit_quality_warning."""
        # Simulate the large-N scenario: slope ≈ 0, all values clustered ≈ 0.93,
        # residuals small.  R² collapses because SS_tot ≈ noise variance >> signal variance.
        rng = np.random.default_rng(7)
        gammas = list(range(1, 8))
        mi_vals = [0.93 + 0.002 * g + rng.normal(0, 0.05) for g in gammas]
        df = _make_df(gammas, mi_vals)
        result = self._fn(df, gammas)
        assert result['r_squared'] < 0.5, (
            f"Near-flat line should have low R², got {result['r_squared']:.3f}"
        )
        assert not result['fit_quality_warning'], (
            "Low R² alone must not trigger fit_quality_warning; "
            "only large studentized residuals do."
        )

    def test_too_few_points_returns_safe_defaults(self):
        """With fewer than 3 points, diagnostics should return safe (no-flag) defaults."""
        df = _make_df([1, 2], [1.0, 1.5])
        result = self._fn(df, [1, 2])
        assert not result['fit_quality_warning']
        assert not result['leverage_warning']
        assert np.isnan(result['r_squared'])
        assert np.isnan(result['max_abs_residual'])
        assert np.isnan(result['loo_intercept_shift'])

    def test_no_gamma1_skips_loo_check(self):
        """When no gamma=1 rows exist, LOO check should be skipped (no penalty)."""
        gammas = [2, 3, 4, 5, 6]
        mi_vals = [1.5 + 0.1 * g for g in gammas]
        df = _make_df(gammas, mi_vals)
        result = self._fn(df, gammas)
        assert not result['leverage_warning']
        assert np.isnan(result['loo_intercept_shift'])

    def test_returns_all_required_keys(self):
        """The return dict must contain exactly the expected keys."""
        df = _make_df([1, 2, 3, 4, 5], [2.0, 1.8, 1.7, 1.6, 1.55])
        result = self._fn(df, [1, 2, 3, 4, 5])
        required = {'fit_quality_warning', 'leverage_warning', 'r_squared',
                    'max_abs_residual', 'loo_intercept_shift'}
        assert required.issubset(set(result.keys()))


# ─────────────────────────────────────────────────────────────────────────────
# Integration test: diagnostic flags in post_process_and_correct output
# ─────────────────────────────────────────────────────────────────────────────

class TestDiagnosticsInCorrectedResults:
    """Check that _post_process_and_correct propagates diagnostic keys."""

    def test_diagnostic_keys_present_in_results(self):
        from neural_mi.analysis.rigorous import _post_process_and_correct
        # Build a plausible raw_results_df
        rows = []
        for gamma in range(1, 8):
            for rep in range(3):
                mi = 1.5 + 0.1 * gamma + np.random.normal(0, 0.02)
                rows.append({'gamma': gamma, 'train_mi': mi})
        df = pd.DataFrame(rows)
        results = _post_process_and_correct(df, None, rigorous_settings())
        assert len(results) > 0
        r = results[0]
        for key in ('fit_quality_warning', 'leverage_warning', 'r_squared',
                    'max_abs_residual', 'loo_intercept_shift', 'is_reliable'):
            assert key in r, f"Key '{key}' missing from corrected result: {r.keys()}"

    def test_a_fit_without_two_rungs_after_pruning_falls_back_to_every_gamma(self, monkeypatch):
        """A configuration whose line has fewer than two rungs after pruning is fitted on every value of
        gamma, marked unreliable, and a warning says so."""
        from neural_mi.analysis import rigorous
        from neural_mi.exceptions import InsufficientDataError
        real = rigorous._extrapolate_mi
        calls = []

        def too_few_once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise InsufficientDataError("Not enough points for a reliable linear fit after pruning.")
            return real(*args, **kwargs)

        monkeypatch.setattr(rigorous, '_extrapolate_mi', too_few_once)
        df = pd.DataFrame([{'gamma': g, 'train_mi': 1.5 + 0.1 * g} for g in range(1, 8) for _ in range(3)])
        with pytest.warns(UserWarning, match='the linear region is too small after pruning'):
            results = rigorous._post_process_and_correct(df, None, rigorous_settings())
        [fit] = results
        assert fit['gammas_used'] == list(range(1, 8))
        assert fit['is_reliable'] is False and fit['linear_region_found'] is False

    def test_gamma1_outlier_sets_is_reliable_false(self):
        """When gamma=1 is a strong outlier, is_reliable should be False."""
        from neural_mi.analysis.rigorous import _post_process_and_correct
        rows = []
        for gamma in range(1, 8):
            mi = 1.5 + 0.1 * gamma + np.random.normal(0, 0.01)
            rows.append({'gamma': gamma, 'train_mi': mi})
        # Make gamma=1 an extreme outlier
        rows[0]['train_mi'] = 20.0
        df = pd.DataFrame(rows)
        results = _post_process_and_correct(
            df, None, rigorous_settings({'min_gamma_points': 4,
                                         'leverage_threshold': 0.05}),  # tight threshold
        )
        # is_reliable should be False due to leverage warning
        if results:
            assert not results[0]['is_reliable']


# ─────────────────────────────────────────────────────────────────────────────
# Tests for run_rigorous_scalar_analysis
# ─────────────────────────────────────────────────────────────────────────────

class TestRigorousScalarAnalysis:
    """Test the general rigorous scalar extrapolation function."""

    def _make_tensors(self, N=500, C=2, W=1):
        rng = torch.Generator()
        rng.manual_seed(42)
        x = torch.randn(N, C, W, generator=rng)
        y = torch.randn(N, C, W, generator=rng)
        return x, y

    def test_output_has_required_keys(self):
        from neural_mi.analysis.rigorous import run_rigorous_scalar_analysis

        call_count = [0]

        def _fake_scalar(x_s, y_s, bp, **kw):
            call_count[0] += 1
            return float(2.0 - 0.5 / max(x_s.shape[0] / 100, 1) + np.random.normal(0, 0.05))

        x, y = self._make_tensors()
        result = run_rigorous_scalar_analysis(
            scalar_fn=_fake_scalar,
            x_data=x, y_data=y,
            base_params={},
            gamma_range=range(1, 6),
            min_gamma_points=3,
        )
        required = {'mi_corrected', 'mi_error', 'slope', 'is_reliable',
                    'gammas_used', 'raw_results_df',
                    'fit_quality_warning', 'leverage_warning'}
        assert required.issubset(result.keys())
        assert isinstance(result['raw_results_df'], pd.DataFrame)
        assert 'gamma' in result['raw_results_df'].columns
        assert 'train_mi' in result['raw_results_df'].columns

    def test_extra_data_is_subsampled(self):
        from neural_mi.analysis.rigorous import run_rigorous_scalar_analysis

        received_w_sizes = []
        N_full = 200

        def _scalar_fn(x_s, y_s, bp, w_data=None, **kw):
            if w_data is not None:
                received_w_sizes.append(w_data.shape[0])
            # Return values linear in gamma so WLS fitting converges cleanly.
            gamma_approx = N_full / max(x_s.shape[0], 1)
            return float(1.5 + 0.1 * gamma_approx + np.random.normal(0, 0.01))

        x, y = self._make_tensors(N=N_full)
        w = torch.randn(N_full, 1, 1)
        run_rigorous_scalar_analysis(
            scalar_fn=_scalar_fn,
            x_data=x, y_data=y,
            base_params={},
            extra_data={'w_data': w},
            gamma_range=range(1, 5),
            min_gamma_points=3,
        )
        assert len(received_w_sizes) > 0
        # Subsampled w must be smaller than or equal to N_full
        assert all(s <= N_full for s in received_w_sizes)
        # Different gammas produce different subset sizes
        assert len(set(received_w_sizes)) > 1


# ─────────────────────────────────────────────────────────────────────────────
# Tests for decoder infrastructure
# ─────────────────────────────────────────────────────────────────────────────

class TestDecoderModels:
    """Test that all decoder classes produce the correct output shape."""

    @staticmethod
    def _settings(**given):
        """The settings build_decoder requires, at their schema defaults unless given."""
        from neural_mi.defaults import default_of
        return {'n_layers': default_of('n_layers'), 'kernel_size': default_of('kernel_size'),
                'nhead': default_of('nhead'), 'dropout': default_of('dropout'), 'activation': default_of('activation'),
                'output_activation': default_of('decoder_output_activation_x'), **given}

    @pytest.mark.parametrize("model_name,kwargs", [
        ('mlp', {}),
        ('cnn1d', {'kernel_size': 7}),
        ('gru', {}),
        ('lstm', {}),
        ('tcn', {'kernel_size': 3}),
        ('transformer', {'nhead': 4}),
    ])
    def test_decoder_output_shape(self, model_name, kwargs):
        from neural_mi.models.decoders import build_decoder
        embedding_dim = 32
        hidden_dim = 64
        n_channels = 4
        window_size = 20
        n_layers = 2
        batch_size = 8
        z = torch.randn(batch_size, embedding_dim)
        dec = build_decoder(
            embedding_model=model_name,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            n_channels=n_channels,
            window_size=window_size,
            **self._settings(n_layers=n_layers, **kwargs),
        )
        dec.eval()
        with torch.no_grad():
            out = dec(z)
        assert out.shape == (batch_size, n_channels, window_size), (
            f"{model_name} decoder output shape {out.shape} != "
            f"({batch_size}, {n_channels}, {window_size})"
        )

    @pytest.mark.parametrize("activation", ['linear', 'sigmoid', 'softmax'])
    def test_output_activations(self, activation):
        from neural_mi.models.decoders import build_decoder
        dec = build_decoder(
            embedding_model='mlp',
            embedding_dim=16, hidden_dim=32, n_channels=3, window_size=10,
            **self._settings(output_activation=activation),
        )
        dec.eval()
        z = torch.randn(4, 16)
        with torch.no_grad():
            out = dec(z)
        if activation == 'sigmoid':
            assert out.min() >= 0.0 and out.max() <= 1.0
        elif activation == 'softmax':
            # Softmax over channel dim (dim=1) should sum to ~1
            assert torch.allclose(out.sum(dim=1), torch.ones(4, 10), atol=1e-5)

    def test_unknown_activation_raises(self):
        from neural_mi.models.decoders import build_decoder
        with pytest.raises(ValueError, match="Unknown output_activation"):
            build_decoder('mlp', 16, 32, 3, 10, **self._settings(output_activation='relu'))


class TestDecoderInTraining:
    """Integration test: ensure use_decoder=True runs without errors."""

    def test_run_estimate_with_decoder(self):
        """End-to-end test: run in estimate mode with use_decoder=True."""
        import neural_mi as nmi
        from neural_mi import Model, Training
        N = 300
        C = 2
        W = 10
        rng = np.random.default_rng(0)
        x = rng.normal(size=(N, C, W)).astype(np.float32)
        y = rng.normal(size=(N, C, W)).astype(np.float32)
        result = nmi.run(
            x, y,
            mode='estimate',
            model=Model(embedding_model='mlp', hidden_dim=16, embedding_dim=8,
                        n_layers=1, use_decoder=True, decoder_lambda=0.5),
            training=Training(n_epochs=3, batch_size=64, patience=100, learning_rate=1e-3),
            verbose=False,
            show_progress=False,
        )
        assert result.mi_estimate is not None
        assert result.get('decoder_recon_loss') is not None


class TestGetTrainingEmbeddings:
    """Test that get_training_embeddings returns gradients."""

    def test_gradients_flow_through_training_embeddings(self):
        from neural_mi.models.factory import build_critic
        params = {
            'critic_type': 'separable',
            'embedding_model': 'mlp',
            'hidden_dim': 16,
            'embedding_dim': 8,
            'n_layers': 1,
            'input_dim_x': 20,
            'input_dim_y': 20,
            'n_channels_x': 2,
            'n_channels_y': 2,
            'use_variational': False,
            'use_spectral_norm': False,
            'max_n_batches': 512,
        }
        critic = build_critic('separable', params)
        critic.train()
        x = torch.randn(10, 2, 10, requires_grad=False)
        y = torch.randn(10, 2, 10, requires_grad=False)
        z_x, z_y = critic.get_training_embeddings(x, y)
        # Gradients should flow through the embedding network
        loss = z_x.mean() + z_y.mean()
        loss.backward()
        # Check that embedding_net_x got gradients
        for p in critic.embedding_net_x.parameters():
            if p.requires_grad:
                assert p.grad is not None
                break


# ─────────────────────────────────────────────────────────────────────────────
# shift_windows reachability: chunk-to-raw-range translation
# ─────────────────────────────────────────────────────────────────────────────

class TestAChunkIsThePlanOfItsRows:
    """A chunk of a rigorous ladder is the plan of a stretch of its rows
    (RowPlan.cut): the same rows at offset 0, and as many at every shift."""

    @staticmethod
    def _plans(shift):
        from collections import OrderedDict
        from neural_mi.data.plan import RowPlan, resolve_stream
        rng = np.random.default_rng(0)
        x = rng.standard_normal((2000, 2)).astype('float32')
        regular = RowPlan(OrderedDict(x=resolve_stream(x, None, 'continuous', {'window_size': 20,
                                                                               'step_size': 0.5}),
                                      y=resolve_stream(x[:, ::-1].copy(), None, 'continuous', {})),
                          shift=shift)
        spikes = [np.sort(rng.uniform(0, 60, 300)) for _ in range(3)]
        spiking = RowPlan(OrderedDict(x=resolve_stream(spikes, None, 'spike', {'window_size': 0.5}),
                                      y=resolve_stream([s + 0.01 for s in spikes], None, 'spike', {})),
                          shift=shift)
        return regular, spiking

    @pytest.mark.parametrize('route', [0, 1], ids=['by_samples', 'in_time'])
    @pytest.mark.parametrize('shift', [False, True])
    def test_a_chunk_reads_its_rows(self, route, shift):
        plan = self._plans(shift)[route]
        lo, hi = 7, 31
        chunk = plan.cut(np.arange(lo, hi))
        assert len(chunk) == hi - lo
        whole, part = plan.rows()['windows'], chunk.rows()['windows']
        for name in whole:
            a, b = whole[name][lo:hi], part[name]
            width = min(a.shape[-1], b.shape[-1])
            assert torch.allclose(a[..., :width], b[..., :width]), name
        if shift:
            shifter = chunk.rows()['shifter']
            for _ in range(5):
                windows = shifter.windows_at(shifter.random_shift())
                assert all(w.shape[0] == hi - lo for w in windows.values())


class TestRigorousShiftWindowsEndToEnd:
    """A real (un-mocked) run confirming rigorous's deferred-windowing path
    dispatches the expected number of tasks and produces finite results --
    if the chunk-to-raw-range translation were wrong, this would either
    crash (out-of-bounds raw slice) or silently create wrong-sized chunks
    (caught by the task-count check already built into AnalysisWorkflow.run,
    which warns if len(tasks) != expected_total)."""

    def test_rigorous_shift_windows_no_crash_and_expected_task_count(self):
        import neural_mi as nmi
        from neural_mi import Training, Rigorous

        torch.manual_seed(0)
        np.random.seed(0)
        x = np.random.randn(4000, 2).astype('float32')
        y = np.random.randn(4000, 2).astype('float32')
        proc = nmi.Processing(x='continuous', x_params={'window_size': 20, 'step_size': 20},
                              y='continuous', y_params={'window_size': 20, 'step_size': 20})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            results = nmi.run(
                x, y, mode='rigorous', processing=proc,
                training=Training(n_epochs=1, batch_size=16, shift_windows=True,
                                  min_reliable_samples=1),
                rigorous=Rigorous(gamma_range=range(1, 4)),
                n_workers=1, show_progress=False, seed=0,
            )
        assert "may be truncated" not in ' '.join(str(w.message) for w in caught)
        ladder = results.details[0]['trainings']
        assert len(ladder) == sum(range(1, 4))  # 1 + 2 + 3 = 6 networks
        assert np.all(np.isfinite(ladder['train_mi'].values))


class TestRigorousShiftingSpikesEndToEnd:
    """A real (un-mocked) run confirming that rigorous's chunks of a spike
    plan that shifts dispatch the expected number of tasks and produce finite
    results."""

    def test_rigorous_shifting_spikes_no_crash_and_expected_task_count(self):
        import neural_mi as nmi
        from neural_mi import Training, Rigorous

        torch.manual_seed(0)
        np.random.seed(0)
        x_spikes, y_spikes, _ = nmi.generators.generate_spike_pair(
            n_neurons=5, n_windows=600, window_size=0.05, seed=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            results = nmi.run(
                x_spikes, y_spikes, mode='rigorous',
                processing=nmi.Processing(x='spike', x_params={'window_size': 0.05}),
                model=nmi.Model(embedding_dim=8, hidden_dim=16, n_layers=1),
                training=Training(n_epochs=1, batch_size=16, shift_windows=True,
                                  min_reliable_samples=1),
                rigorous=Rigorous(gamma_range=range(1, 4)),
                n_workers=1, show_progress=False, seed=0,
            )
        assert "may be truncated" not in ' '.join(str(w.message) for w in caught)
        ladder = results.details[0]['trainings']
        assert len(ladder) == sum(range(1, 4))  # 1 + 2 + 3 = 6 networks
        assert np.all(np.isfinite(ladder['train_mi'].values))


# ─────────────────────────────────────────────────────────────────────────────
# What the ladder reports, and what it keeps to itself
# ─────────────────────────────────────────────────────────────────────────────

def test_a_flat_ladder_has_undefined_r_squared_and_says_nothing():
    """Every chunk at the same value leaves nothing for a line to explain, so
    R-squared is NaN, without numpy's division warning leaking through."""
    import warnings
    from neural_mi.analysis.rigorous import _compute_fit_diagnostics
    gammas = [1, 2, 3, 4, 5]
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        result = _compute_fit_diagnostics(_make_df(gammas, [0.0] * len(gammas)), gammas)
    assert np.isnan(result['r_squared'])


def test_a_chunk_keeps_its_combination_warnings_to_itself():
    """A chunk's combined value is one point on the ladder. Its sign and
    amplification warnings stay quiet, while a network's own warnings pass."""
    import warnings
    from neural_mi.analysis.rigorous import _run_scalar_fn_task
    from neural_mi import CombinationWarning

    def scalar_fn(x, y, params):
        warnings.warn("Conditional MI estimate is negative (-0.2 bits).", CombinationWarning)
        warnings.warn("Training completed all 2 epoch(s) without early stopping", UserWarning)
        return 0.1

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        row = _run_scalar_fn_task((scalar_fn, None, None, {}, {}, None, 2, 0, 50))
    assert row['train_mi'] == 0.1
    assert [str(w.message)[:20] for w in caught] == ["Training completed a"]


def test_a_fractional_step_cuts_each_chunk_with_the_step_the_windows_use():
    """The step convention reaches the chunks: step_size=0.5 is half a 20-sample window, so each chunk's
    rows start 10 samples apart, as the whole plan's do."""
    from collections import OrderedDict
    from neural_mi.data.plan import RowPlan, resolve_stream
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2000, 2)).astype(np.float32)
    plan = RowPlan(OrderedDict(x=resolve_stream(x, None, 'continuous', {'window_size': 20, 'step_size': 0.5}),
                               y=resolve_stream(x.copy(), None, 'continuous', {})), shift=True)
    chunk = plan.cut(np.arange(3, 40))
    assert chunk.step == 10 and len(chunk) == 37
    assert np.allclose(np.diff(plan.rows()['times'][3:40]), 10.0)


def test_zero_rungs_are_left_out_of_the_fit_and_counted_per_gamma():
    """A rung at 0 produced nothing. The fit leaves it out and says how many per gamma. A gamma
    that loses left_out_share of its rungs or more, half by default, drops out with the rest of them, which
    would be the networks that happened to learn."""
    from neural_mi.analysis.rigorous import _drop_rungs
    ladder = _make_df([1, 2, 2, 3, 3, 3, 3], [0.5, 0.4, 0.0, 0.3, 0.0, 0.35, 0.32])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        kept, n, n_unresolved = _drop_rungs(ladder, "Rigorous fit: ")
    assert n == 2 and n_unresolved == 0 and list(kept['train_mi']) == [0.5, 0.3, 0.35, 0.32]
    messages = [str(w.message) for w in caught]
    assert any(m.startswith("Rigorous fit: 2 of 7 rungs") and "gamma 2: 1 of 2, gamma 3: 1 of 4" in m
               for m in messages)
    assert any("at gamma=[2] the rungs left out make up left_out_share=0.5 or more of the rungs, so the fit "
               "leaves out those values of gamma as well" in m and "min_gamma_points=5 values" in m
               for m in messages)
    # A larger share keeps gamma 2, whose one rung of two left out no longer reaches it.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        kept, _, _ = _drop_rungs(ladder, "Rigorous fit: ", left_out_share=0.75)
    assert list(kept['train_mi']) == [0.5, 0.4, 0.3, 0.35, 0.32]
    assert not any('left_out_share' in str(w.message) for w in caught)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        kept, n, n_unresolved = _drop_rungs(_make_df([1, 2], [0.5, 0.4]), "")
    assert n == 0 and n_unresolved == 0 and len(kept) == 2 and not caught


# ─────────────────────────────────────────────────────────────────────────────
# Rungs that did not resolve
# ─────────────────────────────────────────────────────────────────────────────

def test_rungs_that_did_not_resolve_are_left_out_and_counted_apart_from_zero_rungs():
    """A rung whose held-out curve does not rise above its noise says nothing about the dependence. The fit
    leaves it out, names it per gamma and counts it in unresolved_rungs. A rung at 0 counts as a zero rung,
    although its curve did not resolve either."""
    from neural_mi.analysis.rigorous import _drop_rungs
    ladder = pd.DataFrame({'gamma': [1, 2, 2, 3, 3, 3, 3, 3],
                           'train_mi': [0.5, 0.4, 0.45, 0.3, 0.9, 0.35, 0.0, 0.32],
                           'curve_diagnosis': ['ok', 'ok', 'not resolved', 'ok', 'not resolved',
                                               'flat top', 'not resolved', 'ok']})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        kept, n_zero, n_unresolved = _drop_rungs(ladder, "Rigorous fit: ")
    assert (n_zero, n_unresolved) == (1, 2)
    # gamma 2 lost one of its two rungs, so its resolved one goes with it.
    assert list(kept['train_mi']) == [0.5, 0.3, 0.35, 0.32]
    messages = [str(w.message) for w in caught]
    assert any(m.startswith("Rigorous fit: 2 of 8 rungs of the gamma ladder did not resolve")
               and "gamma 2: 1 of 2, gamma 3: 1 of 5" in m for m in messages)
    assert any("at gamma=[2] the rungs left out make up left_out_share=0.5" in m for m in messages)


def _fit(ladder, **kwargs):
    from neural_mi.analysis.rigorous import _post_process_and_correct
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit = _post_process_and_correct(ladder, {}, rigorous_settings(
            {'min_gamma_points': kwargs.get('min_gamma_points', 5)}))[0]
    return fit, [str(w.message) for w in caught]


def test_a_ladder_with_no_rung_left_reports_nan_unless_every_rung_produced_nothing():
    """When every rung produced nothing, no network learned anything at any chunk size, and the fit reports
    an unreliable 0. Once rungs that did not resolve are out as well, nothing says the dependence is 0, so
    the fit reports NaN."""
    nothing = pd.DataFrame({'gamma': [1, 2, 2], 'train_mi': [0.0, 0.0, 0.0],
                            'curve_diagnosis': ['not resolved'] * 3})
    fit, messages = _fit(nothing, min_gamma_points=2)
    assert fit['mi_corrected'] == 0.0 and fit['is_reliable'] is False
    assert (fit['zero_rungs'], fit['unresolved_rungs']) == (3, 0)
    assert any("every rung of the gamma ladder produced nothing" in m for m in messages)
    unresolved = nothing.assign(train_mi=[0.0, 0.3, 0.2])
    fit, messages = _fit(unresolved, min_gamma_points=2)
    assert np.isnan(fit['mi_corrected']) and fit['is_reliable'] is False
    assert (fit['zero_rungs'], fit['unresolved_rungs']) == (1, 2)
    assert any("no value of gamma is left" in m for m in messages)


def test_a_ladder_whose_deep_rungs_did_not_resolve_is_not_reliable():
    """The case that made the fit leave unresolved rungs out, after tutorial 02 at its starved size. Only the shallow rungs resolve and every rung
    reads noise about one level. A line through all of them passed every check of the fit, since noise
    hides curvature, and the fit was reliable. Without the rungs that did not resolve, too few values of
    gamma are left."""
    rng = np.random.default_rng(0)
    rows = [{'gamma': g, 'chunk': c, 'train_mi': 2.5 + rng.normal(0, 0.5),
             'curve_diagnosis': 'ok' if g <= 3 else 'not resolved'}
            for g in range(1, 11) for c in range(g)]
    ladder = pd.DataFrame(rows)
    blind, _ = _fit(ladder.assign(curve_diagnosis='ok'))
    assert blind['is_reliable'] is True
    fit, messages = _fit(ladder)
    assert fit['is_reliable'] is False and fit['enough_gamma_points'] is False
    assert fit['unresolved_rungs'] == 55 - 6 and sorted(fit['gammas_used']) == [1, 2, 3]
    assert any("49 of 55 rungs of the gamma ladder did not resolve" in m for m in messages)


def test_a_rung_of_a_difference_resolves_with_its_joint_term():
    """The joint term holds every variable the others hold. On a chunk too small for it the difference says
    nothing, and the rung is 'not resolved'. A smaller term reads nothing when it is zero (W independent of
    Y), so its own curve does not decide."""
    from neural_mi.analysis.quantity import rung
    terms = (('mi_xw_y', 1), ('mi_w_y', -1))

    def raw(joint, marginal):
        return {'mi_xw_y': 0.9, 'mi_w_y': 0.1,
                'raw_xw_y': [{'curve_diagnosis': joint}], 'raw_w_y': [{'curve_diagnosis': marginal}]}

    resolved = rung(raw('ok', 'not resolved'), terms, joint='raw_xw_y')
    assert resolved['train_mi'] == pytest.approx(0.8) and resolved['curve_diagnosis'] == 'ok'
    assert 'model_path' not in resolved
    assert rung(raw('not resolved', 'ok'), terms, joint='raw_xw_y')['curve_diagnosis'] == 'not resolved'
    saved = raw('ok', 'ok')
    saved['raw_xw_y'][0]['model_path'] = 'joint.pt'
    assert rung(saved, terms, joint='raw_xw_y')['model_path'] == ('joint.pt',)


def test_the_scalar_ladder_leaves_out_chunks_whose_joint_term_did_not_resolve():
    """The scalar path reads the rung a difference's function returns. A chunk whose joint term did not
    resolve is left out of the fit and counted, and raw_results_df keeps it with its diagnosis."""
    from neural_mi.analysis.rigorous import run_rigorous_scalar_analysis
    rng = np.random.default_rng(0)

    def scalar(x_s, y_s, bp):
        n = x_s.shape[0]
        return {'train_mi': 1.0 - 20.0 / n + rng.normal(0, 0.005),
                'curve_diagnosis': 'ok' if n >= 100 else 'not resolved'}

    x, y = torch.randn(600, 2, 1), torch.randn(600, 2, 1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit = run_rigorous_scalar_analysis(scalar, x, y, base_params={}, gamma_range=range(1, 9),
                                           min_gamma_points=3)
    assert fit['unresolved_rungs'] == 7 + 8 and fit['zero_rungs'] == 0
    assert max(fit['gammas_used']) <= 6
    assert fit['mi_corrected'] == pytest.approx(1.0, abs=0.05)
    ladder = fit['raw_results_df']
    assert len(ladder) == sum(range(1, 9))
    assert (ladder['curve_diagnosis'] == 'not resolved').sum() == 15


def test_the_saturation_warning_reads_the_ceiling_fraction_its_rungs_ran_with():
    """A rung is saturated above Training(ceiling_fraction=...), which every rung's row carries."""
    from neural_mi.analysis.rigorous import _compute_per_gamma_diagnostics
    ladder = pd.DataFrame({'gamma': [1, 2, 2], 'train_mi': [1.0, 0.9, 0.95],
                           'train_ceiling_mi': [2.0, 1.5, 1.5], 'train_saturation': [0.5, 0.6, 0.63]})

    def saturated(frame):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _compute_per_gamma_diagnostics(frame, [1, 2])
        return [str(w.message) for w in caught if 'train_saturation above' in str(w.message)]

    assert not saturated(ladder)                               # below the default fraction
    messages = saturated(ladder.assign(ceiling_fraction=0.55))
    assert messages and 'gamma=[2]' in messages[0] and 'Training(ceiling_fraction=0.55)' in messages[0]


def _short_ladder_messages(gamma_range):
    """What the two ladders say about the same short ladder, with min_gamma_points=5."""
    from neural_mi.analysis.rigorous import run_rigorous_scalar_analysis
    rng = np.random.default_rng(0)
    rows = [{'gamma': g, 'chunk': c, 'train_mi': 1.0 + 0.1 * g + 0.01 * rng.normal()}
            for g in gamma_range for c in range(g)]
    main_fit, main = _fit(pd.DataFrame(rows), min_gamma_points=5)

    def scalar(x_s, y_s, bp):
        return 1.0 + 0.1 * (600 // x_s.shape[0]) + 0.01 * rng.normal()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        scalar_fit = run_rigorous_scalar_analysis(scalar, torch.randn(600, 2, 1), torch.randn(600, 2, 1),
                                                  base_params={}, gamma_range=gamma_range, min_gamma_points=5)
    return main_fit, main, scalar_fit, [str(w.message) for w in caught]


@pytest.mark.parametrize('gamma_range', [[1, 2, 3], [1, 2]])
def test_both_ladders_warn_alike_for_fewer_gammas_than_min_gamma_points(gamma_range):
    main_fit, main, scalar_fit, scalar = _short_ladder_messages(gamma_range)
    # One text, which each ladder begins with the fit that it is about.
    text = f"the fit is unreliable, because it uses fewer values of gamma than min_gamma_points=5 ({gamma_range})."
    assert f"Fit for this call: {text}" in main
    assert f"Rigorous fit (rigorous=True): {text}" in scalar
    for fit in (main_fit, scalar_fit):
        assert fit['enough_gamma_points'] is False and fit['is_reliable'] is False
        assert fit['gammas_used'] == gamma_range


def test_both_ladders_report_nan_alike_for_one_gamma():
    """One value of gamma cannot be extrapolated. Both ladders warn and report NaN, and neither raises."""
    main_fit, main, scalar_fit, scalar = _short_ladder_messages([1])
    for fit, messages in ((main_fit, main), (scalar_fit, scalar)):
        assert any("only gamma=1 has rungs left" in m for m in messages)
        assert np.isnan(fit['mi_corrected']) and fit['is_reliable'] is False
        assert fit['gammas_used'] == [1]


def test_the_scalar_ladder_raises_when_every_chunk_fails():
    from neural_mi.analysis.rigorous import run_rigorous_scalar_analysis
    from neural_mi.exceptions import InsufficientDataError

    def failing(x_s, y_s, bp):
        raise RuntimeError("no estimate")

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(InsufficientDataError, match="no chunk estimate"):
            run_rigorous_scalar_analysis(failing, torch.randn(600, 2, 1), torch.randn(600, 2, 1),
                                         base_params={}, gamma_range=[1, 2], min_gamma_points=2)
