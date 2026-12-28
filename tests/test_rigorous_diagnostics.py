"""Tests for the rigorous correction: the gamma ladder of every quantity (ladder) and its fit (fit_ladder)."""
import warnings

import pytest
import numpy as np
import pandas as pd
import torch
import neural_mi as nmi
from neural_mi import Rigorous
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
        from neural_mi.analysis.ladder import _compute_fit_diagnostics
        # The thresholds of the fit, resolved as a call resolves them.
        settings = rigorous_settings()

        def fn(group, n_chunks_used, **given):
            thresholds = {name: given.get(name, settings[name]) for name in ('warn_residual_above',
                                                                                'warn_leverage_above')}
            return _compute_fit_diagnostics(group, n_chunks_used, **thresholds)
        self._fn = fn

    def test_clean_linear_fit_no_warnings(self):
        """A perfect linear relationship should not trigger any warnings."""
        gammas = [1, 2, 3, 4, 5]
        # MI = 1.5 + 0.1 * gamma  (perfect linear in gamma, I_true = 1.5)
        mi_vals = [1.5 + 0.1 * g for g in gammas]
        df = _make_df(gammas, mi_vals)
        result = self._fn(df, gammas)
        assert not result['has_large_residual'], "Clean linear fit should not flag residuals."
        assert not result['has_high_leverage'], "Clean linear fit should not flag leverage."
        assert result['r_squared'] > 0.99

    def test_outlier_gamma1_triggers_leverage_warning(self):
        """When gamma=1 is a strong outlier, has_high_leverage should fire."""
        gammas = [1, 2, 3, 4, 5]
        # Normal linear trend except gamma=1 is a huge outlier
        mi_vals = [1.5 + 0.1 * g for g in gammas]
        mi_vals[0] = 10.0  # gamma=1 is an extreme outlier
        df = _make_df(gammas, mi_vals)
        result = self._fn(df, gammas, warn_leverage_above=0.10)
        assert result['has_high_leverage'], (
            "Extreme gamma=1 outlier should trigger has_high_leverage."
        )

    def test_a_rung_far_from_the_line_sets_the_residual_flag(self):
        """One rung far from the line of the others has a large studentized residual. The same ladder with that
        rung on the line has none."""
        gammas = list(range(1, 9))
        scatter = [0.01, -0.01, 0.02, -0.02, 0.0, 0.01, -0.01, 0.02]
        on_the_line = [1.5 + 0.1 * g + e for g, e in zip(gammas, scatter)]
        result = self._fn(_make_df(gammas, on_the_line), gammas)
        assert not result['has_large_residual'] and result['max_residual'] < 2.5
        with_an_outlier = list(on_the_line)
        with_an_outlier[4] += 1.0
        result = self._fn(_make_df(gammas, with_an_outlier), gammas)
        assert result['has_large_residual'] and result['max_residual'] > 2.5

    @pytest.mark.parametrize('rows_of_gamma', [
        {g: 1 for g in range(1, 8)},                 # one rung for each gamma
        {g: g for g in range(1, 6)},                 # the ladder of a call: gamma rungs at each gamma
        {g: g for g in range(1, 11)},                # the default range of gamma
        {1: 1, 2: 1, 3: 3, 4: 2, 5: 5, 7: 4},        # rungs and a value of gamma left out of the fit
    ])
    def test_the_largest_residual_is_the_externally_studentized_residual_of_the_weighted_fit(self, rows_of_gamma):
        """``max_residual`` is the largest externally studentized residual of the weighted fit, as the influence
        measures of statsmodels give it for the ordinary fit of the rows scaled by the roots of their weights."""
        import statsmodels.api as sm
        from statsmodels.stats.outliers_influence import OLSInfluence
        rng = np.random.default_rng(3)
        for _ in range(20):
            gammas = np.array([g for g, n in rows_of_gamma.items() for _ in range(n)], dtype=float)
            values = 1.0 + 0.05 * gammas + rng.normal(0, 0.05, len(gammas))
            result = self._fn(_make_df(gammas, values), sorted(rows_of_gamma))
            root = np.sqrt(np.array([1 / rows_of_gamma[int(g)] for g in gammas]))
            scaled = sm.OLS(root * values, np.column_stack([root, root * gammas])).fit()
            reference = np.max(np.abs(OLSInfluence(scaled).resid_studentized_external))
            assert result['max_residual'] == pytest.approx(reference, rel=1e-6)
            assert result['has_large_residual'] == (reference > 2.5)

    def test_a_line_through_every_rung_has_a_residual_of_zero(self):
        """A ladder that lies on its line leaves only the rounding of the fit as residuals. The value is then close
        to 0, far below the threshold, and the fit says nothing."""
        gammas = [1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            result = self._fn(_make_df(gammas, [1.5 + 0.1 * g for g in gammas]), [1, 2, 3, 4])
        assert result['max_residual'] == pytest.approx(0.0, abs=1e-2) and not result['has_large_residual']

    def test_a_fit_with_one_residual_degree_of_freedom_has_no_studentized_residual(self):
        """The fit without one rung needs a residual degree of freedom of its own. Three rungs leave none, so the
        residual is NaN and the flag is off."""
        result = self._fn(_make_df([1, 2, 3], [1.0, 1.3, 1.2]), [1, 2, 3])
        assert np.isnan(result['max_residual']) and not result['has_large_residual']

    def test_the_leverage_is_the_shift_of_the_intercept_without_gamma_1(self):
        """The leverage is the relative shift of the intercept when the rungs at gamma=1 are left out. The second fit
        takes the weights of the rows that are left."""
        import statsmodels.api as sm
        gammas = np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4], dtype=float)
        values = np.array([2.0, 1.72, 1.68, 1.61, 1.58, 1.6, 1.52, 1.49, 1.5, 1.51])

        def intercept(keep):
            counts = {g: int((gammas[keep] == g).sum()) for g in set(gammas[keep])}
            weights = np.array([1 / counts[g] for g in gammas[keep]])
            return sm.WLS(values[keep], sm.add_constant(gammas[keep]), weights=weights).fit().params[0]

        whole, without = intercept(gammas > 0), intercept(gammas > 1)
        result = self._fn(_make_df(gammas, values), [1, 2, 3, 4])
        assert result['leverage'] == pytest.approx(abs(whole - without) / (abs(whole) + 1e-8))

    def test_the_leverage_check_needs_two_values_of_gamma_without_gamma_1(self):
        """A line needs two values of gamma. With the rungs at gamma 1, 2 and 2 the rows without gamma=1 hold one
        value, so the check is skipped: the leverage is NaN and the flag is off."""
        result = self._fn(_make_df([1, 2, 2], [1.00, 0.99, 0.99]), [1, 2])
        assert np.isnan(result['leverage']) and not result['has_high_leverage']
        result = self._fn(_make_df([1, 2, 2, 2], [1.00, 0.99, 0.99, 0.98]), [1, 2])
        assert np.isnan(result['leverage']) and not result['has_high_leverage']

    def test_low_r2_does_not_trigger_fit_quality_warning(self):
        """Near-flat MI curve (large N, tiny bias) has low R² but must NOT flag has_large_residual."""
        # Simulate the large-N scenario: slope ≈ 0, all values clustered ≈ 0.93, every rung about as far from the
        # line as every other.  R² collapses because SS_tot ≈ noise variance >> signal variance.
        gammas = list(range(1, 8))
        mi_vals = [0.93 + 0.05 * (-1) ** g for g in gammas]
        df = _make_df(gammas, mi_vals)
        result = self._fn(df, gammas)
        assert result['r_squared'] < 0.5, (
            f"Near-flat line should have low R², got {result['r_squared']:.3f}"
        )
        assert not result['has_large_residual'], (
            "Low R² alone must not trigger has_large_residual; "
            "only large studentized residuals do."
        )

    def test_too_few_points_returns_safe_defaults(self):
        """With fewer than 3 points, diagnostics should return safe (no-flag) defaults."""
        df = _make_df([1, 2], [1.0, 1.5])
        result = self._fn(df, [1, 2])
        assert not result['has_large_residual']
        assert not result['has_high_leverage']
        assert np.isnan(result['r_squared'])
        assert np.isnan(result['max_residual'])
        assert np.isnan(result['leverage'])

    def test_no_gamma1_skips_loo_check(self):
        """When no gamma=1 rows exist, LOO check should be skipped (no penalty)."""
        gammas = [2, 3, 4, 5, 6]
        mi_vals = [1.5 + 0.1 * g for g in gammas]
        df = _make_df(gammas, mi_vals)
        result = self._fn(df, gammas)
        assert not result['has_high_leverage']
        assert np.isnan(result['leverage'])

    def test_returns_all_required_keys(self):
        """The return dict must contain exactly the expected keys."""
        df = _make_df([1, 2, 3, 4, 5], [2.0, 1.8, 1.7, 1.6, 1.55])
        result = self._fn(df, [1, 2, 3, 4, 5])
        required = {'has_large_residual', 'has_high_leverage', 'r_squared',
                    'max_residual', 'leverage'}
        assert required.issubset(set(result.keys()))


# ─────────────────────────────────────────────────────────────────────────────
# The fit of one ladder
# ─────────────────────────────────────────────────────────────────────────────

class TestTheFitOfALadder:
    """fit_ladder reports its diagnostics with the fit."""

    def test_diagnostic_keys_present_in_the_fit(self):
        from neural_mi.analysis.ladder import fit_ladder
        rows = [{'gamma': gamma, 'train_mi': 1.5 + 0.1 * gamma + np.random.normal(0, 0.02)}
                for gamma in range(1, 8) for _ in range(3)]
        fit = fit_ladder(pd.DataFrame(rows), rigorous_settings(), "Fit for this call: ")
        for key in ('has_large_residual', 'has_high_leverage', 'r_squared',
                    'max_residual', 'leverage', 'is_reliable'):
            assert key in fit, f"Key '{key}' missing from the fit: {fit.keys()}"

    def test_a_straight_ladder_extrapolates_to_its_intercept(self):
        from neural_mi.analysis.ladder import fit_ladder
        rungs = pd.DataFrame({'gamma': [1, 2, 3, 4, 5], 'chunk': [0] * 5, 'train_mi': [5.0, 4.0, 3.0, 2.0, 1.0]})
        fit = fit_ladder(rungs, rigorous_settings({'min_fit_points': 3, 'confidence_level': 0.95}),
                         "Fit for this call: ")
        assert fit['estimate'] == pytest.approx(6.0)

    def test_gamma1_outlier_sets_is_reliable_false(self):
        """When gamma=1 is a strong outlier, is_reliable should be False."""
        from neural_mi.analysis.ladder import fit_ladder
        rows = [{'gamma': gamma, 'train_mi': 1.5 + 0.1 * gamma + np.random.normal(0, 0.01)} for gamma in range(1, 8)]
        # Make gamma=1 an extreme outlier
        rows[0]['train_mi'] = 20.0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fit = fit_ladder(pd.DataFrame(rows), rigorous_settings({'min_fit_points': 4, 'warn_leverage_above': 0.05}),
                             "Fit for this call: ")
        assert not fit['is_reliable']


# ─────────────────────────────────────────────────────────────────────────────
# The ladder of a quantity, with a runner that trains nothing
# ─────────────────────────────────────────────────────────────────────────────

def _rows_plan(n=600, streams=('x', 'y')):
    """A plan of n rows built already, one stream for each name."""
    from collections import OrderedDict
    from neural_mi.data.plan import RowPlan, Stream
    rng = torch.Generator().manual_seed(42)
    return RowPlan(OrderedDict((name, Stream(torch.randn(n, 2, 1, generator=rng))) for name in streams))


def _fake_runner(monkeypatch, value):
    """Replace the runner of the estimates by one that trains nothing. ``value(task)`` gives each task's result.
    Returns the list of the calls of the runner, each the list of its tasks."""
    from neural_mi.analysis import runner as runner_module
    calls = []

    def run(tasks, *args, **kwargs):
        calls.append(list(tasks))
        return [{**{k: v for k, v in task.settings.items() if not k.startswith('_')}, **value(task)} for task in tasks]

    monkeypatch.setattr(runner_module, 'run_tasks', run)
    return calls


def _quiet_ladder(plan, quantity, params, grid, settings):
    """The fits of the gamma ladders of ``quantity`` on ``plan`` as a call makes them, with its messages."""
    from tests.plan_factory import estimates_of
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        produced = estimates_of(plan, quantity, params, grid, rigorous=settings)
    return produced, [str(w.message) for w in caught]


def _rungs(produced, config_id=0, repeat_id=0):
    """The rungs of one ladder: the row of each rung in ``details[config_id]['trainings']``."""
    trainings = produced['details'][config_id]['trainings']
    return trainings[trainings['repeat_id'] == repeat_id]


class TestTheLadder:
    """The estimates of a call with the correction cut the plan of every configuration and repeat, train every
    rung in one list and fit each ladder."""

    def test_one_fit_for_every_configuration_and_repeat_from_one_list(self, monkeypatch):
        calls = _fake_runner(monkeypatch, lambda task: {
            'train_mi': 2.0 - 50.0 / len(task.rows.plan) + np.random.normal(0, 0.01), 'curve_diagnosis': 'ok'})
        grid = {'repeat_id': [0, 1], 'embedding_dim': [4, 8]}
        produced, _ = _quiet_ladder(_rows_plan(), 'mi', {}, grid,
                                    rigorous_settings({'n_chunks': range(1, 6), 'min_fit_points': 3}))
        assert len(calls) == 1 and len(calls[0]) == 4 * sum(range(1, 6))
        # The values of each fit come in the order of the grid's configurations and repeats.
        rows = produced['rows']
        assert [(row['embedding_dim'], row['repeat_id']) for row in rows] == [(4, 0), (4, 1), (8, 0), (8, 1)]
        for row in rows:
            assert {'estimate', 'estimate_error', 'slope', 'is_reliable', 'n_chunks_used', 'has_large_residual',
                    'has_high_leverage', 'chunk_method', 'n_tasks'} <= set(row)
            assert row['n_tasks'] == sum(range(1, 6))
            rungs = _rungs(produced, row['config_id'], row['repeat_id'])
            assert list(rungs['n_chunks']) == [g for g in range(1, 6) for _ in range(g)]

    def test_every_term_of_a_rung_reads_the_rows_of_its_chunk(self, monkeypatch):
        """Each rung cuts the plan of X, W and Y once, and both terms of conditional MI read that cut with the
        rung's role."""
        calls = _fake_runner(monkeypatch, lambda task: {'train_mi': 0.5, 'curve_diagnosis': 'ok'})
        plan = _rows_plan(200, ('x', 'w', 'y'))
        _quiet_ladder(plan, 'conditional_mi', {}, None, rigorous_settings({'n_chunks': range(1, 5),
                                                                        'min_fit_points': 3}))
        tasks = calls[0]
        assert len(tasks) == 2 * sum(range(1, 5))
        sizes = {}
        for joint, marginal in zip(tasks[::2], tasks[1::2]):
            assert joint.rows.plan is marginal.rows.plan
            assert joint.role == marginal.role == f"gamma{joint.settings['gamma']}chunk{joint.settings['chunk']}"
            assert (joint.rows.roles.x, marginal.rows.roles.x) == (('x', 'w'), ('w',))
            assert set(joint.rows.plan.streams) == {'x', 'w', 'y'}
            sizes.setdefault(joint.settings['gamma'], []).append(len(joint.rows.plan))
        # The chunks of each gamma share the 200 rows out among them.
        assert all(sum(chunks) == 200 and len(chunks) == gamma for gamma, chunks in sizes.items())

    def test_a_rung_of_a_difference_whose_joint_term_did_not_resolve_is_left_out(self, monkeypatch):
        """A chunk whose joint term did not resolve is left out of the fit and counted, and the table of the
        rungs keeps it with its diagnosis."""
        rng = np.random.default_rng(0)

        def trained(task):
            n = len(task.rows.plan)
            if task.rows.roles.x == ('x', 'w'):
                return {'train_mi': 1.0 - 20.0 / n + rng.normal(0, 0.005),
                        'curve_diagnosis': 'ok' if n >= 100 else 'not_resolved'}
            return {'train_mi': 0.0, 'curve_diagnosis': 'ok'}

        _fake_runner(monkeypatch, trained)
        produced, _ = _quiet_ladder(_rows_plan(600, ('x', 'w', 'y')), 'conditional_mi', {}, None,
                                    rigorous_settings({'n_chunks': range(1, 9), 'min_fit_points': 3}))
        [row] = produced['rows']
        assert row['n_unresolved_chunks'] == 7 + 8 and row['n_zero_chunks'] == 0
        assert max(row['n_chunks_used']) <= 6
        assert row['estimate'] == pytest.approx(1.0, abs=0.05)
        rungs = _rungs(produced)
        assert len(rungs) == sum(range(1, 9))
        assert (rungs['curve_diagnosis'] == 'not_resolved').sum() == 15

    def test_a_short_ladder_warns_alike_for_one_term_and_for_several(self, monkeypatch):
        """The same values give the same fit and the same messages, whether a rung is one network of plain MI
        or the combination of the terms of conditional MI."""
        def trained(task):
            if task.rows.roles.x == ('w',):
                return {'train_mi': 0.0}
            return {'train_mi': 1.0 + 0.1 * task.settings['gamma'] + 0.001 * task.settings['chunk']}

        _fake_runner(monkeypatch, trained)
        settings = rigorous_settings({'n_chunks': [1, 2, 3], 'min_fit_points': 5})
        one, one_said = _quiet_ladder(_rows_plan(600), 'mi', {}, None, settings)
        several, several_said = _quiet_ladder(_rows_plan(600, ('x', 'w', 'y')), 'conditional_mi', {}, None, settings)
        [one], [several] = one['rows'], several['rows']
        text = ("Fit for this call: the fit is unreliable, because it uses fewer values of gamma than "
                "Rigorous(min_fit_points=5). It uses [1, 2, 3].")
        assert text in one_said and text in several_said
        for key in ('estimate', 'has_enough_fit_points', 'is_reliable', 'n_chunks_used'):
            assert one[key] == pytest.approx(several[key])

    def test_one_gamma_reports_nan_and_does_not_raise(self, monkeypatch):
        _fake_runner(monkeypatch, lambda task: {'train_mi': 1.0})
        produced, said = _quiet_ladder(_rows_plan(), 'mi', {}, None, rigorous_settings({'n_chunks': [1]}))
        [row] = produced['rows']
        assert any("only gamma=1 has rungs left" in m for m in said)
        assert np.isnan(row['estimate']) and row['is_reliable'] is False and row['n_chunks_used'] == [1]

    def test_the_ladder_raises_when_no_rung_has_a_value(self, monkeypatch):
        from neural_mi.exceptions import InsufficientDataError
        _fake_runner(monkeypatch, lambda task: {'train_mi': float('nan')})
        with pytest.raises(InsufficientDataError, match="no rung with a value"):
            _quiet_ladder(_rows_plan(), 'conditional_mi', {}, None,
                          rigorous_settings({'n_chunks': [1, 2], 'min_fit_points': 2}))


# ─────────────────────────────────────────────────────────────────────────────
# Tests for decoder infrastructure
# ─────────────────────────────────────────────────────────────────────────────

class TestTheUnitsOfAFit:
    """reference/PARAMETERS.md says that ``units`` holds for every MI value in the result. The slope of the fit and
    the coefficients of its quadratic are MI values for each step of gamma."""

    IN_UNITS = ('estimate', 'estimate_error', 'estimate_prediction_error', 'slope', 'curvature_slope',
                'curvature_coefficient', 'curvature_se')
    WITHOUT_A_UNIT = ('curvature_t', 'r_squared', 'max_residual', 'leverage')

    def test_the_values_of_a_fit_that_are_mi_values_are_converted(self):
        from neural_mi.analysis.assemble import convert_record
        from neural_mi.units import NATS_TO_BITS
        fit = {key: 0.25 * (i + 1) for i, key in enumerate(self.IN_UNITS + self.WITHOUT_A_UNIT)}
        in_bits, in_nats = convert_record(fit, True), convert_record(fit, False)
        assert in_nats == fit
        for key in self.IN_UNITS:
            assert in_bits[key] == pytest.approx(fit[key] * NATS_TO_BITS), key
        for key in self.WITHOUT_A_UNIT:
            assert in_bits[key] == fit[key], key

    def test_a_call_in_bits_and_a_call_in_nats_give_one_fit(self):
        import neural_mi as nmi
        rng = np.random.default_rng(0)
        x = rng.normal(size=(300, 2))
        y = x + rng.normal(size=(300, 2))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            bits, nats = (nmi.mi(x, y, rigorous=Rigorous(n_chunks=[1, 2, 3, 4]), estimator=nmi.Estimator('ksg'),
                                 output=nmi.Output(units=units), seed=0, show_progress=False).repeats.iloc[0]
                          for units in ('bits', 'nats'))
        for key in self.IN_UNITS:
            assert nats[key] != 0 and bits[key] == pytest.approx(nats[key] / np.log(2), rel=1e-9), key
        for key in self.WITHOUT_A_UNIT:
            assert bits[key] == pytest.approx(nats[key], rel=1e-9), key
        # The test statistic is the absolute value of the quadratic coefficient over its standard error in either unit.
        for row in (bits, nats):
            assert row['curvature_t'] == pytest.approx(abs(row['curvature_coefficient'] / row['curvature_se']))


class TestDecoderModels:
    """Test that all decoder classes produce the correct output shape."""

    @staticmethod
    def _settings(**given):
        """The settings build_decoder requires, at their schema defaults unless given."""
        from neural_mi.defaults import default_of
        return {'n_layers': default_of('n_layers'), 'kernel_size': default_of('kernel_size'),
                'n_heads': default_of('n_heads'), 'dropout': default_of('dropout'), 'activation': default_of('activation'),
                'output_activation': default_of('decoder_output_activation_x'), **given}

    @pytest.mark.parametrize("model_name,kwargs", [
        ('mlp', {}),
        ('cnn1d', {'kernel_size': 7}),
        ('gru', {}),
        ('lstm', {}),
        ('tcn', {'kernel_size': 3}),
        ('transformer', {'n_heads': 4}),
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
            encoder=model_name,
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
            encoder='mlp',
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


class TestDecoderInTraining:
    """Integration test: ensure use_decoder=True runs without errors."""

    def test_run_estimate_with_decoder(self):
        """End-to-end test: an estimate with use_decoder=True."""
        import neural_mi as nmi
        from neural_mi import Model, Training
        N = 300
        C = 2
        W = 10
        rng = np.random.default_rng(0)
        x = rng.normal(size=(N, C, W)).astype(np.float32)
        y = rng.normal(size=(N, C, W)).astype(np.float32)
        result = nmi.mi(
            x, y,
            model=Model(encoder='mlp', hidden_dim=16, embedding_dim=8,
                        n_layers=1, use_decoder=True, reconstruction_weight=0.5),
            training=Training(max_epochs=3, batch_size=64, patience=100, learning_rate=1e-3), verbose=False,
            show_progress=False)
        assert result.estimate is not None
        assert result.get('decoder_recon_loss') is not None


class TestGetEmbeddings:
    """Test that get_embeddings keeps the gradients in training."""

    def test_gradients_flow_through_training_embeddings(self):
        from neural_mi.models.factory import build_critic
        params = {
            'critic': 'separable',
            'encoder': 'mlp',
            'hidden_dim': 16,
            'embedding_dim': 8,
            'n_layers': 1,
            'input_dim_x': 20,
            'input_dim_y': 20,
            'n_channels_x': 2,
            'n_channels_y': 2,
            'use_variational': False,
            'use_spectral_norm': False,
            'max_rows_at_once': 512,
        }
        critic = build_critic('separable', params)
        critic.train()
        x = torch.randn(10, 2, 10, requires_grad=False)
        y = torch.randn(10, 2, 10, requires_grad=False)
        z_x, z_y = critic.get_embeddings(x, y)
        # Gradients should flow through the embedding network
        loss = z_x.mean() + z_y.mean()
        loss.backward()
        # Check that encoder got gradients
        for p in critic.encoder.parameters():
            if p.requires_grad:
                assert p.grad is not None
                break


# ─────────────────────────────────────────────────────────────────────────────
# use_random_window_offset reachability: chunk-to-raw-range translation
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
                                                                               'step_fraction': 0.5}),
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
    """A real run of a ladder whose tasks window raw streams that shift. Every rung trains a network and
    gives a finite value."""

    def test_rigorous_with_a_random_window_offset_runs_the_expected_tasks(self):
        import neural_mi as nmi
        from neural_mi import Training, Rigorous

        torch.manual_seed(0)
        np.random.seed(0)
        x = np.random.randn(4000, 2).astype('float32')
        y = np.random.randn(4000, 2).astype('float32')
        with warnings.catch_warnings(record=True):
            warnings.simplefilter('always')
            results = nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=20, step_size=20,
                             training=Training(max_epochs=1, batch_size=16, use_random_window_offset=True),
                             rigorous=Rigorous(n_chunks=range(1, 4), warn_chunk_rows_below=1), n_workers=1,
                             show_progress=False, seed=0)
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
            n_channels=5, n_windows=600, window_size=0.05, seed=0)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter('always')
            results = nmi.mi(nmi.Spikes(x_spikes), nmi.Spikes(y_spikes), window_size=0.05,
                             model=nmi.Model(embedding_dim=8, hidden_dim=16, n_layers=1),
                             training=Training(max_epochs=1, batch_size=16, use_random_window_offset=True),
                             rigorous=Rigorous(n_chunks=range(1, 4), warn_chunk_rows_below=1), n_workers=1,
                             show_progress=False, seed=0)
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
    from neural_mi.analysis.ladder import _compute_fit_diagnostics
    gammas = [1, 2, 3, 4, 5]
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        result = _compute_fit_diagnostics(_make_df(gammas, [0.0] * len(gammas)), gammas, 2.5, 0.20)
    assert np.isnan(result['r_squared'])


def test_a_rung_keeps_its_combination_warnings_to_itself():
    """A rung's combined value is one point on the ladder. A term that learned nothing enters as 0, and a term
    that failed makes the rung NaN, without a warning of the combination."""
    from neural_mi.analysis.quantity import rung_of
    from neural_mi.analysis.quantity import QUANTITIES
    kind = QUANTITIES['conditional_mi']
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nothing = rung_of(kind, {'mi_xw_y': [{'train_mi': 0.3}], 'mi_w_y': [{'train_mi': 0.0, 'is_all_negative': True}]})
        failed = rung_of(kind, {'mi_xw_y': [{'train_mi': 0.3}], 'mi_w_y': [{'train_mi': None}]})
    assert nothing['train_mi'] == pytest.approx(0.3) and np.isnan(failed['train_mi'])
    assert not caught


def test_a_step_fraction_cuts_each_chunk_with_the_step_the_windows_use():
    """A step_fraction reaches the chunks: step_fraction=0.5 is half a 20-sample window, so each chunk's
    rows start 10 samples apart, as the whole plan's do."""
    from collections import OrderedDict
    from neural_mi.data.plan import RowPlan, resolve_stream
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2000, 2)).astype(np.float32)
    plan = RowPlan(OrderedDict(x=resolve_stream(x, None, 'continuous', {'window_size': 20, 'step_fraction': 0.5}),
                               y=resolve_stream(x.copy(), None, 'continuous', {})), shift=True)
    chunk = plan.cut(np.arange(3, 40))
    assert chunk.step == 10 and len(chunk) == 37
    assert np.allclose(np.diff(plan.rows()['times'][3:40]), 10.0)


def test_zero_rungs_are_left_out_of_the_fit_and_counted_per_gamma():
    """A rung at 0 produced nothing. The fit leaves it out and says how many per gamma. A gamma
    that loses max_failed_fraction of its rungs or more, half by default, drops out with the rest of them, which
    would be the networks that happened to learn."""
    from neural_mi.analysis.ladder import _drop_rungs
    ladder = _make_df([1, 2, 2, 3, 3, 3, 3], [0.5, 0.4, 0.0, 0.3, 0.0, 0.35, 0.32])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        kept, n, n_unresolved = _drop_rungs(ladder, "Rigorous fit: ", 0.5, 5)
    assert n == 2 and n_unresolved == 0 and list(kept['train_mi']) == [0.5, 0.3, 0.35, 0.32]
    messages = [str(w.message) for w in caught]
    assert any(m.startswith("Rigorous fit: 2 of 7 rungs") and "gamma 2: 1 of 2, gamma 3: 1 of 4" in m
               for m in messages)
    assert any("at gamma=[2] the rungs left out make up Rigorous(max_failed_fraction=0.5) or more of the rungs, so "
               "the fit leaves out those values of gamma as well" in m and "Rigorous(min_fit_points=5) values" in m
               for m in messages)
    # A larger share keeps gamma 2, whose one rung of two left out no longer reaches it.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        kept, _, _ = _drop_rungs(ladder, "Rigorous fit: ", max_failed_fraction=0.75, min_fit_points=5)
    assert list(kept['train_mi']) == [0.5, 0.4, 0.3, 0.35, 0.32]
    assert not any('max_failed_fraction' in str(w.message) for w in caught)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        kept, n, n_unresolved = _drop_rungs(_make_df([1, 2], [0.5, 0.4]), "", 0.5, 5)
    assert n == 0 and n_unresolved == 0 and len(kept) == 2 and not caught


# ─────────────────────────────────────────────────────────────────────────────
# Rungs that did not resolve
# ─────────────────────────────────────────────────────────────────────────────

def test_rungs_that_did_not_resolve_are_left_out_and_counted_apart_from_zero_rungs():
    """A rung whose held-out curve does not rise above its noise says nothing about the dependence. The fit
    leaves it out, names it per gamma and counts it in n_unresolved_chunks. A rung at 0 counts as a zero rung,
    although its curve did not resolve either."""
    from neural_mi.analysis.ladder import _drop_rungs
    ladder = pd.DataFrame({'gamma': [1, 2, 2, 3, 3, 3, 3, 3],
                           'train_mi': [0.5, 0.4, 0.45, 0.3, 0.9, 0.35, 0.0, 0.32],
                           'curve_diagnosis': ['ok', 'ok', 'not_resolved', 'ok', 'not_resolved',
                                               'flat_top', 'not_resolved', 'ok']})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        kept, n_zero_repeats, n_unresolved = _drop_rungs(ladder, "Rigorous fit: ", 0.5, 5)
    assert (n_zero_repeats, n_unresolved) == (1, 2)
    # gamma 2 lost one of its two rungs, so its resolved one goes with it.
    assert list(kept['train_mi']) == [0.5, 0.3, 0.35, 0.32]
    messages = [str(w.message) for w in caught]
    assert any(m.startswith("Rigorous fit: 2 of 8 rungs of the gamma ladder did not resolve")
               and "gamma 2: 1 of 2, gamma 3: 1 of 5" in m for m in messages)
    assert any("at gamma=[2] the rungs left out make up Rigorous(max_failed_fraction=0.5)" in m for m in messages)


def test_the_table_of_the_ladder_marks_each_rung_that_the_fit_left_out(monkeypatch):
    """details[config_id]['trainings'] marks with left_out each rung that produced nothing or did not resolve,
    so that a figure of the ladder leaves them out of the mean of their gamma without the code of the fit."""
    from neural_mi.analysis import estimate, runner
    from neural_mi.analysis.quantity import QUANTITIES

    def run(tasks, *args, **kwargs):
        out = []
        for task in tasks:
            params = task.settings
            rung = (params['gamma'], params['chunk'])
            out.append({**{k: v for k, v in params.items() if not k.startswith('_')},
                        'train_mi': 0.0 if rung == (2, 0) else 1.0 - 0.01 * params['gamma'],
                        'curve_diagnosis': 'not_resolved' if rung == (3, 1) else 'ok'})
        return out

    monkeypatch.setattr(runner, 'run_tasks', run)
    ctx = {'rigorous': rigorous_settings({'n_chunks': range(1, 6), 'min_fit_points': 3})}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        steps = estimate.estimate_steps([estimate.Part(_rows_plan(), {})], QUANTITIES['mi'], None, ctx, to_bits=False)
        produced = runner.drive([steps], n_workers=1)[0]
    table = produced['details'][0]['trainings']
    marked = table[table['left_out']]
    assert sorted(zip(marked['n_chunks'], marked['chunk_id'])) == [(2, 0), (3, 1)]
    assert len(table) == sum(range(1, 6))


def _fit(rungs, **kwargs):
    from neural_mi.analysis.ladder import fit_ladder
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit = fit_ladder(rungs, rigorous_settings({'min_fit_points': kwargs.get('min_fit_points', 5)}),
                         "Fit for this call: ")
    return fit, [str(w.message) for w in caught]


def test_a_ladder_with_no_rung_left_reports_nan_unless_every_rung_produced_nothing():
    """When every rung produced nothing, no network learned anything at any chunk size, and the fit reports
    an unreliable 0. Once rungs that did not resolve are out as well, nothing says the dependence is 0, so
    the fit reports NaN."""
    nothing = pd.DataFrame({'gamma': [1, 2, 2], 'train_mi': [0.0, 0.0, 0.0],
                            'curve_diagnosis': ['not_resolved'] * 3})
    fit, messages = _fit(nothing, min_fit_points=2)
    assert fit['estimate'] == 0.0 and fit['is_reliable'] is False
    assert (fit['n_zero_chunks'], fit['n_unresolved_chunks']) == (3, 0)
    assert any("every rung of the gamma ladder produced nothing" in m for m in messages)
    # A network that failed to train leaves its rung without a value.
    failed, texts = _fit(nothing.assign(train_mi=[np.nan] * 3), min_fit_points=2)
    assert failed['estimate'] == 0.0 and failed['is_reliable'] is False and texts == messages
    unresolved = nothing.assign(train_mi=[0.0, 0.3, 0.2])
    fit, messages = _fit(unresolved, min_fit_points=2)
    assert np.isnan(fit['estimate']) and fit['is_reliable'] is False
    assert (fit['n_zero_chunks'], fit['n_unresolved_chunks']) == (1, 2)
    assert any("no value of gamma is left" in m for m in messages)


def test_a_fit_through_two_values_of_gamma_gives_no_warning_about_the_rungs_at_gamma_1():
    """With one value of gamma left without gamma=1 the leverage check is skipped, so the fit gives no warning
    about leaving out the rungs at gamma=1."""
    rungs = pd.DataFrame({'gamma': [1, 2, 2], 'train_mi': [1.00, 0.99, 0.99], 'curve_diagnosis': ['ok'] * 3})
    fit, messages = _fit(rungs, min_fit_points=2)
    assert np.isnan(fit['leverage']) and fit['has_high_leverage'] is False and fit['is_reliable'] is False
    assert not any('gamma=1' in m for m in messages)


def test_a_ladder_whose_deep_rungs_did_not_resolve_is_not_reliable():
    """The case that made the fit leave unresolved rungs out, after tutorial 02 at its starved size. Only the shallow rungs resolve and every rung
    reads noise about one level. A line through all of them passed every check of the fit, since noise
    hides curvature, and the fit was reliable. Without the rungs that did not resolve, too few values of
    gamma are left."""
    rng = np.random.default_rng(0)
    rows = [{'gamma': g, 'chunk': c, 'train_mi': 2.5 + rng.normal(0, 0.5),
             'curve_diagnosis': 'ok' if g <= 3 else 'not_resolved'}
            for g in range(1, 11) for c in range(g)]
    ladder = pd.DataFrame(rows)
    blind, _ = _fit(ladder.assign(curve_diagnosis='ok'))
    assert blind['is_reliable'] is True
    fit, messages = _fit(ladder)
    assert fit['is_reliable'] is False and fit['has_enough_fit_points'] is False
    assert fit['n_unresolved_chunks'] == 55 - 6 and sorted(fit['n_chunks_used']) == [1, 2, 3]
    assert any("49 of 55 rungs of the gamma ladder did not resolve" in m for m in messages)


def test_a_rung_of_a_difference_resolves_with_its_joint_term():
    """The joint term holds every variable the others hold. On a chunk too small for it the difference says
    nothing, and the rung is 'not_resolved'. A smaller term reads nothing when it is zero (W independent of
    Y), so its own curve does not decide. A rung with a term whose estimate stopped gives the reason."""
    from neural_mi.analysis.quantity import rung
    terms = (('mi_xw_y', 1), ('mi_w_y', -1))

    def raw(joint, marginal):
        return {'mi_xw_y': 0.9, 'mi_w_y': 0.1,
                'raw_xw_y': [{'curve_diagnosis': joint}], 'raw_w_y': [{'curve_diagnosis': marginal}]}

    resolved = rung(raw('ok', 'not_resolved'), terms, joint='raw_xw_y')
    assert resolved['train_mi'] == pytest.approx(0.8) and resolved['curve_diagnosis'] == 'ok'
    assert 'model_path' not in resolved
    assert rung(raw('not_resolved', 'ok'), terms, joint='raw_xw_y')['curve_diagnosis'] == 'not_resolved'
    saved = raw('ok', 'ok')
    saved['raw_xw_y'][0]['model_path'] = 'joint.pt'
    assert rung(saved, terms, joint='raw_xw_y')['model_path'] == ('joint.pt',)
    assert 'training_error' not in resolved
    stopped = {**raw(None, 'ok'), 'mi_xw_y': float('nan')}
    stopped['raw_xw_y'][0]['training_error'] = 'The network of the joint term stopped.'
    out = rung(stopped, terms, joint='raw_xw_y')
    assert np.isnan(out['train_mi']) and out['training_error'] == 'The network of the joint term stopped.'


def test_a_rung_of_a_difference_reports_the_ceiling_and_the_saturation_of_its_joint_term():
    """Every term of a rung reads the same rows, so the terms share one ceiling. The joint term has the largest value,
    so it comes nearest to that ceiling. Its saturation is the saturation of the rung."""
    from neural_mi.analysis.quantity import rung
    raw = {'mi_xw_y': 0.9, 'mi_w_y': 0.1,
           'raw_xw_y': [{'curve_diagnosis': 'ok', 'train_mi_ceiling': 5.0, 'train_ceiling_fraction': 0.9}],
           'raw_w_y': [{'curve_diagnosis': 'ok', 'train_mi_ceiling': 5.0, 'train_ceiling_fraction': 0.1}]}
    out = rung(raw, (('mi_xw_y', 1), ('mi_w_y', -1)), joint='raw_xw_y')
    assert (out['train_mi_ceiling'], out['train_ceiling_fraction']) == (5.0, 0.9)


def test_a_rigorous_difference_reports_the_ceiling_of_each_gamma_and_warns_when_saturated():
    """A rigorous conditional MI reports the ceiling of each gamma, the mean ceiling of its rungs. The fit reads the
    threshold of a saturated rung from Evaluation(warn_ceiling_fraction_above=...) of the call. On these data every
    gamma resolves, so the fit keeps all three."""
    import neural_mi as nmi
    rng = np.random.default_rng(1)
    z = rng.normal(size=(4000, 2))
    x, y, w = z + 0.6 * rng.normal(size=z.shape), z + 0.6 * rng.normal(size=z.shape), rng.normal(size=z.shape)
    common = dict(rigorous=Rigorous(n_chunks=[1, 2, 3]), training=nmi.Training(max_epochs=20, patience=20),
                  model=nmi.Model(embedding_dim=4, hidden_dim=32), seed=0, device='cpu', show_progress=False,
                  verbose=False)

    def call(**more):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.conditional_mi(x, y, given=w, **common, **more)
        return result, [str(w.message) for w in caught if 'the mean train_ceiling_fraction of the rungs at gamma' in str(w.message)]

    result, saturated = call()
    trainings = result.details[0]['trainings']
    ceilings = result.details[0]['per_gamma_ceiling_mi'][0]
    assert sorted(ceilings) == [1, 2, 3] and not saturated
    for gamma, ceiling in ceilings.items():
        assert ceiling == pytest.approx(trainings[trainings['n_chunks'] == gamma]['train_mi_ceiling'].mean())
    _, saturated = call(evaluation=nmi.Evaluation(warn_ceiling_fraction_above=0.01))
    assert saturated and 'Evaluation(warn_ceiling_fraction_above=0.01)' in saturated[0]


def test_the_saturation_warning_reads_the_ceiling_fraction_of_the_call():
    """A rung is saturated above Evaluation(warn_ceiling_fraction_above=...). The fit takes the threshold as a
    setting."""
    from neural_mi.analysis.ladder import _compute_per_gamma_diagnostics
    ladder = pd.DataFrame({'gamma': [1, 2, 2], 'train_mi': [1.0, 0.9, 0.95],
                           'train_mi_ceiling': [2.0, 1.5, 1.5], 'train_ceiling_fraction': [0.5, 0.6, 0.63]})

    def saturated(fraction):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _compute_per_gamma_diagnostics(ladder, [1, 2], fraction)
        return [str(w.message) for w in caught if 'the mean train_ceiling_fraction of the rungs' in str(w.message)]

    assert not saturated(0.85)                                 # the default fraction
    messages = saturated(0.55)
    assert messages and 'gamma=[2]' in messages[0] and 'Evaluation(warn_ceiling_fraction_above=0.55)' in messages[0]


@pytest.mark.parametrize('units', ['bits', 'nats'])
def test_the_ceiling_of_each_gamma_is_the_mean_ceiling_of_its_networks(units):
    """A network reports its ceiling in the units of the call. The ceiling of each gamma is the mean of the ceilings
    of its networks, in bits and in nats alike. On these data every gamma resolves, so the fit keeps all three."""
    import neural_mi as nmi
    rng = np.random.default_rng(1)
    z = rng.normal(size=(4000, 2))
    x, y = z + 0.6 * rng.normal(size=z.shape), z + 0.6 * rng.normal(size=z.shape)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(x, y, rigorous=Rigorous(n_chunks=[1, 2, 3]), output=nmi.Output(units=units),
                        training=nmi.Training(max_epochs=20, patience=20), model=nmi.Model(embedding_dim=4, hidden_dim=32),
                        seed=0, device='cpu', show_progress=False, verbose=False)
    trainings = result.details[0]['trainings']
    ceilings = result.details[0]['per_gamma_ceiling_mi'][0]
    assert sorted(ceilings) == [1, 2, 3]
    for gamma, ceiling in ceilings.items():
        assert ceiling == pytest.approx(trainings[trainings['n_chunks'] == gamma]['train_mi_ceiling'].mean())


class TestMoreChunksThanRows:
    """A call with too little data for a request stops with InsufficientDataError and the reason. More chunks than
    rows leave a chunk without a row. A value of gamma up to the number of rows goes on to the estimator."""

    @staticmethod
    def _call(samples, n_chunks, estimator, **more):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((samples, 2))
        y = x + rng.standard_normal((samples, 2))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return nmi.mi(x, y, rigorous=Rigorous(n_chunks=n_chunks, min_fit_points=2),
                          estimator=nmi.Estimator(estimator), training=nmi.Training(max_epochs=1)
                          if estimator == 'infonce' else None, seed=1, show_progress=False, device='cpu', **more)

    @pytest.mark.parametrize('estimator', ['gaussian', 'ksg', 'infonce'])
    @pytest.mark.parametrize('samples, n_chunks, rows, more', [
        (40, [1, 2, 20], 19, {'window_size': 2}), (8, [1, 2, 4], 3, {'window_size': 2}), (40, [1, 2, 41], 40, {})],
        ids=['19 windows', '3 windows', '40 rows as given'])
    def test_a_chunk_without_a_row_is_refused(self, samples, n_chunks, rows, more, estimator):
        with pytest.raises(nmi.InsufficientDataError) as stopped:
            self._call(samples, n_chunks, estimator, **more)
        assert str(stopped.value) == (
            f"Rigorous(n_chunks=...) contains {n_chunks[-1]}, but only {rows} rows reach the estimator. Each chunk "
            f"needs at least one row. Use smaller values of n_chunks or more data.")

    @pytest.mark.parametrize('estimator, text', [
        ('gaussian', 'It got 1 row of 8 dimensions'), ('ksg', '. 1 row leaves as few as 0 such rows'),
        ('infonce', 'of 1 row is less than one row')])
    def test_a_chunk_of_one_row_goes_on_to_the_estimator(self, estimator, text):
        """The estimator then gives the reason why a chunk of one row has no value."""
        trainings = self._call(40, [1, 2, 19], estimator, window_size=2).details[0]['trainings']
        chunks = trainings[trainings['n_chunks'] == 19]
        assert len(chunks) == 19 and chunks['left_out'].all() and chunks['train_mi'].isna().all()
        assert all(text in reason for reason in chunks['training_error'])


class TestAChunkWithTooFewRows:
    """A chunk of a ladder has fewer rows than the call, so its estimate can have too few rows where the estimate on
    every row has enough. Such a rung has no value. The fit leaves it out and goes on with the other rungs, as it does
    for a network that failed to train."""

    QUIET = dict(seed=0, show_progress=False)
    KSG, GAUSSIAN = nmi.Estimator('ksg'), nmi.Estimator('gaussian')
    RNG = np.random.default_rng(0)
    X, W = RNG.standard_normal((60, 6)), RNG.standard_normal((60, 2))
    Y = X + RNG.standard_normal((60, 6))

    # A call with the correction, the rungs without a value at each gamma, the words of their reason and the last value
    # of gamma that the fit can read. KSG needs 4 neighbours for each row, and 9 chunks of 40 rows have 5 or 4 rows. The
    # Gaussian estimator needs more rows than a row has dimensions. A row of the joint term of the conditional MI has 8
    # dimensions and a row of its other term has 5, so the joint term alone has too few rows in a chunk of 6 to 8 rows.
    CALLS = {
        'ksg': (lambda c, r: nmi.mi(c.X[:40, :2], c.Y[:40, :2], rigorous=r, estimator=c.KSG, **c.QUIET),
                {9: 5, 10: 10}, '4 rows leave as few as 3 such rows', 8),
        'gaussian': (lambda c, r: nmi.mi(c.X, c.Y, rigorous=r, estimator=c.GAUSSIAN, **c.QUIET),
                     {gamma: gamma for gamma in range(5, 11)}, 'rows of 12 dimensions', 4),
        'conditional_mi': (lambda c, r: nmi.conditional_mi(c.X[:, :3], c.Y[:, :3], given=c.W, rigorous=r,
                                                           estimator=c.GAUSSIAN, **c.QUIET),
                           {7: 3, 8: 8, 9: 9, 10: 10}, 'rows of 8 dimensions', 7),
    }

    @staticmethod
    def _said(call):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = call()
        return result, [w.message for w in caught]

    @staticmethod
    def _without_a_value(result, config_id=0, **of):
        """How many rungs of each gamma have no value, and the reasons that the table gives for them. ``of`` picks the
        rungs of one ladder."""
        rungs = result.details[config_id]['trainings']
        for key, value in of.items():
            rungs = rungs[rungs[key] == value]
        rungs = rungs[rungs['train_mi'].isna()]
        assert rungs['left_out'].all()
        return rungs.groupby('n_chunks').size().to_dict(), list(rungs.get('training_error', []))

    @pytest.mark.parametrize('name', CALLS)
    def test_the_fit_goes_on_with_the_other_rungs(self, name):
        """The fit has the numbers of a ladder that ends at the last gamma that it reads."""
        call, counts, words, last = self.CALLS[name]
        result, _ = self._said(lambda: call(self, True))
        found, reasons = self._without_a_value(result)
        assert found == counts and all(words in reason for reason in reasons)
        shorter, _ = self._said(lambda: call(self, Rigorous(n_chunks=range(1, last + 1))))
        for key in ('estimate_raw', 'estimate_error', 'slope', 'n_chunks_used', 'is_reliable'):
            assert result.repeats[key][0] == shorter.repeats[key][0], key
        assert result.repeats['n_zero_chunks'][0] == sum(counts.values()) and np.isfinite(result.repeats['slope'][0])

    @pytest.mark.parametrize('name', CALLS)
    def test_one_warning_of_the_fit_counts_such_chunks(self, name):
        call, counts, _, _ = self.CALLS[name]
        _, messages = self._said(lambda: call(self, True))
        about = [str(m) for m in messages if 'rungs of the gamma ladder produced nothing' in str(m)]
        per_gamma = ', '.join(f"gamma {gamma}: {n} of {gamma}" for gamma, n in counts.items())
        assert len(about) == 1 and about[0].startswith(
            f"Fit for this call: {sum(counts.values())} of 55 rungs of the gamma ladder produced nothing and are left "
            f"out of the fit ({per_gamma}).")
        assert 'when its chunk has too few rows for the estimator' in about[0]
        assert not any(isinstance(m, nmi.TrainingFailedWarning) for m in messages)

    def test_a_network_without_a_row_to_train_on_is_left_out(self):
        """A tenth of the 8 rows of a chunk at gamma=5 is less than one row. A chunk at gamma=4 has 10 rows."""
        result, messages = self._said(lambda: nmi.mi(
            self.X[:40, :2], self.Y[:40, :2], rigorous=True, split=nmi.Split(train_fraction=0.1, split_method='random'),
            model=nmi.Model(embedding_dim=2, hidden_dim=8, n_layers=1), training=nmi.Training(max_epochs=1),
            device='cpu', **self.QUIET))
        found, reasons = self._without_a_value(result)
        assert found == {gamma: gamma for gamma in range(5, 11)}
        assert all('is less than one row, so no row is left to train on' in reason for reason in reasons)
        assert not any(isinstance(m, nmi.TrainingFailedWarning) for m in messages)

    @pytest.mark.parametrize('n_chunks', [[1, 2, 45], [45, 1, 2]])
    def test_rows_too_few_for_their_stride_are_left_out(self, monkeypatch, caplog, n_chunks):
        """A stride of 50 steps needs 50 rows, and each chunk of 1998 rows at gamma=45 has 45 or 44. On a machine with a
        GPU the call first times a network. Such a chunk trains none, so the call times the first network that
        trains."""
        from neural_mi.analysis import runner
        from neural_mi.training.trainer import Trainer
        monkeypatch.setattr(runner, 'accelerator', lambda: 'mps')
        monkeypatch.setattr(Trainer, 'seconds_per_step', lambda self, *args, **settings: 1.23e-2)
        series = np.random.default_rng(0).standard_normal((2000, 2))
        caplog.set_level('INFO', logger='neural_mi')
        result, _ = self._said(lambda: nmi.transfer_entropy(
            source=series[:, :1], target=series[:, 1:], history_window=2, stride=50,
            rigorous=Rigorous(n_chunks=n_chunks, min_fit_points=2), training=nmi.Training(max_epochs=1),
            model=nmi.Model(embedding_dim=2, hidden_dim=8, n_layers=1), **self.QUIET))
        found, reasons = self._without_a_value(result)
        assert found == {45: 45} and all('rows are too few to keep one row in every 50' in r for r in reasons)
        assert 'a training step of the first network took 12.3 ms on the CPU' in caplog.text

    def test_every_pair_and_every_configuration_leaves_out_its_own_rungs(self):
        """With 5 neighbours a chunk of 5 rows is too small. 40 rows give 2 such chunks at gamma=7."""
        five = {7: 2, 8: 8, 9: 9, 10: 10}
        x, y = self.X[:40, :2], self.Y[:40, :2]
        pairs, _ = self._said(lambda: nmi.mi(x, y, pairwise=True, rigorous=True,
                                             estimator=nmi.Estimator('ksg', n_neighbors=5), **self.QUIET))
        assert len(pairs.dataframe) == 4 and pairs.dataframe['estimate_mean'].notna().all()
        for i in (0, 1):
            for j in (0, 1):
                assert self._without_a_value(pairs, channel_x=i, channel_y=j)[0] == five
        grid, _ = self._said(lambda: nmi.mi(x, y, sweep_grid={'n_neighbors': [2, 5]}, rigorous=True,
                                            estimator=self.KSG, **self.QUIET))
        assert [self._without_a_value(grid, config_id)[0] for config_id in (0, 1)] == [{}, five]
        assert list(grid.repeats['n_zero_chunks']) == [0, 29] and grid.repeats['estimate'].notna().all()

    def test_two_workers_give_the_same_ladder(self):
        call = self.CALLS['ksg'][0]
        one, _ = self._said(lambda: call(self, True))
        two, _ = self._said(lambda: nmi.mi(self.X[:40, :2], self.Y[:40, :2], rigorous=True, estimator=self.KSG,
                                           n_workers=2, **self.QUIET))
        pd.testing.assert_frame_equal(one.details[0]['trainings'], two.details[0]['trainings'])
        assert one.estimate == two.estimate

    def test_a_ladder_without_a_rung_with_a_value_stops_the_call(self):
        """The fit of a ladder needs a rung. The message is the one of the first chunk with too few rows, in a call of
        one fit and in a grid beside a configuration whose fit has rungs."""
        ladder = Rigorous(n_chunks=[5, 6, 7], min_fit_points=2)
        advice = r'.* Smaller values of Rigorous\(n_chunks=\.\.\.\) give each chunk more rows\.$'
        x, y = self.X[:40, :2], self.Y[:40, :2]
        for n_neighbors, labels in ((30, 'n_chunks=5, chunk_id=0'),
                                    ([2, 30], 'n_neighbors=30, n_chunks=5, chunk_id=0')):
            asked = (dict(estimator=nmi.Estimator('ksg', n_neighbors=30)) if n_neighbors == 30 else
                     dict(estimator=self.KSG, sweep_grid={'n_neighbors': n_neighbors}))
            with pytest.raises(nmi.InsufficientDataError, match=(
                    rf'^The estimate of {labels} cannot be made\. KSG needs 30 neighbours .*{advice}')):
                self._said(lambda: nmi.mi(x, y, rigorous=ladder, **asked, **self.QUIET))
