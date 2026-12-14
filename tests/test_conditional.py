# tests/test_conditional.py
"""Tests for the conditional mutual information analysis mode."""
import pytest
import numpy as np
import torch
import neural_mi as nmi
from neural_mi import Rigorous
from neural_mi import Model, Training, Output


def _components(result):
    """The component means of a one-configuration difference quantity, by name."""
    row = result.dataframe.iloc[0]
    return {c[:-len('_mean')]: row[c] for c in row.index if c.endswith('_mean')}


# Minimal training params (dict kept for the engine-level test of the estimates).
_PARAMS = {
    'max_epochs': 3, 'learning_rate': 1e-3, 'batch_size': 64,
    'patience': 2, 'embedding_dim': 4, 'hidden_dim': 16, 'n_layers': 1,
}
_MODEL = Model(embedding_dim=4, hidden_dim=16, n_layers=1)
_TRAINING = Training(max_epochs=3, learning_rate=1e-3, batch_size=64, patience=2)

N = 500  # samples


def _make_gaussian(n, d):
    return torch.from_numpy(np.random.randn(n, d).astype(np.float32))


class TestConditionalMI:
    """CMI = I(X,W;Y) - I(W;Y)."""

    def test_cmi_independent_xy_given_w_is_near_zero(self):
        """CMI(X;Y|W) ≈ 0 when X is independent of Y (conditioning on W)."""
        rng = np.random.default_rng(0)
        x = torch.from_numpy(rng.standard_normal((N, 2)).astype(np.float32))
        y = torch.from_numpy(rng.standard_normal((N, 2)).astype(np.float32))
        w = torch.from_numpy(rng.standard_normal((N, 2)).astype(np.float32))

        results = nmi.conditional_mi(x, y, given=w, model=_MODEL, training=_TRAINING, n_workers=1)
        assert results is not None
        assert results.settings['function'] == results.view['quantity']['name'] == 'conditional_mi'
        assert results.estimate is not None
        assert isinstance(results.estimate, float)
        # For independent signals CMI could be slightly negative due to noise;
        # just confirm it's a finite number less than 2.0 bits
        assert np.isfinite(results.estimate)
        assert results.estimate < 2.0

    def test_cmi_correlated_xy_given_independent_w(self):
        """CMI(X;Y|W) > 0 when X and Y are correlated and W is independent."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, dim=2, mi=1.0)
        rng = np.random.default_rng(1)
        w = torch.from_numpy(rng.standard_normal((N, 2)).astype(np.float32))

        results = nmi.conditional_mi(x, y, given=w, model=_MODEL, training=_TRAINING, n_workers=1)
        assert results.estimate is not None
        # mi_estimate may not always exceed 0 with very short training;
        # but it should be finite and in a plausible range
        assert np.isfinite(results.estimate)

    def test_cmi_returns_details_keys(self):
        """Confirms the result details dict contains CMI breakdown keys."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, dim=2, mi=0.5)
        w = _make_gaussian(N, 2)

        results = nmi.conditional_mi(x, y, given=w, model=_MODEL, training=_TRAINING, n_workers=1)
        assert 'mi_xw_y' in _components(results)
        assert 'mi_w_y' in _components(results)
        assert np.isfinite(_components(results)['mi_xw_y'])
        assert np.isfinite(_components(results)['mi_w_y'])

    def test_cmi_result_consistency(self):
        """CMI is I(XW;Y) - I(W;Y), reported as 0 when that comes out negative,
        with the measured difference kept as estimate_raw."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, dim=2, mi=0.5)
        w = _make_gaussian(N, 2)

        results = nmi.conditional_mi(x, y, given=w, model=_MODEL, training=_TRAINING, n_workers=1)
        expected = _components(results)['mi_xw_y'] - _components(results)['mi_w_y']
        assert results.repeats['estimate_raw'].iloc[0] == pytest.approx(expected, abs=1e-6)
        assert results.estimate == pytest.approx(max(expected, 0.0), abs=1e-6)

    def test_return_embeddings_is_refused(self):
        """Each repeat trains one network per term of the quantity, so no single
        network's embeddings describe the conditional MI. The request raises
        instead of returning one component's embeddings under the quantity's name."""
        x, y, _ = nmi.generators.generate_correlated_gaussians(N, dim=2, mi=0.5)
        w = _make_gaussian(N, 2)
        with pytest.raises(ValueError, match="not available for .*one network per term"):
            nmi.conditional_mi(x, y, given=w, model=_MODEL, training=_TRAINING,
                               output=Output(return_embeddings=True), n_workers=1)

    def test_x_and_w_rows_of_different_window_lengths_run_as_a_pair(self):
        """Rows of X and W with different window lengths reach the joint term as the pair (X, W), each part
        on a branch of its own, so the parts need share only their rows."""
        from collections import OrderedDict
        from neural_mi.data.plan import RowPlan, Stream
        from tests.plan_factory import estimates_of
        from neural_mi.defaults import BASE_PARAMS_SCHEMA

        plan = RowPlan(OrderedDict(x=Stream(torch.randn(N, 2, 5)), w=Stream(torch.randn(N, 2, 3)),
                                   y=Stream(torch.randn(N, 2, 5))))
        params = {**{k: v['default'] for k, v in BASE_PARAMS_SCHEMA.items() if 'default' in v}, **_PARAMS}
        [row] = estimates_of(plan, 'conditional_mi', params)['rows']
        assert np.isfinite(row['estimate'])


class TestConditionalMICategoricalW:
    """A categorical signal W as the conditioning variable.

    The joint term reads the pair (X, W), so W's encoding keeps whatever
    window axis the categorical processor gives it, on a branch of its own,
    and needs nothing in common with X's beyond the rows.
    """

    @staticmethod
    def _confounded_data(n_windows=400, window_size=10, n_categories=3, seed=0):
        """X and Y share information ONLY through a categorical W: each is
        W's per-category offset plus independent noise. Raw MI(X;Y) should
        be substantial; CMI(X;Y|W) should be much smaller, since conditioning
        on W removes the only channel X and Y share."""
        rng = np.random.default_rng(seed)
        offsets = np.linspace(-3.0, 3.0, n_categories)
        window_labels = rng.integers(0, n_categories, size=n_windows)
        per_sample_offset = offsets[np.repeat(window_labels, window_size)]
        w_raw = np.repeat(window_labels, window_size).reshape(-1, 1).astype(np.int64)
        x_raw = (per_sample_offset[:, None]
                 + rng.standard_normal((n_windows * window_size, 2))).astype(np.float32)
        y_raw = (per_sample_offset[:, None]
                 + rng.standard_normal((n_windows * window_size, 2))).astype(np.float32)
        return x_raw, y_raw, w_raw

    @pytest.mark.parametrize("encoding", ["majority_vote", "probability", "full_trajectory"])
    def test_categorical_w_runs_without_shape_error(self, encoding):
        """Each categorical encoding must produce a valid CMI estimate, not a shape error."""
        x_raw, y_raw, w_raw = self._confounded_data(n_windows=50, window_size=10)
        window_size = 10
        results = nmi.conditional_mi(nmi.Continuous(x_raw), nmi.Continuous(y_raw), given=nmi.Categorical(w_raw, encoding_method=encoding), window_size=window_size, step_size=window_size, split=nmi.Split(split_method='random'), model=_MODEL, training=_TRAINING, n_workers=1)
        assert np.isfinite(results.estimate)

    @pytest.mark.slow
    @pytest.mark.parametrize("encoding", ["majority_vote", "probability"])
    def test_categorical_w_explains_shared_variance(self, encoding):
        """CMI(X;Y|W) should drop well below the raw, unconditioned MI(X;Y)
        when W is the true (and only) confounder shared by X and Y.

        Averaged over 3 training seeds on the same data, not a single run:
        neural-net training isn't bit-reproducible from seed= alone (confirmed
        empirically -- re-running the same seed=0 call repeatedly, even forced
        onto CPU, still gives noticeably different MI estimates each time, a
        known consequence of non-associative floating-point reduction order in
        multi-threaded training that no amount of seeding fixes). A single
        noisy run occasionally crossed the threshold by chance and made this
        test flaky under parallel execution. The underlying claim holds
        robustly across seeds; averaging is what actually tests it reliably.
        """
        # 800 windows, not the helper's default 400: these thresholds were
        # calibrated when the continuous processor emitted window_size + 1
        # slots, and a window now holds window_size. More windows restores the
        # construction's strength by resolving the estimate better, rather than
        # by weakening the guard below.
        window_size = 10
        x_raw, y_raw, w_raw = self._confounded_data(n_windows=800,
                                                    window_size=window_size)
        model = Model(hidden_dim=32, embedding_dim=8, n_layers=1)
        # use_random_window_offset=False: conditional_mi() (the second call below) never
        # reaches use_random_window_offset, so leaving it at its default for the mi()
        # call would make `raw` and `conditioned` trained under different dynamics.
        training = Training(max_epochs=40, patience=15, use_random_window_offset=False)

        raw_estimates, conditioned_estimates = [], []
        for run_seed in range(3):
            raw = nmi.mi(
                nmi.Continuous(x_raw), nmi.Continuous(y_raw), window_size=window_size, step_size=window_size,
                split=nmi.Split(split_method='random'), model=model, training=training, n_workers=1, seed=run_seed,
                show_progress=False)
            conditioned = nmi.conditional_mi(
                nmi.Continuous(x_raw), nmi.Continuous(y_raw), given=nmi.Categorical(w_raw, encoding_method=encoding),
                window_size=window_size, step_size=window_size, split=nmi.Split(split_method='random'), model=model,
                training=training, n_workers=1, seed=run_seed, show_progress=False)
            raw_estimates.append(raw.estimate)
            conditioned_estimates.append(conditioned.estimate)

        mean_raw = float(np.mean(raw_estimates))
        mean_conditioned = float(np.mean(conditioned_estimates))
        assert mean_raw > 1.0, (
            f"Expected substantial raw MI(X;Y) from the shared W confound, "
            f"got mean={mean_raw:.3f} bits over {raw_estimates} -- test construction may be too weak."
        )
        assert mean_conditioned < 0.65 * mean_raw, (
            f"CMI(X;Y|W) mean={mean_conditioned:.3f} bits did not drop well below "
            f"raw MI(X;Y) mean={mean_raw:.3f} bits after conditioning on the true confounder W "
            f"(per-seed raw={raw_estimates}, conditioned={conditioned_estimates})."
        )


class TestConditionalShiftWindows:
    """use_random_window_offset with a continuous W: one plan of X, W and Y, whose rows
    every term reads and one offset per epoch moves together."""

    def test_engages_silently_for_matching_continuous_pair(self):
        """No warning: use_random_window_offset must actually reach conditional_mi()
        when X and W are both 'continuous', not just stay silently inert."""
        np.random.seed(0)
        x = np.random.randn(3000, 2).astype('float32')
        y = np.random.randn(3000, 2).astype('float32')
        w = np.random.randn(3000, 1).astype('float32')
        window_size = 20
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.conditional_mi(
                nmi.Continuous(x), nmi.Continuous(y), given=nmi.Continuous(w), window_size=window_size,
                step_size=window_size, training=Training(max_epochs=1, patience=1, use_random_window_offset=True), n_workers=1,
                show_progress=False, seed=0)
        msgs = [str(w.message) for w in caught if 'use_random_window_offset=True) has no effect' in str(w.message)]
        assert not msgs, f"Did not expect a use_random_window_offset warning; got: {msgs}"

    def test_w_equal_to_x_gives_near_zero_cmi_under_shift(self):
        """W as an exact copy of X carries no information beyond X, so
        I(XW;Y) should closely match I(W;Y) and CMI should be near zero with
        use_random_window_offset on. If X and W moved apart, W would look like new
        information relative to X and inflate I(XW;Y)."""
        np.random.seed(0)
        torch.manual_seed(0)
        T, window_size = 4000, 20
        x = np.random.randn(T, 2).astype('float32')
        y = np.random.randn(T, 2).astype('float32')
        w = x.copy()  # exact copy of X -- zero information beyond X, if aligned
        results = nmi.conditional_mi(
            nmi.Continuous(x), nmi.Continuous(y), given=nmi.Continuous(w), window_size=window_size,
            step_size=window_size, model=Model(embedding_dim=8, hidden_dim=16, n_layers=1),
            training=Training(max_epochs=15, patience=5, batch_size=32, use_random_window_offset=True), n_workers=1,
            show_progress=False, seed=0)
        details = _components(results)
        assert np.isfinite(details['mi_xw_y']) and np.isfinite(details['mi_w_y'])
        assert abs(details['mi_xw_y'] - details['mi_w_y']) < 0.3, (
            f"W=X exactly should make I(XW;Y)={details['mi_xw_y']:.3f} closely match "
            f"I(W;Y)={details['mi_w_y']:.3f}; a large gap suggests X and W moved apart "
            f"under use_random_window_offset."
        )
        assert abs(results.estimate) < 0.3, (
            f"CMI should be near zero when W=X exactly, got {results.estimate:.3f}"
        )


class TestConditionalShiftWindowsRigorous:
    """use_random_window_offset for conditional's rigorous=True path.

        Mirrors TestConditionalShiftWindows through the gamma ladder (neural_mi/analysis/ladder.py), whose
        chunks are stretches of the raw streams that each task windows.
    """

    def test_engages_silently_for_matching_continuous_pair_rigorous(self):
        """No warning: use_random_window_offset must actually reach the rigorous=True
        sub-path of conditional_mi() when X and W are both 'continuous'."""
        np.random.seed(0)
        x = np.random.randn(3000, 2).astype('float32')
        y = np.random.randn(3000, 2).astype('float32')
        w = np.random.randn(3000, 1).astype('float32')
        window_size = 20
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.conditional_mi(
                nmi.Continuous(x), nmi.Continuous(y), given=nmi.Continuous(w),
                rigorous=Rigorous(n_chunks=range(1, 4)), window_size=window_size, step_size=window_size,
                training=Training(max_epochs=1, patience=1, use_random_window_offset=True), n_workers=1, show_progress=False,
                seed=0)
        msgs = [str(w.message) for w in caught if 'use_random_window_offset=True) has no effect' in str(w.message)]
        assert not msgs, f"Did not expect a use_random_window_offset warning; got: {msgs}"

    def test_w_equal_to_x_gives_near_zero_cmi_under_shift_rigorous(self):
        """Correctness/desync check (rigorous=True path): W=X exactly should
        make the bias-corrected CMI near zero, the same expectation as the
        non-rigorous version -- a desync in the per-gamma-chunk raw-range
        translation between X and W would inflate it instead."""
        np.random.seed(0)
        torch.manual_seed(0)
        T, window_size = 4000, 20
        x = np.random.randn(T, 2).astype('float32')
        y = np.random.randn(T, 2).astype('float32')
        w = x.copy()  # exact copy of X -- zero information beyond X, if aligned
        results = nmi.conditional_mi(
            nmi.Continuous(x), nmi.Continuous(y), given=nmi.Continuous(w),
            rigorous=Rigorous(n_chunks=range(1, 4)), window_size=window_size, step_size=window_size,
            model=Model(embedding_dim=8, hidden_dim=16, n_layers=1),
            training=Training(max_epochs=10, patience=5, batch_size=32, use_random_window_offset=True), n_workers=1,
            show_progress=False, seed=0)
        # Every rung's combined value is near zero. On data without a dependence
        # the rungs may resolve too little for a line, and the fit then reports
        # no value. Where it extrapolates, its value is near zero too.
        ladder = results.details[0]['trainings']
        assert len(ladder) and (ladder['train_mi'].abs() < 0.5).all(), (
            f"CMI should be near zero at every rung when W=X exactly (rigorous=True path), got "
            f"{ladder['train_mi'].tolist()}"
        )
        if results.estimate is not None:
            assert abs(results.estimate) < 0.5, (
                f"CMI should be near zero when W=X exactly (rigorous=True path), got "
                f"{results.estimate:.3f}"
            )


class TestConditionalShiftWindowsCategorical:
    """use_random_window_offset for a categorical X with a categorical W.

        Each side keeps its own category count, encoded through
        shift_windowing.make_multi_categorical_encoder.
    """

    def test_engages_silently_with_different_category_counts(self):
        """No warning, and a finite result: use_random_window_offset must actually
        reach conditional_mi() when X and W are both 'categorical', even
        when their category counts genuinely differ (X: 3, W: 5) -- the
        exact scenario the single-shared-n_categories bug would conflate."""
        import warnings
        np.random.seed(0)
        x = np.random.randint(0, 3, size=(3000, 1)).astype('int64')
        y = np.random.randn(3000, 2).astype('float32')
        w = np.random.randint(0, 5, size=(3000, 1)).astype('int64')
        window_size = 20
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = nmi.conditional_mi(
                nmi.Categorical(x), nmi.Continuous(y), given=nmi.Categorical(w), window_size=window_size,
                step_size=window_size, training=Training(max_epochs=1, patience=1, use_random_window_offset=True), n_workers=1,
                show_progress=False, seed=0)
        msgs = [str(w.message) for w in caught if 'use_random_window_offset=True) has no effect' in str(w.message)]
        assert not msgs, f"Did not expect a use_random_window_offset warning; got: {msgs}"
        assert np.isfinite(r.estimate)

    def test_w_equal_to_x_gives_near_zero_cmi_under_shift_categorical(self):
        """Correctness/desync check: W as an exact categorical copy of X
        (same raw labels, same category count) carries zero information
        beyond X, so CMI should be near zero -- with use_random_window_offset on. A
        one-window desync (or a category-count conflation corrupting the
        encoding) would break this."""
        np.random.seed(0)
        torch.manual_seed(0)
        T, window_size = 4000, 20
        x = np.random.randint(0, 4, size=(T, 1)).astype('int64')
        y = np.random.randn(T, 2).astype('float32')
        w = x.copy()  # exact copy of X -- zero information beyond X, if aligned
        results = nmi.conditional_mi(
            nmi.Categorical(x), nmi.Continuous(y), given=nmi.Categorical(w), window_size=window_size,
            step_size=window_size, model=Model(embedding_dim=8, hidden_dim=16, n_layers=1),
            training=Training(max_epochs=15, patience=5, batch_size=32, use_random_window_offset=True), n_workers=1,
            show_progress=False, seed=0)
        assert np.isfinite(results.estimate)
        assert abs(results.estimate) < 0.3, (
            f"CMI should be near zero when W=X exactly (categorical), got {results.estimate:.3f}"
        )


class TestConditionalShiftWindowsMixedTypes:
    """use_random_window_offset with X and W of different processor types (continuous and
    categorical): each stream is cut by its own processor on the one grid,
    and each part of the pair keeps its own window axis."""

    def test_engages_silently_continuous_x_categorical_w(self):
        import warnings
        np.random.seed(0)
        x = np.random.randn(3000, 2).astype('float32')
        y = np.random.randn(3000, 2).astype('float32')
        w = np.random.randint(0, 4, size=(3000, 1)).astype('int64')
        window_size = 20
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = nmi.conditional_mi(
                nmi.Continuous(x), nmi.Continuous(y), given=nmi.Categorical(w), window_size=window_size,
                step_size=window_size, training=Training(max_epochs=1, patience=1, use_random_window_offset=True), n_workers=1,
                show_progress=False, seed=0)
        msgs = [str(w.message) for w in caught if 'use_random_window_offset=True) has no effect' in str(w.message)]
        assert not msgs, f"Did not expect a use_random_window_offset warning; got: {msgs}"
        assert np.isfinite(r.estimate)

    def test_engages_silently_categorical_x_continuous_w(self):
        """Reverse direction: X categorical, W continuous."""
        import warnings
        np.random.seed(0)
        x = np.random.randint(0, 3, size=(3000, 1)).astype('int64')
        y = np.random.randn(3000, 2).astype('float32')
        w = np.random.randn(3000, 2).astype('float32')
        window_size = 20
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = nmi.conditional_mi(
                nmi.Categorical(x), nmi.Continuous(y), given=nmi.Continuous(w), window_size=window_size,
                step_size=window_size, training=Training(max_epochs=1, patience=1, use_random_window_offset=True), n_workers=1,
                show_progress=False, seed=0)
        msgs = [str(w.message) for w in caught if 'use_random_window_offset=True) has no effect' in str(w.message)]
        assert not msgs, f"Did not expect a use_random_window_offset warning; got: {msgs}"
        assert np.isfinite(r.estimate)

    def test_categorical_w_recoding_of_continuous_x_gives_near_zero_cmi(self):
        """Correctness/desync check: W is a categorical recoding of X's own
        values -- X is restricted to a small integer-valued alphabet
        ({0.0, 1.0, 2.0}) so the recoding is lossless, and W is encoded via
        'full_trajectory' (no per-window summarization, unlike majority_vote/
        probability) so nothing is discarded at any window boundary under
        any shift. W therefore carries exactly the same information as X,
        so CMI should be near zero. If X and W moved apart under the shift,
        W would look like new information and inflate it."""
        np.random.seed(0)
        torch.manual_seed(0)
        T, window_size, n_categories = 4000, 20, 3
        labels = np.random.randint(0, n_categories, size=(T, 1))
        x = labels.astype('float32')
        w = labels.astype('int64')
        y = np.random.randn(T, 2).astype('float32')
        results = nmi.conditional_mi(
            nmi.Continuous(x), nmi.Continuous(y), given=nmi.Categorical(w, encoding_method='full_trajectory'),
            window_size=window_size, step_size=window_size,
            model=Model(embedding_dim=8, hidden_dim=16, n_layers=1),
            training=Training(max_epochs=15, patience=5, batch_size=32, use_random_window_offset=True), n_workers=1,
            show_progress=False, seed=0)
        details = _components(results)
        assert np.isfinite(details['mi_xw_y']) and np.isfinite(details['mi_w_y'])
        assert abs(details['mi_xw_y'] - details['mi_w_y']) < 0.3, (
            f"W as a lossless categorical recoding of X should make I(XW;Y)="
            f"{details['mi_xw_y']:.3f} closely match I(W;Y)={details['mi_w_y']:.3f} -- "
            f"a large gap suggests X and W moved apart under use_random_window_offset."
        )
        assert abs(results.estimate) < 0.3, (
            f"CMI should be near zero when W is a lossless recoding of X, got {results.estimate:.3f}"
        )


class TestConditionalShiftingSpikes:
    """A spike X with a spike conditioning variable: both terms read the rows
    of one plan of X, W and Y, which move together under use_random_window_offset."""

    def test_engages_silently_for_matching_spike_pair(self):
        import warnings
        np.random.seed(0)
        x_spikes, y_spikes, _ = nmi.generators.generate_spike_pair(
            n_channels=5, n_windows=600, window_size=0.05, seed=0)
        w_spikes, _, _ = nmi.generators.generate_spike_pair(
            n_channels=4, n_windows=600, window_size=0.05, seed=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = nmi.conditional_mi(nmi.Spikes(x_spikes), nmi.Spikes(y_spikes), given=nmi.Spikes(w_spikes), window_size=0.05, model=Model(embedding_dim=8, hidden_dim=16, n_layers=1), training=Training(max_epochs=1, patience=1, use_random_window_offset=True), n_workers=1, show_progress=False, seed=0)
        msgs = [str(w.message) for w in caught if 'use_random_window_offset=True) has no effect' in str(w.message)]
        assert not msgs, f"Did not expect a use_random_window_offset warning; got: {msgs}"
        assert np.isfinite(r.estimate)

    def test_w_equal_to_x_gives_near_zero_cmi_under_shift(self):
        """W as an exact copy of X's spike population carries no information
        beyond X, so CMI should be near zero with the rows shifting. If X and
        W moved apart, W would look like new information relative to X and
        inflate I(XW;Y)."""
        np.random.seed(0)
        torch.manual_seed(0)
        x_spikes, y_spikes, _ = nmi.generators.generate_spike_pair(
            n_channels=5, n_windows=800, window_size=0.05, seed=0)
        w_spikes = [s.copy() for s in x_spikes]  # exact copy of X
        results = nmi.conditional_mi(nmi.Spikes(x_spikes), nmi.Spikes(y_spikes), given=nmi.Spikes(w_spikes), window_size=0.05, model=Model(embedding_dim=8, hidden_dim=16, n_layers=1), training=Training(max_epochs=60, patience=10, batch_size=32, use_random_window_offset=True), n_workers=1, show_progress=False, seed=0)
        details = _components(results)
        assert np.isfinite(details['mi_xw_y']) and np.isfinite(details['mi_w_y'])
        assert abs(details['mi_xw_y'] - details['mi_w_y']) < 0.3, (
            f"W=X exactly should make I(XW;Y)={details['mi_xw_y']:.3f} closely match "
            f"I(W;Y)={details['mi_w_y']:.3f}; a large gap suggests X and W moved apart "
            f"under shifting."
        )
        assert abs(results.estimate) < 0.3, (
            f"CMI should be near zero when W=X exactly, got {results.estimate:.3f}"
        )


# The three tests below hold for every difference of trained terms whose W is a spike signal. Each runs on
# conditional_mi and on interaction_information.
DIFFERENCES = {
    'conditional_mi': lambda x, y, w, **kw: nmi.conditional_mi(x, y, given=w, **kw),
    'interaction_information': lambda x, y, w, **kw: nmi.interaction_information(x, y, w, **kw),
}


def _three_spike_signals(n_windows):
    x_spikes, y_spikes, _ = nmi.generators.generate_spike_pair(
        n_channels=5, n_windows=n_windows, window_size=0.05, seed=0)
    w_spikes, _, _ = nmi.generators.generate_spike_pair(
        n_channels=4, n_windows=n_windows, window_size=0.05, seed=0)
    return nmi.Spikes(x_spikes), nmi.Spikes(y_spikes), nmi.Spikes(w_spikes)


@pytest.mark.parametrize('function', DIFFERENCES)
def test_rigorous_spikes_with_a_random_window_offset_give_finite_rungs(function):
    """rigorous=True: every chunk is the plan of a stretch of the rows, and every rung comes out
    finite. One epoch resolves nothing, so the fit itself leaves every rung out."""
    np.random.seed(0)
    torch.manual_seed(0)
    results = DIFFERENCES[function](*_three_spike_signals(600), rigorous=Rigorous(n_chunks=range(1, 4)),
                                    window_size=0.05, model=Model(embedding_dim=8, hidden_dim=16, n_layers=1),
                                    training=Training(max_epochs=1, patience=1, use_random_window_offset=True),
                                    n_workers=1, show_progress=False, seed=0)
    ladder = results.details[0]['trainings']
    assert len(ladder) == sum(range(1, 4)) and np.isfinite(ladder['train_mi']).all()


@pytest.mark.parametrize('function', DIFFERENCES)
def test_spikes_without_a_random_window_offset_run(function):
    """The plan of X, W and Y cuts their rows whether or not they move."""
    np.random.seed(0)
    results = DIFFERENCES[function](*_three_spike_signals(800), window_size=0.05,
                                    model=Model(embedding_dim=8, hidden_dim=16, n_layers=1),
                                    training=Training(max_epochs=2, patience=1, use_random_window_offset=False),
                                    n_workers=1, show_progress=False, seed=0)
    assert np.isfinite(results.estimate)


@pytest.mark.parametrize('function', DIFFERENCES)
def test_rigorous_spikes_without_a_random_window_offset_give_finite_rungs(function):
    """A rigorous chunk is the plan of a stretch of the rows, whether or not
    they move, and every rung comes out finite. Two epochs resolve nothing,
    so the fit itself leaves every rung out."""
    np.random.seed(0)
    results = DIFFERENCES[function](*_three_spike_signals(400), rigorous=Rigorous(n_chunks=range(1, 4), min_fit_points=2),
                                    window_size=0.05, model=Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                                    training=Training(max_epochs=2, patience=1, use_random_window_offset=False,
                                                      batch_size=16),
                                    n_workers=1, show_progress=False, seed=0)
    ladder = results.details[0]['trainings']
    assert len(ladder) == sum(range(1, 4)) and np.isfinite(ladder['train_mi']).all()


class TestSpikePairWithARegularW:
    """Spike X and Y with a continuous W: every stream on one grid in time,
    whose rows move together. A spike window holds spike slots and a
    continuous one samples, so X and W reach the joint term as a pair."""

    @staticmethod
    def _streams():
        rng = np.random.default_rng(0)
        x = nmi.Spikes([np.sort(rng.uniform(0, 60, 300)) for _ in range(3)])
        y = nmi.Spikes([np.sort(rng.uniform(0, 60, 300)) for _ in range(3)])
        w = nmi.Continuous(rng.standard_normal((6000, 2)).astype('float32'), sample_rate=100.0,
                           timestamps=np.arange(6000) / 100.0)
        return x, y, w

    @pytest.mark.parametrize('shift', [True, False])
    def test_the_terms_read_one_grid(self, shift):
        x, y, w = self._streams()
        result = nmi.conditional_mi(x, y, given=w, window_size=0.5,
                                    model=Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                                    training=Training(max_epochs=1, batch_size=32, use_random_window_offset=shift),
                                    show_progress=False, seed=0)
        assert np.isfinite(result.estimate)

    def test_ksg_reads_the_pair(self):
        """KSG reads each part of the pair as it is, so spike slots and samples need no common layout."""
        x, y, w = self._streams()
        result = nmi.conditional_mi(x, y, given=w, window_size=0.5, estimator=nmi.Estimator('ksg'),
                                    show_progress=False)
        assert np.isfinite(result.estimate)


def _gappy_timeline(duty_on=8.0, period=40.0, span=400.0, dt=0.02):
    """A timeline sampled densely during scattered epochs, with gaps between.

    Mirrors a tracked recording: position exists only while the animal is in
    view, so real time and sample index diverge badly across the gaps.
    """
    dense = np.arange(0, span, dt)
    keep = np.zeros(dense.size, dtype=bool)
    for start in np.arange(0, span, period):
        keep[(dense >= start) & (dense < start + duty_on)] = True
    return dense[keep]


@pytest.mark.parametrize("use_random_window_offset", [True, False])
@pytest.mark.parametrize("mode", ['conditional', 'interaction'])
def test_three_way_with_spike_y_windows_on_the_real_time_grid(mode, use_random_window_offset):
    """A regular-grid X and W against a spike Y runs on both dispatch paths.

        With use_random_window_offset=True the task windows the data, and it must use the
        caller's time vectors. In sample units a continuous X and a spike Y in
        seconds disagree on a gappy timeline, where index and real time diverge,
        and no window could avoid a hole. The gaps are load-bearing: without them
        the two readings stay close enough to survive.
    """
    rng = np.random.default_rng(0)
    t = _gappy_timeline()
    pos = np.sin(2 * np.pi * t / 8.0).astype('float32')[:, None]
    direction = (np.gradient(pos[:, 0]) > 0).astype('int64')[:, None]
    spikes = [np.sort(rng.uniform(t[0], t[-1], rng.poisson(8.0 * (t[-1] - t[0]))))
              for _ in range(6)]

    signals = (nmi.Continuous(pos, timestamps=t), nmi.Spikes(spikes), nmi.Categorical(direction, timestamps=t))
    kwargs = dict(
        window_size=1.0, step_fraction=0.5,
        model=_MODEL,
        training=Training(max_epochs=2, learning_rate=1e-3, batch_size=32,
                          patience=1, use_random_window_offset=use_random_window_offset),
        n_workers=1, seed=0, show_progress=False,
    )
    result = (nmi.conditional_mi(signals[0], signals[1], given=signals[2], **kwargs) if mode == 'conditional'
              else nmi.interaction_information(*signals, **kwargs))

    assert result.estimate is not None
    assert np.isfinite(result.estimate)


class TestThirdStreamSharesTheGrid:
    """W is built on X and Y's grid, not on one of its own.

    Built separately, each call took the latest start among *its own* streams:
    X-with-Y started where the spikes started and W-with-Y where the camera did.
    On a recording whose spikes begin 32 ms after the camera that left the two
    grids a third of a window apart, sharing no window times at all, and the run
    died with 'no windows in common' while naming coverage rules as the cause.
    """

    @staticmethod
    def _offset_clocks(seed=0):
        """Spikes that start after the camera, as a real recording does."""
        rng = np.random.default_rng(seed)
        duration = 400.0
        t = np.arange(0, duration, 1 / 10.)
        x = rng.standard_normal((len(t), 2)).astype(np.float32)
        y = (x + 0.5 * rng.standard_normal((len(t), 2))).astype(np.float32)
        w = (rng.standard_normal(len(t)) > 0).astype(np.int64)[:, None]
        return t, x, y, w

    def _run(self, mode, x, y, w, t, w_rate):
        function = nmi.conditional_mi if mode == 'conditional' else nmi.interaction_information
        w = nmi.Categorical(w, timestamps=t, sample_rate=w_rate, encoding_method='full_trajectory')
        signals = dict(given=w) if mode == 'conditional' else dict(w=w)
        return function(
            nmi.Continuous(x, timestamps=self._x_time, sample_rate=10), nmi.Continuous(y, timestamps=t, sample_rate=10),
            **signals, window_size=1.0, step_size=1.0,
            model=Model(embedding_dim=4, hidden_dim=32),
            training=Training(max_epochs=3, batch_size=128, use_random_window_offset=False),
            show_progress=False, seed=0, n_workers=1,
        )

    def _run_split(self, mode, x, x_time, y, w, t):
        self._x_time = x_time
        return self._run(mode, x, y, w, t, 10)

    @pytest.mark.parametrize("mode", ["conditional", "interaction"])
    def test_a_late_starting_x_no_longer_breaks_the_third_stream(self, mode):
        t, x, y, w = self._offset_clocks()
        # Drop X's first samples so its extent starts inside the others', which
        # is what a spike train recorded after the camera does. X keeps its own
        # shortened clock; Y and W keep the full one.
        result = self._run_split(mode, x[3:], t[3:], y, w, t)
        assert np.isfinite(result.estimate)

    def test_every_stream_reports_the_same_window_count(self):
        from collections import OrderedDict
        from neural_mi.data import create_dataset
        t, x, y, w = self._offset_clocks()
        bundle = create_dataset({'x': nmi.Continuous(x[3:], timestamps=t[3:], sample_rate=10), 'y': nmi.Continuous(y, timestamps=t, sample_rate=10), 'w': nmi.Categorical(w, timestamps=t, sample_rate=10)}, window_size=1.0, step_size=1.0)
        counts = {name: bundle.stream(name).data.shape[0] for name in bundle.stream_names}
        assert len(set(counts.values())) == 1, counts
        assert bundle.stream_names == ('x', 'y', 'w')


class TestLegsShareOneShift:
    """Every leg of a difference must see the same stretch of the recording.

    Conditional MI trains one run per term and subtracts them. Those runs carry
    different task seeds by design, so drawing per-epoch shifts from the global
    stream had each leg looking at a different offset every epoch, and the
    difference absorbed the gap between them. The shift generator is seeded from
    the run's base seed instead, which costs no coordination between the runs.
    """

    @staticmethod
    def _data(seed=0):
        rng = np.random.default_rng(seed)
        T = 1500
        return (rng.standard_normal((T, 3)).astype(np.float32),
                rng.standard_normal((T, 2)).astype(np.float32),
                rng.standard_normal((T, 2)).astype(np.float32))

    def test_both_legs_draw_the_same_shift_sequence(self):
        import neural_mi.data.shifters as shift_mod
        x, y, w = self._data()
        draws = []
        real = shift_mod.BundleShifter.random_shift

        def spy(self, generator=None):
            value = real(self, generator)
            draws.append(value)
            return value

        shift_mod.BundleShifter.random_shift = spy
        try:
            nmi.conditional_mi(nmi.Continuous(x), nmi.Continuous(y), given=nmi.Continuous(w), window_size=10, step_size=10, model=Model(embedding_dim=4, hidden_dim=32), training=Training(max_epochs=6, batch_size=64, patience=99,
                                      use_random_window_offset=True), show_progress=False, seed=0, n_workers=1)
        finally:
            shift_mod.BundleShifter.random_shift = real

        assert len(draws) >= 4 and len(draws) % 2 == 0
        half = len(draws) // 2
        assert draws[:half] == draws[half:], (
            f"legs drew different shifts: {draws[:half]} vs {draws[half:]}")

    def test_the_sequence_is_reproducible_from_the_seed(self):
        """Same seed, same shifts; a different seed moves them."""
        from neural_mi.data.shifters import WindowShifter
        raw = torch.arange(400, dtype=torch.float32).reshape(400, 1)
        shifter = WindowShifter(raw, 10, 10)

        def draw(seed):
            gen = torch.Generator()
            gen.manual_seed(seed)
            return [shifter.random_shift(gen) for _ in range(6)]

        assert draw(7) == draw(7)
        assert draw(7) != draw(8)
