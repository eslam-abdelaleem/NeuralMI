# tests/test_reproducibility.py
"""Tests that random_seed actually reproduces results across separate run()
calls, at any n_workers, as documented in run()'s own docstring.

Found via a broad correctness audit: the grid handling of a sweep (now estimate.grid_tasks)
and the tasks of the gamma ladder (now analysis/ladder.py) built each task's run_id
with a fresh `str(uuid.uuid4())` prefix on every call. task.py then derived
the per-task training seed by hashing that run_id -- so the effective seed
differed on every single run() invocation regardless of an explicit
random_seed, even with n_workers=1. Every task now seeds itself from the
call's seed, its repeat and its role (neural_mi/seeds.py), never from the
display-only run_id. tests/test_seeds.py checks the rule itself.
"""
import numpy as np
import neural_mi as nmi
from neural_mi import Model, Training, Split


_MODEL = Model(embedding_dim=8, hidden_dim=16)
_TRAINING = Training(n_epochs=3, batch_size=64)
_SPLIT = Split(mode='random')


def _make_data(seed=0, n=300):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 1)).astype(np.float32)
    y = (x + 0.1 * rng.normal(size=(n, 1))).astype(np.float32)
    return x, y


class TestEstimateModeReproducibility:

    def test_same_seed_reproduces_across_separate_calls(self):
        x, y = _make_data()

        def run_once():
            return nmi.run(x, y, mode='estimate', model=_MODEL, training=_TRAINING,
                           split=_SPLIT, seed=42, n_workers=1, show_progress=False).mi_estimate

        assert run_once() == run_once() == run_once()

    def test_different_seeds_need_not_reproduce(self):
        """The fixture exercises real randomness, so a random_seed that is
                ignored entirely cannot pass the test above vacuously.
        """
        x, y = _make_data()
        r1 = nmi.run(x, y, mode='estimate', model=_MODEL, training=_TRAINING,
                    split=_SPLIT, seed=1, n_workers=1, show_progress=False).mi_estimate
        r2 = nmi.run(x, y, mode='estimate', model=_MODEL, training=_TRAINING,
                    split=_SPLIT, seed=2, n_workers=1, show_progress=False).mi_estimate
        assert r1 != r2


class TestSweepModeReproducibility:

    def test_sweep_reproduces_across_separate_calls(self):
        x, y = _make_data()

        def run_once():
            result = nmi.run(x, y, mode='sweep', sweep_grid={'run_id': list(range(3))},
                             model=_MODEL, training=_TRAINING, split=_SPLIT,
                             seed=7, n_workers=1, show_progress=False)
            return result.runs['train_mi'].tolist()

        assert run_once() == run_once()

    def test_sweep_tasks_get_distinct_seeds(self):
        """Different run_id values within one sweep must not collapse onto
        the same task_seed (that would defeat the point of averaging over
        repeats to estimate variance)."""
        x, y = _make_data()
        result = nmi.run(x, y, mode='sweep', sweep_grid={'run_id': list(range(3))},
                         model=_MODEL, training=_TRAINING, split=_SPLIT,
                         seed=7, n_workers=1, show_progress=False)
        train_mis = result.runs['train_mi'].tolist()
        assert len(set(train_mis)) > 1

    def test_role_does_not_leak_into_dataframe(self):
        x, y = _make_data()
        result = nmi.run(x, y, mode='sweep', sweep_grid={'run_id': list(range(2))},
                         model=_MODEL, training=_TRAINING, split=_SPLIT,
                         seed=7, n_workers=1, show_progress=False)
        assert '_role' not in result.runs.columns
        assert '_role' not in result.dataframe.columns


class TestRigorousModeReproducibility:

    def test_rigorous_reproduces_across_separate_calls(self):
        x, y = _make_data(n=400)

        def run_once():
            result = nmi.run(x, y, mode='rigorous', model=_MODEL, training=_TRAINING,
                             split=_SPLIT, rigorous={'gamma_range': range(1, 4), 'min_gamma_points': 2},
                             seed=11, n_workers=1, show_progress=False)
            return result.details[0]['trainings']['train_mi'].tolist()

        assert run_once() == run_once()

    def test_role_does_not_leak_into_rigorous_dataframe(self):
        x, y = _make_data(n=400)
        result = nmi.run(x, y, mode='rigorous', model=_MODEL, training=_TRAINING,
                         split=_SPLIT, rigorous={'gamma_range': range(1, 4), 'min_gamma_points': 2},
                         seed=11, n_workers=1, show_progress=False)
        assert '_role' not in result.runs.columns
        assert '_role' not in result.dataframe.columns


class TestReproducibilityUnderParallelism:
    """Results do not depend on n_workers beyond float rounding.

        `run_training_task` re-seeds random/numpy/torch inside each worker from
        the call's seed, the task's repeat and its role, which makes worker count
        and scheduling order irrelevant to what each task draws. These pin that
        for the shared task path and for the two modes that dispatch differently.

        A worker process can still round the last digits differently from the
        calling process. On CI's Linux runners one dimensionality fit read
        0.0598410 in the calling process and 0.0598396 in a worker, a relative
        2e-5, while on a Mac the two match bit for bit. A neighbouring seed moves
        each value these tests compare by 39% or more, so they compare to a
        relative 1e-3.
    """

    rtol = 1e-3

    def test_repeats_match_between_serial_and_parallel(self):
        x, y = _make_data()
        # Two repeats, so n_workers=2 has two networks to run side by side.
        kw = dict(mode='sweep', model=_MODEL, training=_TRAINING,
                  split=_SPLIT, seed=42, show_progress=False,
                  sweep_grid={'run_id': [0, 1]})
        serial = nmi.run(x, y, n_workers=1, **kw).runs['mi'].to_numpy()
        parallel = nmi.run(x, y, n_workers=2, **kw).runs['mi'].to_numpy()
        np.testing.assert_allclose(parallel, serial, rtol=self.rtol)

    def test_no_reproducibility_warning_is_emitted(self):
        import warnings
        x, y = _make_data()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.run(x, y, mode='sweep', model=_MODEL, training=_TRAINING,
                    split=_SPLIT, seed=42, n_workers=2, sweep_grid={'run_id': [0, 1]},
                    show_progress=False)
        assert not any('eproducibility' in str(w.message) for w in caught)

    def test_dimensionality_matches_between_serial_and_parallel(self):
        from neural_mi import Dimensionality
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 4)).astype(np.float32)
        y = (x @ rng.normal(size=(4, 4)) + 0.2 * rng.normal(size=(400, 4))).astype(np.float32)
        kw = dict(mode='dimensionality', model=Model(hidden_dim=16),
                  training=_TRAINING, split=_SPLIT, seed=5, show_progress=False,
                  dimensionality=Dimensionality(n_restarts=2, reference_dim=4,
                                                embedding_dims=[1, 2]))
        # mode='dimensionality' has no mi_estimate; its result is the curve over
        # embedding dimensions and the reading, so compare those.
        r1, r2 = nmi.run(x, y, n_workers=1, **kw), nmi.run(x, y, n_workers=2, **kw)
        for col in ('mi_curve', 'mi_best', 'pr_singular_mean'):
            np.testing.assert_allclose(r2.dataframe[col].to_numpy(), r1.dataframe[col].to_numpy(),
                                       rtol=self.rtol, err_msg=col)
        assert r1.get('dimension_at_most') == r2.get('dimension_at_most')

    def test_pairwise_matches_between_serial_and_parallel(self):
        rng = np.random.default_rng(0)
        d = rng.normal(size=(300, 4)).astype(np.float32)
        kw = dict(mode='pairwise', model=Model(embedding_dim=4, hidden_dim=16),
                  training=_TRAINING, split=_SPLIT, seed=3, show_progress=False)
        m1 = np.asarray(nmi.run(d, n_workers=1, **kw).get('mi_matrix'))
        m2 = np.asarray(nmi.run(d, n_workers=2, **kw).get('mi_matrix'))
        np.testing.assert_allclose(np.nan_to_num(m2), np.nan_to_num(m1), rtol=self.rtol)


class TestCudnnFlagsAreRestored:

    def test_flags_have_their_earlier_values_after_a_call_and_after_an_error(self):
        import pytest
        import torch
        x, y = _make_data()
        flags = torch.backends.cudnn
        before = (flags.deterministic, flags.benchmark)
        try:
            flags.deterministic, flags.benchmark = False, True
            nmi.run(x, y, mode='estimate', model=_MODEL, training=_TRAINING, split=_SPLIT,
                    seed=1, n_workers=1, show_progress=False)
            assert (flags.deterministic, flags.benchmark) == (False, True)
            with pytest.raises(Exception):
                nmi.run(x, y[:10], mode='estimate', model=_MODEL, training=_TRAINING,
                        split=_SPLIT, seed=1, n_workers=1, show_progress=False)
            assert (flags.deterministic, flags.benchmark) == (False, True)
        finally:
            flags.deterministic, flags.benchmark = before
