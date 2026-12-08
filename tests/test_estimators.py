# tests/test_estimators.py
import pytest
import numpy as np
import torch
import neural_mi as nmi
from neural_mi import Model, Training, Estimator, Processing
from neural_mi.estimators import ESTIMATORS, infonce_lower_bound, smile_lower_bound

class TestEstimators:
    @pytest.fixture
    def scores(self):
        return torch.randn(64, 64)

    def test_infonce_bound(self, scores):
        mi = infonce_lower_bound(scores)
        assert isinstance(mi, torch.Tensor) and mi.ndim == 0

    def test_smile_bound(self, scores):
        mi = smile_lower_bound(scores)
        assert isinstance(mi, torch.Tensor) and mi.ndim == 0

    def test_smile_clips_only_the_unpaired_scores(self):
        """Song and Ermon's form: the clip enters the normalising term only. The paired scores count in full,
        so the estimate can exceed twice the clip, and they keep the gradient of the Jensen-Shannon bound."""
        scores = torch.zeros(8, 8)
        scores.fill_diagonal_(20.0)
        assert torch.isclose(smile_lower_bound(scores, clip=5.0), torch.tensor(20.0))
        scores = torch.full((8, 8), 9.0)
        scores.fill_diagonal_(12.0)
        # The unpaired scores of 9 count as 5 in the normalising term.
        assert torch.isclose(smile_lower_bound(scores, clip=5.0), torch.tensor(7.0))
        scores = torch.zeros(8, 8)
        scores.fill_diagonal_(6.0)
        scores.requires_grad_(True)
        smile_lower_bound(scores, clip=5.0).backward()
        assert (scores.grad.diag() > 0).all()

    @pytest.mark.parametrize("estimator_name", ['infonce', 'smile'])
    def test_estimator_accuracy_on_known_data(self, estimator_name):
        """Each estimator recovers a known ground-truth MI through the real API.

        This goes through `nmi.run()`, the configuration the library produces.
        Through `nmi.run()` SMILE is stable across 8 data draws.

        Tolerance measured, not guessed: with the default model and training,
        InfoNCE lands in 2.08-2.12 and SMILE in 1.85-1.89 over three seeds
        against a truth of 2.0, so the worst observed error is ~0.15. 0.6 is
        ~4x that: comfortable against seed noise, and failing an estimator that
        learned nothing.
        """
        ground_truth_mi = 2.0
        x_raw, y_raw = nmi.generators.generate_correlated_gaussians(
            n_samples=2000, dim=5, mi=ground_truth_mi, seed=0
        )
        result = nmi.run(
            np.asarray(x_raw, dtype='float32'), np.asarray(y_raw, dtype='float32'),
            mode='estimate',
            split=nmi.Split(mode='random'),
            estimator=nmi.Estimator(name=estimator_name),
            n_workers=1, show_progress=False, seed=0,
        )
        estimated_mi = result.mi_estimate
        assert abs(estimated_mi - ground_truth_mi) < 0.6, (
            f"{estimator_name} estimated {estimated_mi:.3f} against a "
            f"ground truth of {ground_truth_mi}")

    def test_smile_estimator_with_clip_param_full_pipeline(self):
        """
        Tests that the 'smile' estimator's 'clip' parameter is correctly
        used within the full nmi.run pipeline.
        """
        x_data, y_data = nmi.generators.generate_correlated_gaussians(n_samples=1000, dim=5, mi=3.0)

        model = Model(embedding_dim=8, hidden_dim=32, n_layers=1)
        training = Training(n_epochs=5, batch_size=64, learning_rate=1e-3, patience=3)
        proc = Processing(x='continuous', x_params={'window_size': 1},
                          y='continuous', y_params={'window_size': 1})

        # Run without clipping
        results_unclipped = nmi.run(
            x_data, y_data, mode='estimate', estimator=nmi.Estimator(name='smile'), processing=proc, model=model,
            training=training, verbose=False, seed=42, n_workers=1)

        # Run with a strong clipping value
        results_clipped = nmi.run(
            x_data, y_data, mode='estimate',
            estimator=Estimator(name='smile', params={'clip': 0.1}),  # strong clipping
            processing=proc, model=model, training=training,
            verbose=False, seed=42, n_workers=1
        )

        assert isinstance(results_unclipped.mi_estimate, float)
        assert isinstance(results_clipped.mi_estimate, float)
        # Assert that the clipping had a significant effect on the final result
        import numpy as np
        assert not np.isclose(results_unclipped.mi_estimate, results_clipped.mi_estimate)


@pytest.mark.parametrize('name', sorted(ESTIMATORS))
def test_every_registered_estimator_runs_through_run(name):
    """Every name of ESTIMATORS selects its estimator through run() and gives a finite estimate."""
    import warnings
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 1)).astype('float32')
    y = (x + 0.5 * rng.standard_normal((300, 1))).astype('float32')
    settings = dict(seed=0, verbose=False, show_progress=False)
    if ESTIMATORS[name].trains_network:
        settings.update(model=Model(embedding_dim=4, hidden_dim=16), training=Training(n_epochs=2, batch_size=64),
                        device='cpu')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.run(x, y, estimator=nmi.Estimator(name=name), **settings)
    assert np.isfinite(result.mi_estimate)
