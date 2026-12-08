# tests/test_sweep.py
import warnings
import pytest
import torch
import numpy as np
import neural_mi as nmi
from neural_mi.analysis.estimate import grid_tasks

class TestSweepMechanics:
    def test_prepare_tasks_proc_sweep(self):
        # A grid over a processor setting puts it in the settings of both streams, and the task keeps the data.
        x = np.random.randn(100, 5)
        y = np.random.randn(100, 5)
        tasks = grid_tasks(x, {}, {'window_size': [10]})
        params = tasks[0].settings
        assert params['processor_params_x']['window_size'] == 10
        assert params['processor_params_y']['window_size'] == 10
        assert tasks[0].rows.shape[0] == 100

    def test_prepare_tasks_save_model_path(self):
        x = np.random.randn(10, 5)
        y = np.random.randn(10, 5)
        tasks = grid_tasks(x, {'save_best_model_path': 'model.pth'}, {'dim': [4]})
        from neural_mi.models.io import model_file
        # The labels of a saved network are a field of its task.
        assert tasks[0].labels == {'dim': 4}
        assert model_file(tasks[0].settings['save_best_model_path'], tasks[0].labels) == 'model_dim-4.pth'

    # ------------------------------------------------------------------
    # dataset_device tests
    # ------------------------------------------------------------------

    def test_dataset_device_cpu_default_in_tasks(self):
        """Tasks built without dataset_device default to 'cpu' in params."""
        x = np.random.randn(20, 4)
        y = np.random.randn(20, 4)
        tasks = grid_tasks(x, {}, {})
        params = tasks[0].settings
        # dataset_device should be absent (resolved inside task.py) or 'cpu'
        assert params.get('dataset_device', 'cpu') in ('cpu', None)

    def test_the_tasks_of_a_sweep_build_their_rows_once(self, monkeypatch):
        """Sequential tasks on the same rows read one plan, which builds its rows once in the process."""
        import neural_mi as nmi
        from neural_mi import Model, Training
        from neural_mi.data.plan import RowPlan
        built = []
        real = RowPlan._rows_given
        monkeypatch.setattr(RowPlan, '_rows_given', lambda self: built.append(1) or real(self))

        x = np.random.randn(60, 4, 1)
        y = np.random.randn(60, 4, 1)
        nmi.run(x, y, mode='sweep',
                model=Model(embedding_dim=4, hidden_dim=16, n_layers=1),
                training=Training(n_epochs=1, batch_size=32, patience=1),
                sweep_grid={'embedding_dim': [4, 8]}, n_workers=1)
        assert len(built) == 1

    def test_memory_warning_for_on_device_sweep(self, monkeypatch):
        """More than 20 tasks in sequence with dataset_device other than 'cpu' warn before they train."""
        import warnings
        from neural_mi.analysis import runner
        from neural_mi.analysis.estimate import pair_plan
        from neural_mi.data.plan import PAIR, TermRows
        monkeypatch.setattr(runner, 'run_training_task', lambda task: {})
        monkeypatch.setattr(runner, 'choose_device', lambda tasks, n_workers: 'cpu')
        x = np.random.randn(50, 4, 1)
        y = np.random.randn(50, 4, 1)
        params = {'dataset_device': 'mps', 'n_epochs': 1, 'batch_size': 16, 'patience': 1,
                  'embedding_dim': 4, 'hidden_dim': 8, 'n_layers': 1}
        tasks = grid_tasks(TermRows(pair_plan(x, y, params), PAIR), params,
                           {'embedding_dim': list(range(4, 25))})       # 21 tasks
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            runner.run_tasks(tasks, n_workers=1, show_progress=False)
        warning_msgs = [str(wi.message) for wi in w if issubclass(wi.category, UserWarning)]
        assert any('dataset_device' in m for m in warning_msgs)


class TestTwoTermDifference:
    """The difference of two terms, through the kind of conditional MI (neural_mi/analysis/estimate.py)."""

    @staticmethod
    def _combined(joint_vals, marginal_vals):
        from neural_mi.analysis.quantity import combine_results
        from neural_mi.analysis.quantity import QUANTITIES
        kind = QUANTITIES['conditional']
        results = {'mi_xw_y': [{'train_mi': v} for v in joint_vals],
                   'mi_w_y': [{'train_mi': v} for v in marginal_vals]}
        return kind, combine_results(kind, results)

    def test_computes_correct_difference(self):
        _, combined = self._combined([2.0, 2.2], [0.5, 0.7])
        assert combined['means']['mi_xw_y'] == pytest.approx(2.1)
        assert combined['means']['mi_w_y'] == pytest.approx(0.6)
        assert combined['value'] == pytest.approx(1.5)
        # The per-run values come back so callers can take the spread of the
        # difference, which averaging each component separately cannot give.
        assert combined['per_run'] == ([2.0, 2.2], [0.5, 0.7])

    def test_raises_when_joint_runs_all_fail(self, monkeypatch):
        from collections import OrderedDict
        from neural_mi.analysis import estimate
        from neural_mi.data.plan import RowPlan, Stream
        monkeypatch.setattr(estimate, 'run_tasks', lambda tasks, *a, **k: [{'no_mi_here': True}] * len(tasks))
        plan = RowPlan(OrderedDict((name, Stream(torch.zeros(20, 1, 1))) for name in ('x', 'w', 'y')))
        with pytest.raises(RuntimeError, match="Conditional MI.*I\\(X,W;Y\\)"):
            estimate.estimate_terms(plan, 'conditional', {})

    def test_negative_difference_warns_with_the_keys_of_the_terms(self):
        """The warning names the keys under which the terms are reported."""
        from neural_mi.analysis.estimate import report_combination
        kind, combined = self._combined([0.1], [0.9])
        with pytest.warns(UserWarning, match="mi_xw_y.*mi_w_y"):
            report_combination(kind, combined, {})
        # The producer reports the negative value as 0 and keeps the measured value.
        assert combined['value'] == pytest.approx(-0.8)

    def test_positive_difference_does_not_warn(self):
        from neural_mi.analysis.estimate import report_combination
        kind, combined = self._combined([0.9], [0.1])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            report_combination(kind, combined, {})
        assert not any(issubclass(w.category, UserWarning) for w in caught)


class TestGridValues:
    """Each sweep_grid value is the values to run: an iterable gives one
    configuration per item and anything else is one fixed value."""

    @staticmethod
    def _data():
        return nmi.generators.generate_correlated_gaussians(200, 2, 1.0, use_torch=False, seed=0)

    @pytest.mark.parametrize('values', [
        [4, 8], (4, 8), np.array([4, 8]), torch.tensor([4, 8]), (d for d in [4, 8]), range(4, 9, 4)],
        ids=['list', 'tuple', 'array', 'tensor', 'generator', 'range'])
    def test_every_iterable_gives_one_configuration_per_value(self, values):
        x, y = self._data()
        r = nmi.run(x, y, mode='sweep', sweep_grid={'embedding_dim': values},
                    training=nmi.Training(n_epochs=1), show_progress=False)
        assert r.dataframe['embedding_dim'].tolist() == [4, 8]

    def test_a_single_value_fixes_the_setting(self):
        x, y = self._data()
        r = nmi.run(x, y, mode='sweep', sweep_grid={'embedding_dim': 8, 'run_id': range(2)},
                    training=nmi.Training(n_epochs=1), show_progress=False)
        assert r.dataframe['embedding_dim'].tolist() == [8]
        assert r.runs['embedding_dim'].tolist() == [8, 8]

    def test_a_string_is_one_value_and_not_its_letters(self):
        x, y = self._data()
        r = nmi.run(x, y, mode='sweep', sweep_grid={'embedding_model': 'mlp', 'embedding_dim': [4, 8]},
                    training=nmi.Training(n_epochs=1), show_progress=False)
        assert len(r.dataframe) == 2

    def test_a_dict_is_one_value(self):
        x, y = self._data()
        r = nmi.run(x, y, mode='sweep', estimator='smile',
                    sweep_grid={'estimator_params': {'clip': 5.0}, 'embedding_dim': [4, 8]},
                    training=nmi.Training(n_epochs=1), show_progress=False)
        assert len(r.dataframe) == 2

    def test_an_empty_value_list_is_refused(self):
        x, y = self._data()
        with pytest.raises(ValueError, match="holds no values"):
            nmi.run(x, y, mode='sweep', sweep_grid={'embedding_dim': []},
                    training=nmi.Training(n_epochs=1), show_progress=False)

    def test_a_grid_that_is_not_a_dict_is_refused(self):
        x, y = self._data()
        with pytest.raises(TypeError, match="must be a dict"):
            nmi.run(x, y, mode='sweep', sweep_grid=[('embedding_dim', [4, 8])],
                    training=nmi.Training(n_epochs=1), show_progress=False)
