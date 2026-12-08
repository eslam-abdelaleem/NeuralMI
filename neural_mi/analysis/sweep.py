# neural_mi/analysis/sweep.py
"""Provides the ParameterSweep class for running hyperparameter sweeps.

This module defines the core logic for executing multiple training runs in
parallel across a grid of hyperparameters.
"""
import warnings
import torch
from typing import List, Dict, Any, Optional

from neural_mi.messages import logger, user_stacklevel
from neural_mi.analysis.estimate import grid_tasks
from neural_mi.analysis.runner import run_tasks
from neural_mi.defaults import setting


class ParameterSweep:
    """Manages the execution of a hyperparameter sweep.

    This class prepares and distributes training tasks across multiple processes
    to efficiently explore a grid of hyperparameters.
    """
    def __init__(self, x_data, y_data, base_params):
        """
        Parameters
        ----------
        x_data : torch.Tensor
            Data for variable X.
        y_data : torch.Tensor
            Data for variable Y.
        base_params : Dict[str, Any]
            A dictionary of fixed parameters for the MI estimator's trainer.
        """
        self.x_data, self.y_data = x_data, y_data
        self.base_params = base_params.copy()

        # If data is already a tensor (processed), we can infer dimensions
        if isinstance(x_data, torch.Tensor) and x_data.ndim == 3:
            self.base_params.update({
                'input_dim_x': x_data.shape[1] * x_data.shape[2],
                'input_dim_y': y_data.shape[1] * y_data.shape[2] if y_data is not None else 0,
                'n_channels_x': x_data.shape[1],
                'n_channels_y': y_data.shape[1] if y_data is not None else 0,
            })

    def _run_parallel(self, tasks: List[tuple], n_workers: Optional[int] = None) -> List[Dict[str, Any]]:
        """Run prepared training tasks with the runner (neural_mi/analysis/runner.py)."""
        if not tasks:
            warnings.warn("No tasks to run. Your sweep_grid might be empty.",
                          UserWarning, stacklevel=user_stacklevel())
            return []
        return run_tasks(tasks, n_workers=n_workers or 1, desc="Sweep",
                         show_progress=setting(self.base_params, 'show_progress'))

    def _prepare_tasks(self, sweep_grid: Dict[str, List]) -> List[tuple]:
        """One task per point of the grid (neural_mi/analysis/estimate.py, grid_tasks)."""
        return grid_tasks(self.x_data, self.y_data, self.base_params, sweep_grid)

    def run(self, sweep_grid: Dict[str, List], n_workers: Optional[int] = None) -> List[Dict[str, Any]]:
        """Executes the hyperparameter sweep in parallel."""
        results = self._run_parallel(self._prepare_tasks(sweep_grid), n_workers)
        logger.info("Parameter sweep finished.")
        return results
