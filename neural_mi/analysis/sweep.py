# neural_mi/analysis/sweep.py
"""Provides the ParameterSweep class for running hyperparameter sweeps.

This module defines the core logic for executing multiple training runs in
parallel across a grid of hyperparameters.
"""
import math
import warnings
import torch
import uuid
from typing import List, Dict, Any, Optional

from neural_mi.analysis.quantity import amplification_factor, combine_terms, warn_combination
from neural_mi.messages import logger, user_stacklevel
from neural_mi.analysis.runner import run_tasks
from neural_mi.models.io import with_model_labels
from neural_mi.analysis.grid import _product, merge_grid_values
from neural_mi.models.embeddings import ENCODERS
from neural_mi.units import mi_report_units
from neural_mi.data.arrays import _ensure_cpu
from neural_mi.defaults import setting
from neural_mi.data.plan import TermRows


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
        elif isinstance(x_data, tuple) and isinstance(x_data[0], torch.Tensor) and x_data[0].ndim == 3:
            # A pair X (BranchedEmbedding's two-tensor input, the joint term
            # of a difference) -- dims become a matching 2-tuple instead of a
            # single int, exactly what BranchedEmbedding's constructor expects
            # as `input_dim`.
            a_data, c_data = x_data
            self.base_params.update({
                'input_dim_x': (a_data.shape[1] * a_data.shape[2], c_data.shape[1] * c_data.shape[2]),
                'input_dim_y': y_data.shape[1] * y_data.shape[2] if y_data is not None else 0,
                'n_channels_x': (a_data.shape[1], c_data.shape[1]),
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
        """One task per point of the grid: the data, the point's parameters and the task's label."""
        tasks = []
        run_id_base = str(uuid.uuid4())
        sweep_grid = sweep_grid or {}
        param_combinations = _product(sweep_grid or {})

        # When data has already been pre-processed (processor ran upstream in run()),
        # the sequential-model check below is not applicable, the tensor is already
        # shaped correctly for GRU/LSTM regardless of what processor_type_x says.
        # The rows of a plan carry their own time axis (neural_mi/data/plan.py).
        _already_preprocessed = isinstance(self.x_data, TermRows) or bool(
            self.base_params.get('processor_params_x', {}) and
            self.base_params.get('processor_params_x', {}).get('preprocessed', False)
        )
        for i_combo, params in enumerate(param_combinations):
            _emb = params.get('embedding_model', setting(self.base_params, 'embedding_model'))
            _proc = params.get('processor_type_x', self.base_params.get('processor_type_x', None))
            if (not _already_preprocessed and _proc is None
                    and getattr(ENCODERS.get(str(_emb).lower()), 'needs_time_axis', False)):
                raise ValueError(
                    f"sweep_grid contains embedding_model='{_emb}'. That encoder needs a time "
                    f"axis. X has no processor and so no time axis. Remove '{_emb}' from the "
                    f"sweep or set Processing(x=...) to a windowed processor."
                )

            current_params = merge_grid_values(self.base_params, params)

            # Each network saved from a grid is named by its grid values.
            current_params = with_model_labels(current_params, **params)

            # Tensors must be on CPU before crossing the process boundary.
            task_data_x = _ensure_cpu(self.x_data)
            task_data_y = _ensure_cpu(self.y_data)

            # The task's label. Its seeds come from its repeat (run_id) and its
            # role (neural_mi/seeds.py). Its place in the grid plays no part.
            task_run_id = f"{run_id_base}_c{i_combo}"
            tasks.append((task_data_x, task_data_y, current_params.copy(), task_run_id))
        
        logger.debug(f"Created {len(tasks)} tasks for the sweep.")
        return tasks

    def run(self, sweep_grid: Dict[str, List], n_workers: Optional[int] = None) -> List[Dict[str, Any]]:
        """Executes the hyperparameter sweep in parallel."""
        results = self._run_parallel(self._prepare_tasks(sweep_grid), n_workers)
        logger.info("Parameter sweep finished.")
        return results


def _joint_marginal_difference(
    joint_x, joint_y, marginal_x, marginal_y,
    base_params: Dict[str, Any], sweep_grid: Optional[Dict[str, Any]], n_workers: int,
    *,
    quantity_name: str,
    joint_label: str, marginal_label: str,
    joint_key: str, marginal_key: str,
    reported: bool = True,
    raw_key: str = 'mi_raw',
    joint_streams: Optional[tuple] = None,
    marginal_streams: Optional[tuple] = None,
) -> tuple:
    """Estimate a chain-rule difference I(joint) - I(marginal) via two
    independent ParameterSweep runs.

    ``joint_streams`` and ``marginal_streams``, when given, name the streams
    behind each term's inputs, ``(x_parts, y)``, for terms whose rows the
    caller built from several streams (transfer entropy): each part's encoder
    scales it as its streams decide (:func:`neural_mi.data.processors.side_scaling`).

    Shared by conditional MI (I(X;Y|W) = I(XW;Y) - I(W;Y)) and transfer
    entropy in both directions (TE(X→Y) = I(xy_past;y_future) -
    I(y_past;y_future), and the same with X/Y swapped for TE(Y→X)). All
    three follow the identical joint/marginal/difference/negative-value-warning
    pattern and differ only in which arrays go in and what the quantity is
    called in log and error messages.

    Parameters
    ----------
    joint_x, joint_y
        Data for the joint-sweep ParameterSweep(x_data=joint_x, y_data=joint_y):
        rows, or the term's streams of a row plan
        (:class:`~neural_mi.data.plan.TermRows`) with ``joint_y=None``.
    marginal_x, marginal_y
        Data for the marginal-sweep ParameterSweep(x_data=marginal_x, y_data=marginal_y).
    quantity_name : str
        Human-readable name of the estimated quantity for log/error/warning
        text, e.g. ``"Conditional MI"`` or ``"TE(X→Y)"``.
    joint_label, marginal_label : str
        The two MI terms' names for log text, e.g. ``"XZ;Y"`` / ``"Z;Y"``.
    joint_key, marginal_key : str
        The caller's result-dict key names for the two component MI values,
        named in the negative-value warning so a user knows where to find them.
    reported : bool, optional
        ``True`` when the difference is the quantity the caller reads: it is
        checked with :func:`warn_combination` and returned as 0 when it comes
        out negative, and :func:`combine_terms` warns about the terms that
        failed or learned nothing. Pass ``False`` when it is one term of a
        larger quantity, whose caller combines and checks that quantity itself.
    raw_key : str, optional
        Where the caller keeps the measured value, named in the warning.

    Returns
    -------
    tuple[float, float, float, list, list, tuple[list, list]]
        ``(difference, mi_joint, mi_marginal, results_joint, results_marginal,
        per_run)``. The terms are combined by :func:`combine_terms`: the means
        and the difference are over the repeats in which both terms have a
        value, NaN when there are none. ``per_run`` holds the two terms' values
        in those repeats, which :func:`combined_spread` turns into the spread of
        the difference.
    """
    logger.info(f"{quantity_name}: estimating I({marginal_label})...")
    sweep_marginal = ParameterSweep(x_data=marginal_x, y_data=marginal_y,
                                    base_params={**with_model_labels(base_params, component=marginal_key),
                                                 '_difference_term': True,
                                                 **({'_term_streams': marginal_streams} if marginal_streams else {})})
    results_marginal = sweep_marginal.run(sweep_grid=sweep_grid or {}, n_workers=n_workers)

    logger.info(f"{quantity_name}: estimating I({joint_label})...")
    joint_params = {**with_model_labels(base_params, component=joint_key), '_difference_term': True,
                    **({'_term_streams': joint_streams} if joint_streams else {})}
    sweep_joint = ParameterSweep(x_data=joint_x, y_data=joint_y, base_params=dict(joint_params))
    results_joint = sweep_joint.run(sweep_grid=sweep_grid or {}, n_workers=n_workers)

    if not any('train_mi' in r for r in results_joint):
        raise RuntimeError(f"{quantity_name}: all I({joint_label}) runs failed, no valid train_mi values.")
    if not any('train_mi' in r for r in results_marginal):
        raise RuntimeError(f"{quantity_name}: all I({marginal_label}) runs failed, no valid train_mi values.")
    combined = combine_terms([(joint_label, joint_key, results_joint, 1),
                              (marginal_label, marginal_key, results_marginal, -1)],
                             quantity_name=quantity_name, warn=reported)
    mi_joint, mi_marginal = combined['means'][joint_key], combined['means'][marginal_key]
    difference = combined['value']
    per_run = combined['per_run']

    amp = amplification_factor([mi_joint, mi_marginal], difference)
    # Report in the units the caller asked for. These values are nats internally
    # and the frame is converted downstream, so a message quoting the raw value
    # would not match the number the caller ends up reading.
    _scale, _units = mi_report_units(base_params)
    logger.info(
        f"{quantity_name}: I({joint_label})={mi_joint * _scale:.4f}, "
        f"I({marginal_label})={mi_marginal * _scale:.4f}, "
        f"difference={difference * _scale:.4f} {_units}, "
        f"amplification factor={amp:.1f}x."
    )

    if reported and not math.isnan(difference):
        warn_combination(quantity_name, difference, (joint_label, mi_joint, joint_key),
                         [(marginal_label, mi_marginal, marginal_key)], base_params,
                         raw_key=raw_key)
        difference = max(difference, 0.0)
    return difference, mi_joint, mi_marginal, results_joint, results_marginal, per_run
