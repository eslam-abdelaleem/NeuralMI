# neural_mi/data/dataset.py
"""The rows that one task trains on.

A task trains a network on the rows of X and of Y of one term (:meth:`neural_mi.data.plan.RowPlan.build`).
:class:`RowsDataset` holds them together with what the trainer reads beside them: the shifter that moves
them each epoch, the identity that says which rows they are and the windows that the plan kept.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
from torch.utils.data import Dataset

from neural_mi.devices import get_device


def storage_device(device=None, data_device='cpu') -> torch.device:
    """The device that holds the rows of a dataset: the compute device ``device`` with
    ``data_device='auto'``, the CPU by default, or ``data_device`` itself."""
    if data_device == 'auto':
        return get_device(device)
    if data_device is None or str(data_device) == 'cpu':
        return torch.device('cpu')
    return torch.device(str(data_device))


def placed(rows, device: torch.device):
    """The rows on ``device``: a tensor, or the pair (rest of X, conditioning set) of the joint term of a
    difference."""
    if isinstance(rows, tuple):
        return tuple(part.to(device) for part in rows)
    return rows.to(device)


def _take(rows, idx):
    if isinstance(rows, tuple):
        return tuple(part[idx] for part in rows)
    return rows[idx]


def _count(rows) -> int:
    return len(rows[0]) if isinstance(rows, tuple) else len(rows)


@dataclass(eq=False)
class RowsDataset(Dataset):
    """The rows of X and Y that one task trains on, one row of each for every index.

    ``x_data`` holds the rows of X: a tensor whose first axis counts the rows, or the pair (rest of X,
    conditioning set) of the joint term of a difference. ``y_data`` holds the rows of Y. ``shifter`` moves
    the rows each epoch when the windows shift (its ``windows_at`` gives the rows at an offset).
    ``identity`` says which rows they are (:func:`neural_mi.data.rows.row_identity`). ``retention`` is
    ``(built, retained, share)`` for the windows that the plan kept, or ``None`` for rows that were passed in
    built. X and Y whose rows do not line up one for one are refused, as every call refuses them.
    """
    x_data: Any = field(repr=False)
    y_data: Any = field(default=None, repr=False)
    shifter: Any = None
    identity: Optional[Dict[str, Any]] = None
    retention: Optional[Tuple[int, int, float]] = None

    def __post_init__(self):
        if self.y_data is not None:
            from neural_mi.data.plan import rows_line_up
            rows_line_up({'x': _count(self.x_data), 'y': _count(self.y_data)})

    def replace_rows(self, x_data, y_data) -> None:
        """Put the rows of an epoch in place of the current ones, as the shifter gives them."""
        self.x_data, self.y_data = x_data, y_data

    def __len__(self) -> int:
        return _count(self.x_data)

    def __getitem__(self, idx):
        return _take(self.x_data, idx), (self.y_data[idx] if self.y_data is not None else None)
