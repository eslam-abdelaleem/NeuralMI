# neural_mi/data/static.py
import torch
import numpy as np
from abc import ABC, abstractmethod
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


class BaseStaticDataset(Dataset, ABC):
    """Base class for all non-temporal, static datasets."""

    def __init__(self, device=None, data_device='cpu'):
        """
        Parameters
        ----------
        device : str, optional
            Compute device used by the model (CPU/CUDA/MPS). The data is stored on it only with ``data_device='auto'``.
        data_device : str, optional
            Device on which ``self.data`` tensors are stored. Defaults to ``'cpu'``, keeping large dataset allocations in pageable system RAM so the OS can reclaim memory freely between tasks. Pass
            ``'auto'`` to co-locate data with the compute device (useful when
            the same dataset is evaluated many times without reloading, e.g.
            precision analysis).
        """
        self.device = get_device(device)
        self.data_device = storage_device(device, data_device)
        self.data = None        # Allocated when sub-method called

    @abstractmethod
    def __getitem__(self, idx):
        """Return data at index."""
        pass
    
    def __len__(self):
        return self.data.shape[0] if self.data is not None else 0
    
    def _process(self):
        """Reshape input data array to 3D tensor of shape `(n_observations, n_channels, flattened_extra_dims)`"""
        pass



class StaticDataset(BaseStaticDataset):
    """Dataset for pre-processed, non-temporal data."""

    def __init__(self, data, device=None, data_device='cpu'):
        """
        Parameters
        ----------
        data : array-like, torch.Tensor, or 2-tuple of either
            Data of shape (n_observations, n_channels, ...). A 2-tuple
            ``(a_data, c_data)`` is the pair a difference's joint term reads
            (with ``BranchedEmbedding``, see ``THEORY.md``): each element is
            processed exactly like a single-array ``data`` would be, then
            stored as a matching tuple, so the two can have different
            trailing (window) shapes while sharing the leading (sample)
            dimension. A plain Python ``list`` is not treated this way, that
            still means "array-like, convert via ``np.array``", only an
            actual ``tuple`` triggers the compound path.
        device : str, optional
            Compute device. The data is stored on it only with ``data_device='auto'``.
        data_device : str, optional
            Device for storing ``self.data``.  Defaults to ``'cpu'``.
            Pass ``'auto'`` to use the compute device instead.
        """
        super().__init__(device, data_device)

        if isinstance(data, tuple):
            if len(data) != 2:
                raise ValueError(
                    f"StaticDataset's compound (tuple) data must have exactly 2 "
                    f"elements (a_data, c_data), got {len(data)}."
                )
            self.data = tuple(self._prepare_one(d) for d in data)
            return

        self.data = self._prepare_one(data)

    def _prepare_one(self, data) -> torch.Tensor:
        """Validate and reshape a single array-like into a
        ``(n_observations, n_channels, *extra_dimensions)`` tensor. Factored
        out of ``__init__`` so the compound (tuple) path can apply the exact
        same treatment to each of its two elements."""
        # Validate input type and convert to numpy if it's a list
        if isinstance(data, list):
            data = np.array(data)
        elif isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()

        if not isinstance(data, np.ndarray):
            raise ValueError(f"Data must be a list, a numpy array or a torch.Tensor. Got {type(data)}.")

        # Check for invalid values
        if not np.all(np.isfinite(data)):
            raise ValueError("Data contains NaN or infinite values")

        # Reshape input data array to tensor of shape `(n_observations, n_channels, *extra_dimensions)`
        # Reshape depending on original shape
        if data.ndim == 1:
            reshaped = data.reshape([-1,1,1])
        elif data.ndim == 2:
            reshaped = data[:, :, None]
        else:
            # Higher-dimensional observations:
            # Not possible to infer which dim is channel vs observation vs extra,
            # so leaving to original shape (on user to get correct)
            reshaped = data
        return torch.tensor(reshaped, device=self.data_device, dtype=torch.float32)

    def __getitem__(self, idx):
        """Return data at index."""
        if isinstance(self.data, tuple):
            return tuple(d[idx] for d in self.data)
        return self.data[idx]

    def __len__(self):
        if isinstance(self.data, tuple):
            return self.data[0].shape[0]
        return self.data.shape[0]
