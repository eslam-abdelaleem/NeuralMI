"""Small helpers that turn the data of a call into tensors.

A stream arrives as a numpy array, a tensor or a list of spike times. These helpers give it the form that the
library works with: a float32 tensor, on the CPU when it crosses to a worker process, with a trailing window
axis of 1 when it has none.
"""
import numpy as np
import torch

from neural_mi.devices import get_device


def _ensure_cpu(data):
    """Move *data* to CPU if it is a tensor on a non-CPU device.

    Multiprocessing workers receive data via pickle (spawn context), so all tensors must reside on CPU. CUDA and MPS shared-memory mechanisms are not available across process boundaries.  Call this on
    every tensor before adding it to a Pool task tuple.

    Non-tensor inputs (numpy arrays, None, etc.) are returned unchanged.
    A tuple (BranchedEmbedding's compound "X-role" data) is mapped over
    element-wise, so a GPU/MPS-resident element inside it actually gets
    moved before crossing the spawn boundary too.
    """
    if isinstance(data, tuple):
        return tuple(_ensure_cpu(d) for d in data)
    if isinstance(data, torch.Tensor) and data.device.type != 'cpu':
        return data.cpu()
    return data


def _is_spike_input(data) -> bool:
    """Raw spike times arrive as a list of one ragged array per neuron."""
    return isinstance(data, (list, tuple)) and not isinstance(data, torch.Tensor) and (
        len(data) > 0 and all(np.ndim(np.asarray(d, dtype=object)) <= 1 for d in data)
        and not np.isscalar(data[0])
    )


def float_tensor(data) -> torch.Tensor:
    """``data`` as a float32 tensor, converting a tensor rather than copying it."""
    if torch.is_tensor(data):
        return data.float()
    return torch.from_numpy(np.asarray(data, dtype=np.float32))


def with_window_axis(t: torch.Tensor) -> torch.Tensor:
    """A 2-D ``(N, C)`` tensor with the trailing window axis of 1 every stream carries inside the library;
    any other tensor as it is."""
    return t.unsqueeze(-1) if t.ndim == 2 else t


def _as_tensor(data) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        return data
    if _is_spike_input(data):
        raise TypeError(
            "Raw spike times were passed to a quantity that indexes by integer "
            "time offset. That needs a regularly sampled (n_timepoints, "
            "n_channels) series. processing=Processing(x='spike', "
            "x_params={'window_size': b, 'bin_size': b}) puts the spikes on a grid "
            "of one bin per row first, keeping silent bins so that consecutive "
            "rows stay one bin apart. block_mi windows the data itself and takes "
            "spike times through processing=Processing(x='spike', y='spike')."
        )
    return torch.as_tensor(np.asarray(data), dtype=torch.float32)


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
