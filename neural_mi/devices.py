"""The devices of a call: the device that a network trains on, the GPU that the machine offers, the device that
holds the rows of a dataset, and the work and the memory of a GPU."""
import gc
from typing import Optional

import torch


def get_device(device_str: Optional[str] = None) -> torch.device:
    """The device named, or the CPU when none is. Which device a call trains on when it
    names none is chosen before its tasks run (:mod:`neural_mi.analysis.runner`)."""
    return torch.device(device_str or 'cpu')


def accelerator() -> Optional[str]:
    """The GPU this machine offers, ``'cuda'`` or ``'mps'``, or None."""
    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return None


def storage_device(device=None, data_device='cpu') -> torch.device:
    """The device that holds the rows of a dataset: the compute device ``device`` with
    ``data_device='auto'``, the CPU by default, or ``data_device`` itself."""
    if data_device == 'auto':
        return get_device(device)
    if data_device is None or str(data_device) == 'cpu':
        return torch.device('cpu')
    return torch.device(str(data_device))


def synchronize(device: torch.device) -> None:
    """Wait for the work queued on a GPU, so that a clock read after it has the work done."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def free_memory(device: torch.device) -> None:
    """Return the cached memory of a GPU (cuda or mps) to its allocator and collect garbage, once the objects of a
    task's network are gone. The data of a task sits on its data device, usually the CPU."""
    synchronize(device)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    gc.collect()
