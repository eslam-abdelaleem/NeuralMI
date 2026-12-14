"""The devices of a call: the device that a network trains on, the GPU that the machine offers, the device that
holds the rows of a dataset, and the work and the memory of a GPU."""
import gc
from typing import Any, Optional

import torch

from neural_mi.places import listed_as, wrong_value


def devices_of_this_machine() -> list:
    """The devices that a call can train on here: the CPU, and the GPU that the machine offers."""
    gpu = accelerator()
    if gpu == 'cuda':
        return ['cpu', 'cuda'] + [f'cuda:{index}' for index in range(torch.cuda.device_count())]
    return ['cpu'] + ([gpu] if gpu else [])


# The kinds of device that a call trains on: the CPU, a GPU of CUDA and the GPU of a Mac.
DEVICE_TYPES = ('cpu', 'cuda', 'mps')


def check_device(place: str, device: Any, words: tuple = (), here: bool = True) -> None:
    """Refuse a device that is no CPU, no GPU of CUDA and no GPU of a Mac (``'mps'``), as a name or as a
    ``torch.device``. With ``here`` it must also be a device of this machine, and the message lists the devices that
    the machine has. ``words`` are the words that the setting at ``place`` also takes, such as ``'auto'``."""
    if device is None or (isinstance(device, str) and device in words):
        return
    available = devices_of_this_machine()
    try:
        named = torch.device(device)
    except (RuntimeError, TypeError, ValueError):
        named = None
    known = named is not None and named.type in DEVICE_TYPES
    present = known and (named.type == 'cpu' or (named.type == 'mps' and 'mps' in available)
                         or (named.type == 'cuda' and 'cuda' in available
                             and (named.index is None or named.index < torch.cuda.device_count())))
    also = f"{listed_as([repr(word) for word in words], 'or')} or " if words else ''
    if not known:
        raise ValueError(wrong_value(place, device, f"{also}a device of the kind "
                                                    f"{listed_as([repr(kind) for kind in DEVICE_TYPES], 'or')}"))
    if here and not present:
        raise ValueError(wrong_value(place, device, f"{also}a device of this machine, "
                                                    f"{listed_as([repr(name) for name in available], 'or')}"))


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


def storage_device(device=None, dataset_device=None) -> torch.device:
    """The device that holds the rows of a dataset: the compute device ``device`` with
    ``dataset_device='auto'``, the CPU by default (``None``), or ``dataset_device`` itself."""
    if dataset_device == 'auto':
        return get_device(device)
    if dataset_device is None or str(dataset_device) == 'cpu':
        return torch.device('cpu')
    return torch.device(str(dataset_device))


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
