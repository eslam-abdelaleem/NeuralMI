"""The device that a network trains on."""
from typing import Optional

import torch


def get_device(device_str: Optional[str] = None) -> torch.device:
    """The device named, or the CPU when none is. Which device a call trains on when it
    names none is chosen before its tasks run (:mod:`neural_mi.analysis.device`)."""
    return torch.device(device_str or 'cpu')
