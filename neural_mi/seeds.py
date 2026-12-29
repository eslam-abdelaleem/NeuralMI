# neural_mi/seeds.py
"""Every seed of a call, from the call's seed, the repeat and the role.

A repeat is a value of ``repeat_id``. A call without one has the repeat 0. A role
names one network or one draw inside an estimate: a rung of the ladder by its
gamma and chunk, a fit of the dimensionality curve by its channel split and
width, a channel split itself, the held-out rows of a dimensionality call, the
noise that coding_precision() adds at one level, the noise that KSG adds to equal
values, a permutation trial. A plain network and the terms of a difference have
no role. Nothing else enters a seed: not a
configuration's settings, not where a task sits in a grid, not the route that
runs it. Every configuration therefore runs a repeat from the same seeds,
whether it runs alone or in a grid, as a setting or as a grid value, in one
call or in one call per processor setting.
"""
import contextlib
import hashlib
import random
from typing import Any, Optional

import numpy as np
import torch

_BOUND = 2 ** 31


@contextlib.contextmanager
def generators_kept():
    """Leave the generators of Python, NumPy and torch at the end of the block as they were at its start, so that the
    numbers that the caller draws after a call do not depend on the seed of the call."""
    of_python, of_numpy, of_torch = random.getstate(), np.random.get_state(), torch.get_rng_state()
    of_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    of_mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    try:
        yield
    finally:
        random.setstate(of_python)
        np.random.set_state(of_numpy)
        torch.set_rng_state(of_torch)
        if of_cuda is not None:
            torch.cuda.set_rng_state_all(of_cuda)
        if of_mps is not None:
            torch.mps.set_rng_state(of_mps)


def _mixed(seed: int, key: str) -> int:
    return (int(seed) + int(hashlib.md5(key.encode()).hexdigest(), 16)) % _BOUND


def repeat_seed(seed: Optional[int], repeat_id: Any = 0) -> Optional[int]:
    """The seed that every network of one repeat shares. It seeds the shifts of
    the windows at each epoch, and :func:`network_seed` derives its seeds from
    it. None without a seed."""
    return None if seed is None else _mixed(seed, f"repeat{repeat_id}")


def network_seed(seed: Optional[int], repeat_id: Any = 0, role: str = '') -> Optional[int]:
    """The seed of one network or one draw of a repeat: a network's
    initialisation, batch order and dropout, its split and its evaluation rows.
    The terms of a difference have no role, so they share it and read the same
    rows. None without a seed."""
    base = repeat_seed(seed, repeat_id)
    return None if base is None else _mixed(base, f"network{role}")


def generator(seed: Optional[int], repeat_id: Any = 0, role: str = '') -> np.random.Generator:
    """A NumPy generator for one draw made outside a training task."""
    return np.random.default_rng(network_seed(seed, repeat_id, role))
