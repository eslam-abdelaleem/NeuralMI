# neural_mi/data/corruption.py
"""Degrading data at a resolution, for ``coding_precision()``.

One function does both corruptions, so rounding and noise mean the same thing
on every kind of data.
"""
from typing import Optional

import torch

METHODS = ('rounding', 'noise')


def corrupt(data: torch.Tensor, tau: float, method: str, empty_value: Optional[float] = None,
            generator: Optional[torch.Generator] = None, offset: float = 0.0) -> torch.Tensor:
    """Degrade the entries of `data` that hold a value, at resolution `tau`.

    ``'rounding'`` moves every held value to the centre of its bin of width
    `tau`, :math:`\\tau(\\lfloor v/\\tau \\rfloor + 1/2)`. ``'noise'`` adds an
    independent draw from :math:`U(-\\tau/2, \\tau/2)` to every held value.

    An entry equal to `empty_value` is read as no measurement. An unused
    spike-time slot and an empty bin have that value. Such an entry is left as
    it is, so corruption never creates activity where none was recorded. Bin
    centres lie :math:`\\tau/2` away from every multiple of :math:`\\tau`, so
    rounding never moves a held value onto an empty value of zero either, and
    the number of spikes stays the same. A value of 0 of a continuous signal is a
    measurement like every other value, so such a signal has no `empty_value`.

    Parameters
    ----------
    data : torch.Tensor
        The values to degrade. Not modified.
    tau : float
        The resolution. ``0`` returns `data` unchanged.
    method : {'rounding', 'noise'}
        How to degrade. ``coding_precision()`` refuses any other method before
        it calls this function.
    empty_value : float, optional
        The value of an entry that holds no measurement. Without one every
        entry is a measurement.
    generator : torch.Generator, optional
        A CPU generator the noise is drawn from. Without one it comes from
        PyTorch's global state, which a training task seeds.
    offset : float, optional
        The part of every held value that is no measurement: the pad that a
        window of spike times adds to each stored time (``start_pad_fraction``).
        It is taken off before the corruption and added back after it, so the
        bins of the rounding do not move with the pad.

    Returns
    -------
    torch.Tensor
        A new tensor, or `data` itself when `tau` is 0.
    """
    if tau == 0.0:
        return data
    measured = data - offset
    if method == 'rounding':
        degraded = tau * (torch.floor(measured / tau) + 0.5)
    else:
        draw = (torch.rand(data.shape, generator=generator).to(device=data.device, dtype=data.dtype)
                if generator is not None else torch.rand_like(data))
        degraded = measured + (draw - 0.5) * tau
    degraded = degraded + offset
    return degraded if empty_value is None else torch.where(data != empty_value, degraded, data)
