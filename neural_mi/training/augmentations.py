# neural_mi/training/augmentations.py
"""
Online data augmentations applied per-batch during training.

All functions operate on PyTorch tensors and have no external dependencies
beyond PyTorch itself.

Main entry point
----------------
apply_augmentations(x, aug_params) -> torch.Tensor

aug_params keys
---------------
Spatial (4-D input only, warns and skips for lower-dimensional input):
  random_flip_vertical : True | {'prob': float}, flip top to bottom (the height axis)
  random_flip_horizontal : True | {'prob': float}, flip left to right (the width axis)
  random_rotation_90   : True, rotate by 0/90/180/270°
  random_crop          : {'padding': int}, pad-then-crop
  random_erase         : {'prob': float, 'scale': (min, max)}
  time_mask            : {'max_width': int}, mask random column range
  freq_mask            : {'max_height': int}, mask random row range
  gaussian_blur        : {'kernel_size': int, 'sigma': float}

Non-spatial (any ndim):
  gaussian_noise       : {'std': float}
  intensity_scale      : {'lo': float, 'hi': float}
  channel_dropout      : {'prob': float}

Custom (any ndim):
  custom               : callable | list[callable]
                         Each callable receives a (N, ...) tensor and must
                         return a tensor of the same shape.

Application order: spatial → non-spatial → custom. The defaults of every setting are in
``neural_mi.defaults.AUGMENTATION_DEFAULTS``.
"""

import warnings
import torch
import torch.nn.functional as F
from typing import Any, Dict

from neural_mi.defaults import AUGMENTATION_DEFAULTS, AUGMENTATION_SETTINGS
from neural_mi.messages import user_stacklevel
from neural_mi.places import Place, check_value, listed_as, name_error, setting_place, wrong_value

# All keys that require 4-D input
_SPATIAL_KEYS = frozenset({
    'random_flip_vertical', 'random_flip_horizontal', 'random_rotation_90',
    'random_crop', 'random_erase', 'time_mask', 'freq_mask', 'gaussian_blur',
})

# Everything else this module knows how to apply.
_NON_SPATIAL_KEYS = frozenset({
    'gaussian_noise', 'intensity_scale', 'channel_dropout', 'custom',
})

# The full vocabulary. A call refuses any other key before any work (check_augmentations), because skipping a typo
# would disable the augmentation that the call asked for.
_VALID_KEYS = _SPATIAL_KEYS | _NON_SPATIAL_KEYS


def check_augmentations(setting: str, params) -> None:
    """Refuse an augmentation that the library does not have, a setting that an augmentation does not have, a value
    of an augmentation other than True or a dict of its settings and a value of a setting that the augmentation cannot
    use, before any work. ``setting`` is the setting of the call that holds ``params``, such as
    ``augmentation_params_x``. The custom augmentation takes a function or a list of functions. An unknown name gets
    the message of the rule on a name (``places.name_error``). The message about a setting names the augmentations
    that have it. A value of a setting takes the one check of its entry
    (``defaults.AUGMENTATION_SETTINGS``). The range of the area of an erased rectangle and the range of a scale are
    pairs whose first value is no larger than the second. A blur with a kernel of an even size runs with a kernel
    one larger (:func:`_gaussian_blur`), and the check warns that it does."""
    where = setting_place(setting)
    names = Place(f"{where} has no augmentation `{{name}}`.", tuple(sorted(_VALID_KEYS)),
                  "reference/USING.md lists the augmentations.")
    for key, value in (params or {}).items():
        if key not in _VALID_KEYS:
            raise name_error(names, key)
        if key == 'custom':
            functions = value if isinstance(value, (list, tuple)) else [value]
            if not all(callable(function) for function in functions):
                raise TypeError(wrong_value(f"{where} with {key!r}", value, "a function or a list of functions"))
            continue
        if value is True:
            continue
        if not isinstance(value, dict):
            raise TypeError(wrong_value(f"{where} with {key!r}", value, "True or a dict of its settings"))
        settings = Place(f"The augmentation {key!r} of {where} has no setting `{{name}}`.",
                         tuple(AUGMENTATION_DEFAULTS[key]), "reference/USING.md lists the settings of each augmentation.")
        for name, item in value.items():
            if name not in AUGMENTATION_DEFAULTS[key]:
                takers = [other for other, own in AUGMENTATION_DEFAULTS.items() if name in own]
                told = (f"It is a setting of the augmentation{'' if len(takers) == 1 else 's'} "
                        f"{listed_as([repr(taker) for taker in takers])}, as in {_place(where, takers[0], name)}."
                        if takers else '')
                raise name_error(settings, name, told)
            check_value(_place(where, key, name), AUGMENTATION_SETTINGS[key][name], item)
        if key == 'random_erase' and 'scale' in value and (len(value['scale']) != 2
                                                           or value['scale'][0] > value['scale'][1]):
            raise ValueError(wrong_value(_place(where, key, 'scale'), value['scale'],
                                         "a pair of shares from 0 to 1, the first no larger than the second"))
        if key == 'gaussian_blur' and _settings(key, value)['kernel_size'] % 2 == 0:
            size = _settings(key, value)['kernel_size']
            warnings.warn(
                f"The augmentation 'gaussian_blur' of {where} has kernel_size={size}. A kernel of an even size "
                f"cannot centre on its sample, so a kernel of {size + 1} takes its place.",
                UserWarning, stacklevel=user_stacklevel())
        if key == 'intensity_scale':
            given = _settings(key, value)
            if given['lo'] > given['hi']:
                raise ValueError(f"The augmentation 'intensity_scale' of {where} draws a scale from lo to hi, so lo must "
                                 f"be no larger than hi. It has lo={given['lo']!r} and hi={given['hi']!r}.")


def _place(where: str, key: str, name: str) -> str:
    """A setting of an augmentation as a call writes it, as in nmi.Training(augmentation_params={'gaussian_noise':
    {'std': ...}})."""
    return where.replace('=...)', f"={{{key!r}: {{{name!r}: ...}}}})", 1)


def _settings(name: str, given) -> Dict[str, Any]:
    """The settings of augmentation ``name``: those given as a dict, and the defaults of the schema for the rest
    (``AUGMENTATION_DEFAULTS``). An augmentation given as True takes every default."""
    return {**AUGMENTATION_DEFAULTS[name], **(given if isinstance(given, dict) else {})}


def apply_augmentations(x: torch.Tensor, aug_params: Dict[str, Any]) -> torch.Tensor:
    """Apply augmentations defined in *aug_params* to batch tensor *x*.

    Parameters
    ----------
    x : torch.Tensor or tuple of torch.Tensor
        Batch of shape ``(N, C, ...)``: typically ``(N, C, W)`` or ``(N, C, H, W)``.
        The pair a difference's joint term reads is augmented part by part,
        each sample's ``intensity_scale`` the same in both parts, and a custom
        augmentation receives each part after the scale.
    aug_params : dict
        Augmentation specification.  See module docstring for valid keys.
        A call refuses an unknown key before any work (:func:`check_augmentations`).

    Returns
    -------
    torch.Tensor or tuple of torch.Tensor
        Augmented batch, same shape as *x*.
    """
    if not aug_params:
        return x

    if isinstance(x, (tuple, list)):
        params = dict(aug_params)
        scale_cfg = params.pop('intensity_scale', None)
        # The custom augmentations come last, after the scale that the two parts share.
        custom = params.pop('custom', None) if scale_cfg is not None else None
        parts = tuple(apply_augmentations(part, params) if params else part for part in x)
        if scale_cfg is not None:
            s = _settings('intensity_scale', scale_cfg)
            lo, hi = s['lo'], s['hi']
            scale = torch.empty(parts[0].shape[0], device=parts[0].device, dtype=parts[0].dtype).uniform_(lo, hi)
            parts = tuple(part * scale.view(-1, *([1] * (part.ndim - 1))) for part in parts)
        if custom is not None:
            parts = tuple(apply_augmentations(part, {'custom': custom}) for part in parts)
        return parts

    is_4d = (x.ndim == 4)

    # Warn once if spatial augmentations are requested on non-4-D input
    requested_spatial = _SPATIAL_KEYS & set(aug_params)
    if requested_spatial and not is_4d:
        warnings.warn(
            f"The spatial augmentations {listed_as([repr(key) for key in sorted(requested_spatial)])} need rows of "
            f"shape (N, C, H, W). The rows have {x.ndim} axes, so the spatial augmentations are skipped.",
            UserWarning, stacklevel=user_stacklevel(),
        )

    # --- Spatial augmentations (4-D only) ---
    if is_4d:
        if 'random_flip_vertical' in aug_params:
            x = _random_flip(x, dim=2, prob=_settings('random_flip_vertical', aug_params['random_flip_vertical'])['prob'])

        if 'random_flip_horizontal' in aug_params:
            x = _random_flip(x, dim=3,
                             prob=_settings('random_flip_horizontal', aug_params['random_flip_horizontal'])['prob'])

        if 'random_rotation_90' in aug_params:
            x = _random_rotation_90(x)

        if 'random_crop' in aug_params:
            x = _random_crop(x, _settings('random_crop', aug_params['random_crop'])['padding'])

        if 'random_erase' in aug_params:
            s = _settings('random_erase', aug_params['random_erase'])
            x = _random_erase(x, s['prob'], s['scale'])

        if 'time_mask' in aug_params:
            max_width = _settings('time_mask', aug_params['time_mask'])['max_width']
            x = _time_mask(x, max_width if max_width is not None else max(1, x.shape[3] // 4))

        if 'freq_mask' in aug_params:
            max_height = _settings('freq_mask', aug_params['freq_mask'])['max_height']
            x = _freq_mask(x, max_height if max_height is not None else max(1, x.shape[2] // 4))

        if 'gaussian_blur' in aug_params:
            s = _settings('gaussian_blur', aug_params['gaussian_blur'])
            x = _gaussian_blur(x, s['kernel_size'], s['sigma'])

    # --- Non-spatial augmentations (any ndim) ---
    if 'gaussian_noise' in aug_params:
        x = x + torch.randn_like(x) * _settings('gaussian_noise', aug_params['gaussian_noise'])['std']

    if 'intensity_scale' in aug_params:
        s = _settings('intensity_scale', aug_params['intensity_scale'])
        lo, hi = s['lo'], s['hi']
        scale = torch.empty(
            x.shape[0], *([1] * (x.ndim - 1)), device=x.device, dtype=x.dtype
        ).uniform_(lo, hi)
        x = x * scale

    if 'channel_dropout' in aug_params:
        x = _channel_dropout(x, _settings('channel_dropout', aug_params['channel_dropout'])['prob'])

    # --- Custom augmentation(s) ---
    if 'custom' in aug_params:
        custom = aug_params['custom']
        for function in custom if isinstance(custom, (list, tuple)) else [custom]:
            x = function(x)

    return x


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _random_flip(x: torch.Tensor, dim: int, prob: float = 0.5) -> torch.Tensor:
    """Flip each sample independently along *dim* with probability *prob*."""
    mask = torch.rand(x.shape[0], device=x.device) < prob
    if not mask.any():
        return x
    result = x.clone()
    result[mask] = torch.flip(x[mask], [dim])
    return result


def _random_rotation_90(x: torch.Tensor) -> torch.Tensor:
    """Rotate each sample by 0 / 90 / 180 / 270 degrees independently. A row keeps its shape under a rotation by
    90 degrees only when its height equals its width, so rows of another shape are refused."""
    if x.shape[2] != x.shape[3]:
        raise ValueError(
            f"The augmentation 'random_rotation_90' rotates each row by a multiple of 90 degrees. A row keeps its "
            f"shape under such a rotation only when its height equals its width. The rows have a height of "
            f"{x.shape[2]} and a width of {x.shape[3]}.")
    ks = torch.randint(0, 4, (x.shape[0],))
    result = x.clone()
    for k in range(1, 4):  # k=0 is identity
        mask = (ks == k)
        if mask.any():
            result[mask] = torch.rot90(x[mask], k=k, dims=[2, 3])
    return result


def _random_crop(x: torch.Tensor, padding: int) -> torch.Tensor:
    """Pad by *padding* pixels with reflect mode, then random-crop back to original size. A reflection reads at
    most all rows but one, so a padding of the height or of the width of the rows, or more, is refused."""
    N, _, H, W = x.shape
    if padding >= min(H, W):
        raise ValueError(
            f"The augmentation 'random_crop' pads each row by reflection, so its padding must be smaller than the "
            f"height and the width of the rows. The padding is {padding} and the rows have a height of {H} and a "
            f"width of {W}.")
    padded = F.pad(x, [padding] * 4, mode='reflect')
    tops  = torch.randint(0, 2 * padding + 1, (N,))
    lefts = torch.randint(0, 2 * padding + 1, (N,))
    result = torch.empty_like(x)
    for i in range(N):
        result[i] = padded[i, :, tops[i]:tops[i] + H, lefts[i]:lefts[i] + W]
    return result


def _random_erase(x: torch.Tensor, prob: float, scale: tuple) -> torch.Tensor:
    """Zero a random rectangle in each sample with probability *prob*."""
    N, _, H, W = x.shape
    result = x.clone()
    min_area, max_area = scale[0] * H * W, scale[1] * H * W
    for i in range(N):
        if torch.rand(1).item() >= prob:
            continue
        for _ in range(10):  # up to 10 attempts to find valid dimensions
            area   = torch.empty(1).uniform_(min_area, max_area).item()
            aspect = torch.empty(1).uniform_(0.3, 3.3).item()
            eh = max(1, int(round((area * aspect) ** 0.5)))
            ew = max(1, int(round((area / aspect) ** 0.5)))
            if eh <= H and ew <= W:
                top  = torch.randint(0, H - eh + 1, (1,)).item()
                left = torch.randint(0, W - ew + 1, (1,)).item()
                result[i, :, top:top + eh, left:left + ew] = 0.0
                break
    return result


def _time_mask(x: torch.Tensor, max_width: int) -> torch.Tensor:
    """Zero a random contiguous column band of width up to *max_width* per sample."""
    N, _, _, W = x.shape
    result = x.clone()
    for i in range(N):
        w = torch.randint(0, max_width + 1, (1,)).item()
        if w > 0:
            start = torch.randint(0, max(1, W - w + 1), (1,)).item()
            result[i, :, :, start:start + w] = 0.0
    return result


def _freq_mask(x: torch.Tensor, max_height: int) -> torch.Tensor:
    """Zero a random contiguous row band of height up to *max_height* per sample."""
    N, _, H, _ = x.shape
    result = x.clone()
    for i in range(N):
        h = torch.randint(0, max_height + 1, (1,)).item()
        if h > 0:
            start = torch.randint(0, max(1, H - h + 1), (1,)).item()
            result[i, :, start:start + h, :] = 0.0
    return result


def _gaussian_blur(x: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
    """Apply depthwise 2-D Gaussian blur. A kernel of an even size cannot centre on its sample, so it grows by
    one. :func:`check_augmentations` warns about it before any work."""
    if kernel_size % 2 == 0:
        kernel_size += 1
    C = x.shape[1]
    coords = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - kernel_size // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = (g.unsqueeze(0) * g.unsqueeze(1))          # (k, k)
    kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)         # (1, 1, k, k)
    kernel_2d = kernel_2d.expand(C, 1, kernel_size, kernel_size)  # depthwise
    return F.conv2d(x, kernel_2d, padding=kernel_size // 2, groups=C)


def _channel_dropout(x: torch.Tensor, prob: float) -> torch.Tensor:
    """Zero each channel independently with probability *prob*."""
    N, C = x.shape[0], x.shape[1]
    mask = (torch.rand(N, C, device=x.device) > prob).to(x.dtype)
    mask = mask.view(N, C, *([1] * (x.ndim - 2)))
    return x * mask
