"""The spectrum of the cross-covariance between the embeddings of X and of Y.

The trainer and the task read the participation ratios and the rotated embeddings from it. One whitening and
one singular value decomposition serve both.
"""
from typing import Dict, Optional

import numpy as np

from neural_mi.defaults import default_of
from neural_mi.places import listed_as, setting_place, wrong_value
from neural_mi.transforms import CHANNEL_TRANSFORMS


# The values of embedding_whitening_method. 'none' leaves the embeddings as they are.
WHITENING_METHODS = ('std', 'zca', 'none')


def _whiten(z: np.ndarray, whitening: Optional[str]) -> np.ndarray:
    """Normalize centred embeddings before their cross-covariance is taken, with the transforms
    ``Preprocessing`` applies to streams (:mod:`neural_mi.transforms`). Dead dimensions keep their
    (zero) scale instead of being divided by it. None is the default."""
    if whitening is None:
        whitening = default_of('embedding_whitening_method')
    if whitening not in WHITENING_METHODS:
        raise ValueError(wrong_value(setting_place('embedding_whitening_method'), whitening,
                                     f"one of {listed_as([repr(m) for m in WHITENING_METHODS], 'or')}"))
    # A method of whitening other than 'none' is a channel transform of Preprocessing (CHANNEL_TRANSFORMS).
    return z if whitening == 'none' else CHANNEL_TRANSFORMS[whitening]().fit(z).transform(z)


def cross_covariance_svd(zx, zy, whitening: Optional[str] = default_of('embedding_whitening_method')) -> Dict[str, np.ndarray]:
    """The SVD of the cross-covariance of two embeddings.

    The one computation behind both the spectrum that participation ratios are
    read from and the rotation that orders embedding dimensions by shared
    variance. The embeddings are centred, normalized by `whitening` to compute
    the cross-covariance :math:`C = Z_X^\top Z_Y / (N - 1)`, and :math:`C` is
    decomposed.

    Parameters
    ----------
    zx, zy : np.ndarray or torch.Tensor
        Embeddings of shape ``(N, d_x)`` and ``(N, d_y)``.
    whitening : {'std', 'zca', None}, default='std'
        ``'std'`` divides each dimension by its standard deviation, so the
        spectrum counts dimensions with shared variance regardless of the
        embedding's output scale. ``'zca'`` spheres each embedding fully and
        needs ``N`` well above the embedding size. ``None`` leaves the scale as
        it is.

    Returns
    -------
    dict
        ``'zx_centered'``, ``'zy_centered'`` (original scale),
        ``'singular_values'`` (largest first), ``'rotation_x'`` (left singular
        vectors, ``(d_x, min(d_x, d_y))``) and ``'rotation_y'`` (right singular
        vectors, ``(d_y, min(d_x, d_y))``).
    """
    if hasattr(zx, 'detach'):
        zx = zx.detach().cpu().float().numpy()
    if hasattr(zy, 'detach'):
        zy = zy.detach().cpu().float().numpy()
    zx_c = np.asarray(zx, dtype=np.float64)
    zy_c = np.asarray(zy, dtype=np.float64)
    zx_c = zx_c - zx_c.mean(axis=0, keepdims=True)
    zy_c = zy_c - zy_c.mean(axis=0, keepdims=True)
    n = zx_c.shape[0]
    if n <= 1:
        return {'zx_centered': zx_c, 'zy_centered': zy_c, 'singular_values': np.array([]),
                'rotation_x': np.eye(zx_c.shape[1]), 'rotation_y': np.eye(zy_c.shape[1])}
    cov_xy = (_whiten(zx_c, whitening).T @ _whiten(zy_c, whitening)) / (n - 1)
    u, s, vt = np.linalg.svd(cov_xy, full_matrices=False)
    return {'zx_centered': zx_c, 'zy_centered': zy_c, 'singular_values': s,
            'rotation_x': u, 'rotation_y': vt.T}


def compute_cross_covariance_spectrum(zx, zy, whitening: Optional[str] = default_of('embedding_whitening_method')) -> np.ndarray:
    """Singular values of the cross-covariance of two embeddings.

    See :func:`cross_covariance_svd` for `whitening`.
    """
    return cross_covariance_svd(zx, zy, whitening)['singular_values']


def compute_cross_covariance_rotation(zx, zy, whitening: Optional[str] = default_of('embedding_whitening_method')) -> Dict[str, np.ndarray]:
    """Embeddings re-expressed so that dimension 0 carries the most shared variance.

    The rotation comes from :func:`cross_covariance_svd`. Whitening sets the
    rotation's axes only: the returned embeddings are the centred originals at
    their own scale, projected onto those axes, so they order dimensions the
    same way the participation ratio does.

    Returns
    -------
    dict
        ``'zx_rotated'`` and ``'zy_rotated'`` (``(N, min(d_x, d_y))``),
        ``'singular_values'``, ``'rotation_x'`` and ``'rotation_y'``. Apply a
        rotation to new data as ``zx_new @ rotation_x``.
    """
    svd = cross_covariance_svd(zx, zy, whitening)
    return {
        'zx_rotated': svd['zx_centered'] @ svd['rotation_x'],
        'zy_rotated': svd['zy_centered'] @ svd['rotation_y'],
        'singular_values': svd['singular_values'],
        'rotation_x': svd['rotation_x'],
        'rotation_y': svd['rotation_y'],
    }


def compute_spectral_metrics(spectrum: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    """Computes dimensionality metrics from singular values."""
    s = np.array(spectrum)
    s = s[s > eps]
    
    metrics = {}
    
    # 1. Variance/Energy-based PR
    lam = s**2
    metrics["participation_ratio_eig"] = (lam.sum())**2 / (lam**2).sum() if lam.sum() > 0 else 0.0

    # 2. "Soft" PR (Based on Singular Values)
    metrics["participation_ratio_singular"] = (s.sum())**2 / (s**2).sum() if s.sum() > 0 else 0.0

    # 3. Effective Rank and Spectral Entropy
    if s.sum() > 0:
        p = s / s.sum()
        p = p[p > 0]  # guard against numerical zeros before log
        entropy = -np.sum(p * np.log(p))
        metrics["effective_rank"] = np.exp(entropy)
        metrics["spectral_entropy"] = float(entropy)
    else:
        metrics["effective_rank"] = 0.0
        metrics["spectral_entropy"] = 0.0

    return metrics
