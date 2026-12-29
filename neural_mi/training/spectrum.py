"""The spectrum of the cross-covariance between the embeddings of X and of Y.

The trainer and the task read the participation ratios and the rotated embeddings from it. One whitening and
one singular value decomposition serve both.
"""
from typing import Dict

import numpy as np

from neural_mi.defaults import default_of
from neural_mi.transforms import CHANNEL_TRANSFORMS


# The values of embedding_whitening_method. 'none' leaves the embeddings as they are.
WHITENING_METHODS = ('std', 'zca', 'none')


def _whiten(z: np.ndarray, embedding_whitening_method: str) -> np.ndarray:
    """Normalize centred embeddings before their cross-covariance is taken, with the transforms
    ``Preprocessing`` applies to streams (:mod:`neural_mi.transforms`). Dead dimensions keep their
    (zero) scale instead of being divided by it."""
    if embedding_whitening_method == 'none':
        return z
    # Any other method of whitening is a channel transform of Preprocessing (CHANNEL_TRANSFORMS).
    return CHANNEL_TRANSFORMS[embedding_whitening_method]().fit(z).transform(z)


def cross_covariance_svd(
        zx, zy, embedding_whitening_method: str = default_of('embedding_whitening_method'),
) -> Dict[str, np.ndarray]:
    """The SVD of the cross-covariance of two embeddings.

    The one computation behind both the spectrum that participation ratios are
    read from and the rotation that orders embedding dimensions by shared
    variance. The embeddings are centred, normalized by `embedding_whitening_method` to compute
    the cross-covariance :math:`C = Z_X^\top Z_Y / (N - 1)`, and :math:`C` is
    decomposed.

    Parameters
    ----------
    zx, zy : np.ndarray or torch.Tensor
        Embeddings of shape ``(N, d_x)`` and ``(N, d_y)``.
    embedding_whitening_method : {'std', 'zca', 'none'}, default='std'
        ``'std'`` divides each dimension by its standard deviation, so the
        spectrum counts dimensions with shared variance regardless of the
        embedding's output scale. ``'zca'`` spheres each embedding fully and
        needs ``N`` well above the embedding size. ``'none'`` leaves the scale as
        it is.

    Returns
    -------
    dict
        ``'zx_centered'``, ``'zy_centered'`` (original scale),
        ``'singular_values'`` (largest first), ``'rotation_x'`` (left singular
        vectors, ``(d_x, min(d_x, d_y))``) and ``'rotation_y'`` (right singular
        vectors, ``(d_y, min(d_x, d_y))``). Embeddings that are not all finite have
        no decomposition, so every value is NaN. A network that diverged gives
        such embeddings.
    """
    if hasattr(zx, 'detach'):
        zx = zx.detach().cpu().float().numpy()
    if hasattr(zy, 'detach'):
        zy = zy.detach().cpu().float().numpy()
    zx_c = np.asarray(zx, dtype=np.float64)
    zy_c = np.asarray(zy, dtype=np.float64)
    if not (np.isfinite(zx_c).all() and np.isfinite(zy_c).all()):
        d_x, d_y = zx_c.shape[1], zy_c.shape[1]
        shapes = {'zx_centered': zx_c.shape, 'zy_centered': zy_c.shape, 'singular_values': min(d_x, d_y),
                  'rotation_x': (d_x, min(d_x, d_y)), 'rotation_y': (d_y, min(d_x, d_y))}
        return {name: np.full(shape, np.nan) for name, shape in shapes.items()}
    zx_c = zx_c - zx_c.mean(axis=0, keepdims=True)
    zy_c = zy_c - zy_c.mean(axis=0, keepdims=True)
    n = zx_c.shape[0]
    if n <= 1:
        d_x, d_y = zx_c.shape[1], zy_c.shape[1]
        return {'zx_centered': zx_c, 'zy_centered': zy_c, 'singular_values': np.array([]),
                'rotation_x': np.eye(d_x, min(d_x, d_y)), 'rotation_y': np.eye(d_y, min(d_x, d_y))}
    cov_xy = (_whiten(zx_c, embedding_whitening_method).T @ _whiten(zy_c, embedding_whitening_method)) / (n - 1)
    u, s, vt = np.linalg.svd(cov_xy, full_matrices=False)
    return {'zx_centered': zx_c, 'zy_centered': zy_c, 'singular_values': s,
            'rotation_x': u, 'rotation_y': vt.T}


def compute_cross_covariance_spectrum(
        zx, zy, embedding_whitening_method: str = default_of('embedding_whitening_method'),
) -> np.ndarray:
    """Singular values of the cross-covariance of two embeddings.

    See :func:`cross_covariance_svd` for `embedding_whitening_method`.
    """
    return cross_covariance_svd(zx, zy, embedding_whitening_method)['singular_values']


def compute_cross_covariance_rotation(
        zx, zy, embedding_whitening_method: str = default_of('embedding_whitening_method'),
) -> Dict[str, np.ndarray]:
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
        rotation to new data as ``(zx_new - zx.mean(0)) @ rotation_x``.
    """
    svd = cross_covariance_svd(zx, zy, embedding_whitening_method)
    return {
        'zx_rotated': svd['zx_centered'] @ svd['rotation_x'],
        'zy_rotated': svd['zy_centered'] @ svd['rotation_y'],
        'singular_values': svd['singular_values'],
        'rotation_x': svd['rotation_x'],
        'rotation_y': svd['rotation_y'],
    }


def compute_spectral_metrics(spectrum: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    """Computes dimensionality metrics from singular values. A spectrum of NaN (:func:`cross_covariance_svd`) gives
    NaN."""
    s = np.array(spectrum)
    if np.isnan(s).any():
        return {'participation_ratio_eig': np.nan, 'participation_ratio_singular': np.nan}
    s = s[s > eps]
    
    metrics = {}
    
    # 1. Variance/Energy-based PR
    lam = s**2
    metrics["participation_ratio_eig"] = (lam.sum())**2 / (lam**2).sum() if lam.sum() > 0 else 0.0

    # 2. "Soft" PR (Based on Singular Values)
    metrics["participation_ratio_singular"] = (s.sum())**2 / (s**2).sum() if s.sum() > 0 else 0.0

    return metrics
