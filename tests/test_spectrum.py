# tests/test_spectrum.py
"""The spectrum of the embeddings and its metrics (neural_mi/training/spectrum.py).
"""

import torch
import numpy as np
from neural_mi.training.spectrum import compute_cross_covariance_spectrum, compute_spectral_metrics


# --- Spectral Metric Tests ---
def test_cross_covariance_spectrum_shape_and_values():
    """Test that SVD extracts correct singular values from embeddings."""
    # Create two identical embeddings (perfect correlation)
    zx = torch.randn(100, 10)
    zy = zx.clone()
    
    spectrum = compute_cross_covariance_spectrum(zx, zy)
    
    # 1. Output should be a numpy array
    assert isinstance(spectrum, np.ndarray)
    
    # 2. Maximum possible singular values is the bottleneck dimension (10)
    assert len(spectrum) == 10
    
    # 3. Singular values should be non-negative and sorted descendingly
    assert np.all(spectrum >= -1e-7)  # allow tiny numerical noise
    assert np.all(np.diff(spectrum) <= 1e-7)

def test_spectral_metrics_single_dimension():
    """Test metrics when only 1 dimension is utilized (perfectly concentrated)."""
    # A spectrum where all energy is in the first dimension
    spectrum = np.array([10.0, 0.0, 0.0, 0.0])
    metrics = compute_spectral_metrics(spectrum)
    
    assert np.isclose(metrics['participation_ratio_singular'], 1.0)
    assert np.isclose(metrics['participation_ratio_eig'],1.0)
    assert np.isclose(metrics['effective_rank'], 1.0)

def test_spectral_metrics_uniform_dimensions():
    """Test metrics when all dimensions are utilized equally."""
    # A spectrum where energy is perfectly distributed across 4 dimensions
    spectrum = np.array([2.0, 2.0, 2.0, 2.0])
    metrics = compute_spectral_metrics(spectrum)

    assert np.isclose(metrics['participation_ratio_singular'], 4.0)
    assert np.isclose(metrics['participation_ratio_eig'],4.0)
    assert np.isclose(metrics['effective_rank'], 4.0)
