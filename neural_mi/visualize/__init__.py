# neural_mi/visualize/__init__.py
"""This package contains modules for visualising analysis results."""
from .plot import (
    plot_sweep_curve,
    plot_sweep_heatmap,
    plot_sweep_bar,
    plot_dimensionality_curve,
    plot_bias_correction_fit,
    set_publication_style,
    plot_embeddings,
)
from .animate import animate_training

__all__ = [
    'plot_sweep_curve',
    'plot_sweep_heatmap',
    'plot_sweep_bar',
    'plot_dimensionality_curve',
    'plot_bias_correction_fit',
    'set_publication_style',
    'plot_embeddings',
    'animate_training',
]