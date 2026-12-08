# neural_mi/analysis/__init__.py
"""This package contains modules for running different analysis workflows."""
from .dimensionality import run_dimensionality_analysis
from .precision import run_precision_analysis
from .transfer import run_transfer_entropy

__all__ = [
    'run_dimensionality_analysis',
    'run_precision_analysis',
    'run_transfer_entropy',
]