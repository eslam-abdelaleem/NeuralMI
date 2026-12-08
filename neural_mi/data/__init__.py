# neural_mi/data/__init__.py
"""This package contains modules for data processing and handling.

It provides the function `create_dataset`, which builds the rows of any number of streams on the row
plan that `run()` trains on, whatever processor reads each stream (continuous, spike, categorical or none).
"""
from .create import create_dataset
from .handler import AlignedStreams, AlignedStaticStreams, StreamBundle, PairedDataset, PairedTemporalDataset

__all__ = [
    'AlignedStreams', 'AlignedStaticStreams', 'StreamBundle',
    'create_dataset',
    'PairedDataset',
    'PairedTemporalDataset',
]