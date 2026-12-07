# neural_mi/data/__init__.py
"""This package contains modules for data processing and handling.

It provides the function `create_dataset` as a unified interface to build the
datasets of any number of streams on one grid, whatever processor reads each stream
(continuous, spike, categorical or none).
"""
from .handler import AlignedStreams, AlignedStaticStreams, StreamBundle, create_dataset, PairedDataset, PairedTemporalDataset

__all__ = [
    'AlignedStreams', 'AlignedStaticStreams', 'StreamBundle',
    'create_dataset',
    'PairedDataset',
    'PairedTemporalDataset',
]