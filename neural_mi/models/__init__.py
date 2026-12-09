# neural_mi/models/__init__.py
"""This package contains the core neural network models for the library.

It is organized into two main submodules:
- `embeddings`: Contains models for embedding input data into vector representations.
- `critics`: Contains models that use embeddings to compute MI estimates.
"""
from .embeddings import (
    MLP, VariationalWrapper, BaseEncoder, CNN1D, CNN2D,
    GRU, LSTM, LRUEncoder, TCN, Transformer, DeepSets,
    PretrainedBackboneEmbedding, BranchedEncoder,
)
from .critics import (
    SeparableCritic, ConcatCritic, BaseCritic, HybridCritic
)

__all__ = [
    'MLP', 'VariationalWrapper', 'BaseEncoder', 'CNN1D', 'CNN2D',
    'GRU', 'LSTM', 'LRUEncoder', 'TCN', 'Transformer', 'PretrainedBackboneEmbedding',
    'DeepSets',
    'BranchedEncoder',
    'SeparableCritic', 'ConcatCritic', 'BaseCritic', 'HybridCritic',
]
