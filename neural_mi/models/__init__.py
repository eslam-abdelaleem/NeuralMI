# neural_mi/models/__init__.py
"""The networks of the library.

- `embeddings`: the encoders, which map the rows of a signal to an embedding.
- `critics`: the critics, which score pairs of rows from their embeddings.
- `decoders`: the decoders, which rebuild the rows from an embedding.
- `factory`: the critic that the settings of a call name (`build_critic`).
- `io`: saved networks and the embeddings of new rows (`extract_embeddings`).
"""
from .embeddings import (
    MLP, VariationalWrapper, BaseEncoder, CNN1D, CNN2D,
    GRU, LSTM, LRUEncoder, TCN, Transformer, DeepSets,
    TorchvisionEncoder, BranchedEncoder,
)
from .critics import (
    CRITICS, SeparableCritic, ConcatCritic, BaseCritic, HybridCritic
)
from .decoders import DECODERS
from .embeddings import ENCODERS

__all__ = [
    'MLP', 'VariationalWrapper', 'BaseEncoder', 'CNN1D', 'CNN2D',
    'GRU', 'LSTM', 'LRUEncoder', 'TCN', 'Transformer', 'TorchvisionEncoder',
    'DeepSets',
    'BranchedEncoder',
    'SeparableCritic', 'ConcatCritic', 'BaseCritic', 'HybridCritic',
    'ENCODERS', 'CRITICS', 'DECODERS',
]
