# tests/test_hidden_dim_list.py
"""A list for hidden_dim is refused where an encoder or a decoder takes one width."""
import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi import Model, Training
from neural_mi.models.embeddings import DeepSets
from neural_mi.models.factory import build_critic

_BASE = dict(input_dim_x=6, input_dim_y=6, n_channels_x=2, n_channels_y=2, embedding_dim=4, n_layers=2)
_LIST_OK = ['mlp', 'cnn', 'cnn2d', 'tcn']
_LIST_REFUSED = ['gru', 'lstm', 'lru', 'transformer', 'deepsets']


@pytest.mark.parametrize('name', _LIST_OK)
def test_encoders_that_take_a_list_still_build(name):
    build_critic('separable', {**_BASE, 'embedding_model': name, 'hidden_dim': [16, 16]})


@pytest.mark.parametrize('name', _LIST_REFUSED)
def test_encoders_of_one_width_refuse_a_list(name):
    with pytest.raises(ValueError, match=f"{name}.*one hidden width|DeepSets takes one hidden width"):
        build_critic('separable', {**_BASE, 'embedding_model': name, 'hidden_dim': [16, 16]})


@pytest.mark.parametrize('name', _LIST_REFUSED)
def test_the_y_side_refuses_a_list_too(name):
    with pytest.raises(ValueError, match="one hidden width"):
        build_critic('separable', {**_BASE, 'embedding_model': 'mlp', 'embedding_model_y': name,
                                   'hidden_dim_y': [16, 16], 'shared_encoder': False})


def test_deepsets_class_refuses_a_list():
    with pytest.raises(ValueError, match="one hidden width"):
        DeepSets(input_dim=3, hidden_dim=[8, 8], embedding_dim=4)


@pytest.mark.parametrize('name', ['mlp', 'cnn', 'tcn'])
def test_a_list_with_use_decoder_names_the_decoder(name):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((80, 1, 10)).astype('float32')
    y = rng.standard_normal((80, 1, 10)).astype('float32')
    with pytest.raises(ValueError, match="decoder takes one width"):
        nmi.run(x, y, mode='estimate',
                model=Model(embedding_dim=4, hidden_dim=[8, 8], embedding_model=name, use_decoder=True),
                training=Training(n_epochs=1, batch_size=16), show_progress=False, seed=0)
