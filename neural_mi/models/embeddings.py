# neural_mi/models/embeddings.py

import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, Union
from torch.nn.utils import spectral_norm as _spectral_norm

from neural_mi.defaults import default_of, processor_setting
from neural_mi.messages import logger, user_stacklevel
from neural_mi.places import listed_as, setting_place, wrong_value
from neural_mi.transforms import constant_channels

# The nonlinearities a network's hidden layers can use, by name
# (Model(activation=...)). One set for every network the library builds, so an
# unknown name raises a clean error naming the valid options.
ACTIVATIONS = {
    'relu': nn.ReLU,
    'gelu': nn.GELU,
    'tanh': nn.Tanh,
    'elu': nn.ELU,
    'leaky_relu': nn.LeakyReLU,
    'sigmoid': nn.Sigmoid,
    'silu': nn.SiLU,
}

# The kinds of norm layer that _make_norm builds. norm_layer also takes the values of
# neural_mi.defaults.NO_NORM_LAYER, which build none.
NORM_LAYERS = ('batch', 'layer')


def _make_norm(kind: Optional[str], dim: int, bias: bool) -> Optional[nn.Module]:
    """Build the requested norm layer, or a zero-preserving stand-in.

    ``LayerNorm`` and ``BatchNorm`` subtract the mean, so an input entry that is
    exactly zero does not stay zero through them. That defeats the point of
    ``use_bias=False``, which exists so a padded (zero) slot contributes nothing
    downstream. When ``use_bias=False`` is requested, both are replaced by
    ``RMSNorm`` without an affine shift: it rescales by the root-mean-square and
    never centres, so zeros survive it.
    """
    if kind is None:
        return None
    if kind not in NORM_LAYERS:
        raise ValueError(wrong_value(setting_place('norm_layer'), kind,
                                     f"None, {listed_as([repr(k) for k in NORM_LAYERS], 'or')}"))
    if not bias:
        return nn.RMSNorm(dim, elementwise_affine=False)
    return nn.BatchNorm1d(dim) if kind == 'batch' else nn.LayerNorm(dim)


class _ChannelNorm(nn.Module):
    """A norm from :func:`_make_norm` over the channel axis of a ``(batch, channels, ...)`` tensor.

    Layer and RMS norms see the channels at each position. Batch norm sees each
    channel over the batch and the positions.
    """

    def __init__(self, norm: nn.Module):
        super().__init__()
        self.norm = norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.norm, nn.BatchNorm1d):
            return self.norm(x.reshape(x.shape[0], x.shape[1], -1)).reshape(x.shape)
        return self.norm(x.movedim(1, -1)).movedim(-1, 1)


def _make_channel_norm(kind: Optional[str], channels: int, bias: bool) -> Optional[nn.Module]:
    """:func:`_make_norm` for the channels of a convolution's output, or None."""
    norm = _make_norm(kind, channels, bias)
    return None if norm is None else _ChannelNorm(norm)


def _normed(layer: nn.Module, norm: Optional[nn.Module], activation: nn.Module) -> List[nn.Module]:
    """A hidden layer, its norm when there is one, and its activation."""
    return [layer, activation] if norm is None else [layer, norm, activation]


def _norm_or_identity(kind: Optional[str], dim: int, bias: bool) -> nn.Module:
    """:func:`_make_norm` for the features that a readout maps to the embedding, or an identity."""
    norm = _make_norm(kind, dim, bias)
    return nn.Identity() if norm is None else norm


def resolve_activation(name: str) -> type:
    """Look up an activation module class by name.

    Raises a clean ``ValueError`` naming the supported options on a
    genuinely unknown name.
    """
    act_cls = ACTIVATIONS.get(name)
    if act_cls is None:
        raise ValueError(wrong_value(setting_place('activation'), name,
                                     f"one of {listed_as([repr(a) for a in sorted(ACTIVATIONS)], 'or')}"))
    return act_cls


def hidden_widths(hidden_dim, n_layers: int) -> List[int]:
    """The widths of the hidden layers of an encoder: one layer for each width of a list ``hidden_dim``, or
    ``n_layers`` layers of the width ``hidden_dim``."""
    return list(hidden_dim) if isinstance(hidden_dim, list) else [hidden_dim] * n_layers


def no_widths(hidden_dim) -> bool:
    """Whether ``hidden_dim`` is an empty list of widths, which asks for an encoder without a hidden layer."""
    return isinstance(hidden_dim, list) and not hidden_dim


def check_heads(hidden_dim: int, n_heads: int, name: str = 'hidden_dim') -> None:
    """Refuse a width of a transformer that its number of heads does not divide. ``name`` is the setting that
    gave the width."""
    if hidden_dim % n_heads != 0:
        raise ValueError(wrong_value(setting_place(name), hidden_dim,
                                     f"a multiple of nmi.Model(n_heads={n_heads})"))


class _SamePadding:
    """A convolution with 'same' padding: every axis of the window or of the image keeps its length, with zeros outside
    it. A kernel of ``k`` samples gets ``k - 1`` zeros along each axis. An odd kernel is centred on its sample. An even
    one has one zero more at the end, as ``padding='same'`` of torch places it, so it reads one sample more after its
    place than before it."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, bias: bool = True):
        super().__init__(in_channels, out_channels, kernel_size, padding=(kernel_size - 1) // 2, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The layer pads both ends by the same number of zeros. The one zero more of an even kernel is added here,
        # because padding='same' of torch warns about an even kernel.
        if self.kernel_size[0] % 2 == 0:
            x = F.pad(x, (0, 1) * len(self.kernel_size))
        return super().forward(x)


class SameConv1d(_SamePadding, nn.Conv1d):
    """``nn.Conv1d`` with 'same' padding for a kernel of any size."""


class SameConv2d(_SamePadding, nn.Conv2d):
    """``nn.Conv2d`` with 'same' padding for a kernel of any size."""


class BaseEncoder(nn.Module):
    """Abstract base class for embedding models.

    All embedding models should inherit from this class and implement the `forward` method.
    The role of an embedding model is to transform an input tensor into a
    lower-dimensional vector representation (an embedding).

    Class attribute ``input_style`` declares the ``input_dim`` convention
    ``build_critic`` (``neural_mi/models/factory.py``) should use to construct this
    class: ``'flattened'`` (the default) means ``input_dim`` is the fully
    flattened ``n_channels * window_size`` (the MLP convention); ``'channels'``
    means ``input_dim`` is the raw channel count, with the window/sequence
    axis handled internally (the GRU/CNN/Transformer convention). A custom
    ``encoder`` class that needs the ``'channels'`` convention sets
    ``input_style = 'channels'`` on itself. This is the only thing that
    determines which convention it receives.

    Class attribute ``zero_preserving`` declares whether the class can honour
    ``use_bias=False``. With no additive term anywhere, an all-zero input embeds to
    exactly zero, so a window consisting entirely of padding contributes
    nothing. Architectures carrying an input-independent additive term cannot
    do this: the Transformer adds a positional encoding, and a network of
    torchvision has biases baked into its weights. Those set
    ``zero_preserving = False``, and ``build_critic`` warns when ``use_bias=False``
    is asked of them.

    Class attribute ``settings`` declares the ``Model`` settings the class
    reads, each under its own name as a keyword of ``__init__``.
    ``build_critic`` passes a built-in class exactly these, and a call warns
    about a setting that no network of the call reads (``reads``). A custom
    class receives every ``Model`` setting its ``__init__`` names. It receives
    ``hidden_dim``, ``embedding_dim`` and ``n_layers`` when its ``__init__``
    names them or takes ``**kwargs``.

    Five more class attributes say what the library may assume about the class.
    ``image_input`` is true for a class that reads images ``(N, C, H, W)`` without a warning, and ``needs_image`` is
    true for a class that reads nothing else.
    ``hidden_dim_list`` is
    true for a class that takes a list in ``hidden_dim``, one width for each
    hidden layer, and false for one that builds every layer at one width, so
    that a list is refused. ``None`` means that the class reads ``hidden_dim``
    itself. ``needs_rectangular_input`` is true for a class that reads its input
    as a rectangle of known axes, so it cannot take a set of pixels cut out of
    an image or an image whose axes it would have to guess. ``has_pretrained_weights``
    is true for a class that can load trained weights, so that
    ``Model(use_pretrained_weights=True)`` can ask for them.
    """
    input_style: str = 'flattened'
    zero_preserving: bool = True
    settings: FrozenSet[str] = frozenset()
    image_input: bool = False
    needs_image: bool = False
    hidden_dim_list: Optional[bool] = None
    needs_rectangular_input: bool = False
    has_pretrained_weights: bool = False

    def __init__(self):
        super().__init__()

    @classmethod
    def reads(cls, setting: str, n_layers: Optional[int] = None) -> bool:
        """Whether a network of this class built with ``n_layers`` layers has the part ``setting`` names."""
        return setting in cls.settings

    @property
    def readout(self) -> Optional[nn.Module]:
        """The layer that gives the embedding, the last of the network. A critic starts half of its rows at
        zero (``BaseCritic.start_at_zero``). It is ``output_layer`` unless a class says otherwise, and None for a
        custom class without one, whose start the critic leaves as it is."""
        return getattr(self, 'output_layer', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes the embedding for an input tensor.

        Parameters
        ----------
        x : torch.Tensor
            A batch of samples to embed, with shape (batch_size, ...).

        Returns
        -------
        torch.Tensor
            A tensor of shape (batch_size, embedding_dim) representing the embeddings.

        Raises
        ------
        NotImplementedError
            This is an abstract method and must be implemented by subclasses.
        """
        raise NotImplementedError

def xavier(module: nn.Module, kinds: Optional[Tuple[type, ...]] = None) -> None:
    """Draw the initial weights of ``module`` from the Xavier uniform distribution.

    With ``kinds`` the weight of every layer of one of these kinds is drawn and its bias is set to zero. Without
    ``kinds`` every parameter of more than one dimension is drawn, as the transformer does for its attention.
    """
    if kinds is None:
        for p in module.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        return
    for m in module.modules():
        if isinstance(m, kinds):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class MLP(BaseEncoder):
    """A standard Multi-Layer Perceptron (MLP) embedding network.

    This network flattens the input and passes it through a series of fully-connected
    layers to produce an embedding vector.

    Attributes
    ----------
    network : nn.Sequential
        The main sequence of hidden layers.
    output_layer : nn.Linear
        The final linear layer that maps to the embedding dimension.
    """
    settings = frozenset({'use_spectral_norm', 'dropout', 'norm_layer', 'use_bias', 'activation', 'use_linear_path'})
    image_input = True
    hidden_dim_list = True
    # A head (the hybrid critic's, the concat critic's network, a branched encoder's) scores or joins
    # embeddings rather than encoding an input, so it reads every setting but the linear path.
    head_settings = settings - {'use_linear_path'}

    @classmethod
    def reads(cls, setting: str, n_layers: Optional[int] = None) -> bool:
        """An MLP without a hidden layer is one linear layer. Of its settings it reads ``use_bias`` only."""
        return setting in cls.settings and (setting == 'use_bias' or n_layers is None or n_layers > 0)

    def __init__(self, input_dim: int, hidden_dim, embedding_dim: int,
                 n_layers: int, activation: str = default_of('activation'),
                 use_spectral_norm: bool = default_of('use_spectral_norm'),
                 dropout: float = default_of('dropout'),
                 norm_layer: Optional[str] = None, use_bias: bool = default_of('use_bias'),
                 use_linear_path: bool = default_of('use_linear_path')):
        """
        Parameters
        ----------
        input_dim : int
            The dimensionality of the flattened input.
        hidden_dim : int or list of int
            The number of units in each hidden layer.  Two forms are accepted:

            - **int**: all hidden layers have the same width; ``n_layers``
              controls the total number of layers.
            - **list of int**: each element specifies the width of one hidden
              layer (e.g. ``[256, 1024, 256]`` for a bottleneck-then-expand
              architecture).  ``n_layers`` is ignored when a list is given;
              the list length determines the depth.
        embedding_dim : int
            The dimensionality of the output embedding.
        n_layers : int
            The number of hidden layers in the network.  0 gives a linear
            encoder, the input mapped straight to the embedding.  Ignored when
            ``hidden_dim`` is a list.
        activation : str, optional
            The nonlinearity of each hidden layer, a name in ``ACTIVATIONS``.
            Defaults to 'leaky_relu'.
        use_spectral_norm : bool, optional
            If True, applies spectral normalisation to the hidden ``nn.Linear``
            layers.  The output layer is left unnormalised to preserve the full
            expressive range of the embedding.
            Defaults to True.
        dropout : float, optional
            Dropout probability applied after each hidden activation. A value of
            0.0 (default) disables dropout. Values in (0, 1) are useful for
            regularisation, especially with small datasets (e.g. 0.1 to 0.3).
        norm_layer : {None, 'batch', 'layer'}, optional
            Normalisation to apply inside each hidden block, inserted between the
            linear transformation and the activation:

            - ``None`` (default), no normalisation.
            - ``'layer'``: ``nn.LayerNorm``. Stable at any batch size; recommended
              for small datasets where batch statistics are unreliable.
            - ``'batch'``: ``nn.BatchNorm1d``. Effective on large batches but can
              be unstable when batch_size is small (< ~32).
        use_linear_path : bool, optional
            Adds a linear map from the flattened input to the embedding, with
            spectral normalisation, multiplied by one trainable number that
            starts at zero. The map starts closed and opens as training finds a
            use for it. It gives the encoder the linear part of the dependence
            directly, which helps when the information is spread over many weak
            directions. Defaults to True. An MLP without hidden layers is
            linear already and has no path. An MLP that serves as a head rather
            than an encoder (the hybrid critic's, the concat critic's network, a
            branched encoder's, a network of torchvision's) is built with False.
        """
        super().__init__()
        act_fn = resolve_activation(activation)
        _wrap = _spectral_norm if use_spectral_norm else (lambda x: x)

        def _make_hidden_block(in_dim: int, out_dim: int) -> list:
            block = [_wrap(nn.Linear(in_dim, out_dim, bias=use_bias))]
            norm = _make_norm(norm_layer, out_dim, use_bias)
            if norm is not None:
                block.append(norm)
            block.append(act_fn())
            if dropout > 0.0:
                block.append(nn.Dropout(p=dropout))
            return block

        widths = [input_dim, *hidden_widths(hidden_dim, n_layers)]
        self.network = nn.Sequential(*[m for a, b in zip(widths, widths[1:]) for m in _make_hidden_block(a, b)])
        self.output_layer = nn.Linear(widths[-1], embedding_dim, bias=use_bias)
        # The linear path: spectral norm bounds the map, and one number that starts at zero opens it, at a
        # rate that does not grow with the number of inputs.
        use_linear_path = use_linear_path and len(widths) > 1
        self.path = _spectral_norm(nn.Linear(input_dim, embedding_dim, bias=False)) if use_linear_path else None
        self.path_scale = nn.Parameter(torch.zeros(1)) if use_linear_path else None
        xavier(self, (nn.Linear,))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flattens the input and passes it through the MLP, adding the linear path when it has one."""
        # Use reshape (not view) so that non-contiguous inputs (e.g. from
        # permute() in transfer-entropy history arrays) are handled correctly.
        flat = x.reshape(x.shape[0], -1)
        out = self.output_layer(self.network(flat))
        return out if self.path is None else out + self.path_scale * self.path(flat)

class _Convolutional(BaseEncoder):
    """What the two convolutional encoders share (:class:`CNN1D` and :class:`CNN2D`): convolutions of the kind
    ``conv`` feed the final layers, and the last of the final layers gives the embedding."""
    input_style = 'channels'
    hidden_dim_list = True
    needs_rectangular_input = True
    conv = SameConv1d

    def _build(self, input_dim: int, widths: List[int], embedding_dim: int, reduce: List[nn.Module], n_positions: int,
               *, kernel_size: int, activation: str, use_bias: bool, norm_layer: Optional[str]) -> None:
        """Build the convolutions, one for each of ``widths``, and the final layers, and draw their initial weights.
        ``reduce`` turns the output of the convolutions into one vector with ``n_positions`` values for each channel."""
        activation_fn = resolve_activation(activation)
        layers = []
        for c_in, c_out in zip([input_dim, *widths[:-1]], widths):
            layers += _normed(self.conv(c_in, c_out, kernel_size, bias=use_bias),
                              _make_channel_norm(norm_layer, c_out, use_bias), activation_fn())
        self.conv_layers = nn.Sequential(*layers)
        last = widths[-1]
        self.final_layers = nn.Sequential(
            *reduce,
            *_normed(nn.Linear(last * n_positions, last, bias=use_bias), _make_norm(norm_layer, last, use_bias),
                     activation_fn()),
            nn.Linear(last, embedding_dim, bias=use_bias)
        )
        xavier(self.conv_layers, (self.conv,))
        xavier(self.final_layers, (nn.Linear,))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The convolutions of the rows ``x`` through the final layers."""
        return self.final_layers(self.conv_layers(x))

    @property
    def readout(self) -> Optional[nn.Module]:
        """The last of the final layers, which gives the embedding."""
        return self.final_layers[-1]


# How the CNN encoder combines its convolutions: 'flatten' keeps every position of the window, and 'mean'
# averages over it.
POOLING_METHODS = ('flatten', 'mean')


class CNN1D(_Convolutional):
    """A 1D CNN embedding network for sequential data.

    This network runs 1D convolutions along the window, then reads their output
    at every position of the window (``pooling_method='flatten'``, the default) or
    averages it over the window (``pooling_method='mean'``). Flattening keeps where in
    the window a pattern occurs, which a lag or a history window needs, and
    takes the window length from ``window_size``. Averaging makes the encoder
    indifferent to where a pattern occurs and to the window length.

    Attributes
    ----------
    conv_layers : nn.Sequential
        The sequence of convolutional layers.
    final_layers : nn.Sequential
        The flattening or pooling and the fully-connected layers that map to the
        embedding.
    """
    settings = frozenset({'kernel_size', 'pooling_method', 'norm_layer', 'use_bias', 'activation'})

    def __init__(self, input_dim: int, hidden_dim, embedding_dim: int, n_layers: int,
                 activation: str = default_of('activation'), kernel_size: int = default_of('kernel_size'),
                 use_bias: bool = default_of('use_bias'), window_size: Optional[int] = None,
                 pooling_method: str = default_of('pooling_method'), norm_layer: Optional[str] = None):
        """
        Parameters
        ----------
        input_dim : int
            The number of input channels.
        hidden_dim : int or list of int
            The number of channels in the hidden convolutional layers.  When a
            list is given (e.g. ``[64, 128, 64]``), each element sets the output
            channel count of that layer and ``n_layers`` is ignored.
        embedding_dim : int
            The dimensionality of the output embedding.
        n_layers : int
            The number of convolutional layers.  Ignored when ``hidden_dim`` is
            a list.
        activation : str, optional
            The nonlinearity after each convolutional layer and in the final
            layers, a name in ``ACTIVATIONS``. Defaults to 'leaky_relu'.
        kernel_size : int, optional
            The size of the convolutional kernel. An even kernel reads one sample more after its place than before it
            (:class:`SameConv1d`).
        window_size : int, optional
            The window length. ``build_critic`` passes it. Needed by
            ``pooling_method='flatten'``.
        pooling_method : {'flatten', 'mean'}, optional
            Read the convolutions' output at every position of the window
            (``'flatten'``, the default) or average it over the window
            (``'mean'``).
        norm_layer : {None, 'batch', 'layer'}, optional
            Normalisation over the channels after each convolution and after
            the hidden linear layer of the final layers, before the activation.
            ``None`` (default) adds none.
        """
        super().__init__()
        if pooling_method not in POOLING_METHODS:
            raise ValueError(wrong_value(setting_place('pooling_method'), pooling_method,
                                         f"one of {listed_as([repr(m) for m in POOLING_METHODS], 'or')}"))
        if pooling_method == 'flatten' and window_size is None:
            raise ValueError(
                "Model(pooling_method='flatten') reads every position of the window and needs the length of the "
                "window. Pass window_size=..., or Model(pooling_method='mean') to average over the window."
            )
        # 'same' padding keeps the window length, so flattening gives one set of features for each position of the
        # window. Averaging gives one set for a window of any length.
        reduce, n_positions = (([nn.Flatten()], window_size) if pooling_method == 'flatten'
                               else ([nn.AdaptiveAvgPool1d(1), nn.Flatten()], 1))
        self._build(input_dim, hidden_widths(hidden_dim, n_layers), embedding_dim, reduce, n_positions,
                    kernel_size=kernel_size, activation=activation, use_bias=use_bias, norm_layer=norm_layer)


class _WindowEncoder(BaseEncoder):
    """What the encoders of sequences and of sets share (:class:`GRU`, :class:`LSTM`, :class:`LRUEncoder`,
    :class:`TCN`, :class:`Transformer` and :class:`DeepSets`). Each embeds windows ``(N, C, W)`` in ``_embed``. An image
    ``(N, C, H, W)`` reaches ``_embed`` as windows ``(N, C, H*W)``. A call warns about such rows
    (:func:`neural_mi.analysis.task._check_image_rows`)."""
    input_style = 'channels'

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The embedding of the rows ``x``. The pixels of each channel of an image are one window."""
        return self._embed(x.flatten(2) if x.ndim == 4 else x)

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        """The embedding, ``(N, embedding_dim)``, of the windows ``x`` of shape ``(N, C, W)``."""
        raise NotImplementedError


def _recurrent_reads(cls, setting: str, n_layers: Optional[int] = None) -> bool:
    """A recurrent network applies dropout between stacked layers only, so one layer has none."""
    return setting in cls.settings and (setting != 'dropout' or n_layers is None or n_layers > 1)


class _Recurrent(_WindowEncoder):
    """A recurrent embedding network for sequential data. A stack of recurrent layers of the kind ``cell`` reads
    the window, and the output layer maps the last hidden state to the embedding. ``GRU`` and ``LSTM`` are its two
    registered names (``cell`` 'gru' and 'lstm')."""
    settings = frozenset({'use_bidirectional', 'dropout', 'norm_layer', 'use_bias'})
    hidden_dim_list = False
    reads = classmethod(_recurrent_reads)
    cell = 'gru'
    _layers = {'gru': nn.GRU, 'lstm': nn.LSTM}

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, n_layers: int,
                 use_bidirectional: bool = default_of('use_bidirectional'), dropout: float = default_of('dropout'), use_bias: bool = default_of('use_bias'),
                 norm_layer: Optional[str] = None):
        """
        Parameters
        ----------
        input_dim : int
            The number of input channels.
        hidden_dim : int
            The number of features in the hidden state of the recurrent layers.
        embedding_dim : int
            The dimensionality of the output embedding.
        n_layers : int
            The number of recurrent layers.
        use_bidirectional : bool, optional
            If True, the layers read the window in both directions. Defaults to False.
        dropout : float, optional
            Dropout between stacked layers, which a single layer does not have.
        norm_layer : {None, 'batch', 'layer'}, optional
            Normalisation of the features that the output layer maps to the
            embedding. ``None`` (default) adds none.
        """
        super().__init__()
        # The layers have the name of their cell (self.gru or self.lstm). It is part of the names of the parameters in
        # a saved network.
        setattr(self, self.cell, self._layers[self.cell](
            input_size=input_dim, hidden_size=hidden_dim, num_layers=n_layers, bias=use_bias, batch_first=True,
            bidirectional=use_bidirectional, dropout=dropout if n_layers > 1 else 0.0))
        num_directions = 2 if use_bidirectional else 1
        self.norm = _norm_or_identity(norm_layer, hidden_dim * num_directions, use_bias)
        self.output_layer = nn.Linear(hidden_dim * num_directions, embedding_dim, bias=use_bias)

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        # The layers expect (batch, seq, features), but our data is (batch, features, seq)
        layers = getattr(self, self.cell)
        _, h_n = layers(x.permute(0, 2, 1))
        if isinstance(h_n, tuple):
            # An LSTM returns its cell state beside the hidden state.
            h_n = h_n[0]
        # h_n is of shape (num_layers * num_directions, batch, hidden_size). The last layer gives the embedding,
        # with the final forward and backward states concatenated when the layers are bidirectional.
        if layers.bidirectional:
            last_hidden = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        else:
            last_hidden = h_n[-1, :, :]
        return self.output_layer(self.norm(last_hidden))


class GRU(_Recurrent):
    """A Gated Recurrent Unit (GRU) embedding network for sequential data."""
    cell = 'gru'


class LSTM(_Recurrent):
    """An LSTM (Long Short-Term Memory) embedding network for sequential data."""
    cell = 'lstm'


class LockedDropout(nn.Module):
    """Variational (locked) dropout: samples one mask per sequence and
    reuses it across every timestep, instead of an independent mask per
    timestep (``nn.Dropout``'s default), the standard regularization for
    recurrent state-space layers, see Gal & Ghahramani (2016)."""
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0:
            return x
        if self.p == 1:
            # Every unit is dropped, as nn.Dropout(1.0) drops it. The mask below would divide zero by zero.
            return x * 0.0
        mask = x.new_empty(x.size(0), 1, x.size(2), requires_grad=False).bernoulli_(1 - self.p) / (1 - self.p)
        return x * mask.expand_as(x)


class LRULayer(nn.Module):
    """A Linear Recurrent Unit (Orvieto et al., 2023): a complex-valued,
    diagonal linear state-space recurrence. Diagonal (not full-matrix) state
    transitions make the per-timestep recurrence a simple elementwise
    multiply, letting it train stably at depth without the vanishing/
    exploding gradients a naive RNN faces, while still modeling long-range
    temporal structure GRU/LSTM's gating handles differently."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        # A draw at the end of its range rounds to a radius of 1 or to an angle of 0 in 32 bits. The logarithms below
        # would then be infinite. The two clamps move such a draw alone, to the nearest value with finite logarithms.
        radius = (torch.rand(hidden_dim) * (1 - 0.999) + 0.999).clamp_max(1 - 2 ** -23)
        angle = torch.rand(hidden_dim).clamp_min(2 ** -24) * np.pi * 2
        nu_log = torch.log(-0.5 * torch.log(radius))
        theta_log = torch.log(angle)
        self.nu_log = nn.Parameter(nu_log)
        self.theta_log = nn.Parameter(theta_log)
        self.gamma_log = nn.Parameter(torch.log(torch.sqrt(1 - torch.exp(-torch.exp(self.nu_log)) ** 2)))
        self.B_re = nn.Parameter(torch.randn(hidden_dim, hidden_dim) / np.sqrt(hidden_dim))
        self.B_im = nn.Parameter(torch.randn(hidden_dim, hidden_dim) / np.sqrt(hidden_dim))
        self.C_re = nn.Parameter(torch.randn(hidden_dim, hidden_dim) / np.sqrt(hidden_dim))
        self.C_im = nn.Parameter(torch.randn(hidden_dim, hidden_dim) / np.sqrt(hidden_dim))
        self.D = nn.Parameter(torch.randn(hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lam = torch.exp(-torch.exp(self.nu_log) + 1j * torch.exp(self.theta_log))
        gammas = torch.exp(self.gamma_log).unsqueeze(-1)
        B_norm = (self.B_re + 1j * self.B_im) * gammas
        C = self.C_re + 1j * self.C_im
        h = torch.zeros(x.size(0), self.hidden_dim, dtype=torch.cfloat, device=x.device)
        outputs = []
        for t in range(x.size(1)):
            h = lam * h + x[:, t, :].to(torch.cfloat) @ B_norm.T
            outputs.append((h @ C.T).real + x[:, t, :] * self.D)
        return torch.stack(outputs, dim=1)


class LRUBlock(nn.Module):
    """LayerNorm + LRULayer + LockedDropout + a 2-layer GELU MLP, combined
    as a residual block, the standard pre-norm transformer-style block
    shape, with the LRU recurrence standing in for self-attention."""
    def __init__(self, hidden_dim: int, dropout: float, use_bias: bool = default_of('use_bias')):
        super().__init__()
        self.norm = _make_norm('layer', hidden_dim, use_bias)
        self.lru = LRULayer(hidden_dim)
        self.dropout = LockedDropout(dropout)
        self.out_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim, bias=use_bias), nn.GELU(),
                                      nn.Linear(hidden_dim, hidden_dim, bias=use_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        z = self.lru(z)
        z = self.dropout(z)
        return x + self.out_proj(z)


class LRUEncoder(_WindowEncoder):
    """A Linear Recurrent Unit (LRU) embedding network for sequential data.

    A state-space alternative to GRU/LSTM: a stack of :class:`LRUBlock`s
    (each a complex-valued diagonal linear recurrence, see :class:`LRULayer`)
    over a linear input/output projection, temporally mean-pooled to a
    fixed-size embedding.
    """
    settings = frozenset({'dropout', 'norm_layer', 'use_bias'})
    hidden_dim_list = False

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, n_layers: int = default_of('n_layers'),
                 dropout: float = default_of('dropout'), use_bias: bool = default_of('use_bias'),
                 norm_layer: Optional[str] = None):
        """
        Parameters
        ----------
        input_dim : int
            The number of input channels.
        hidden_dim : int
            The width of the LRU recurrence and its surrounding MLP.
        embedding_dim : int
            The dimensionality of the output embedding.
        n_layers : int, optional
            The number of stacked LRUBlocks.
        dropout : float, optional
            Locked-dropout probability inside each block.
        norm_layer : {None, 'batch', 'layer'}, optional
            Normalisation of the pooled features that the output projection
            maps to the embedding. Each block keeps its own layer norm.
            ``None`` (default) adds none.
        """
        super().__init__()
        self.in_proj = nn.Linear(input_dim, hidden_dim, bias=use_bias)
        self.blocks = nn.ModuleList([LRUBlock(hidden_dim, dropout, use_bias=use_bias) for _ in range(n_layers)])
        self.norm = _norm_or_identity(norm_layer, hidden_dim, use_bias)
        self.out_proj = nn.Linear(hidden_dim, embedding_dim, bias=use_bias)

    @property
    def readout(self) -> Optional[nn.Module]:
        """The output projection, which gives the embedding."""
        return self.out_proj

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.in_proj(x)
        for block in self.blocks:
            x = block(x)
        x = x.mean(dim=1)
        return self.out_proj(self.norm(x))


class TCN(_WindowEncoder):
    """A Temporal Convolutional Network (TCN) for sequential data."""
    settings = frozenset({'kernel_size', 'dropout', 'norm_layer', 'use_bias', 'activation'})
    hidden_dim_list = True

    # Inner class for a Chomp layer to remove padding
    class Chomp1d(nn.Module):
        def __init__(self, chomp_size):
            super().__init__()
            self.chomp_size = chomp_size

        def forward(self, x):
            # A kernel of one sample pads nothing, so there is nothing to remove.
            return x[:, :, :-self.chomp_size].contiguous() if self.chomp_size else x

    # Inner class for a TCN block
    class TemporalBlock(nn.Module):
        def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout, activation_fn,
                     use_bias=default_of('use_bias'), norm_layer=None):
            super().__init__()
            self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=use_bias)
            self.chomp1 = TCN.Chomp1d(padding)
            self.norm1 = _make_channel_norm(norm_layer, n_outputs, use_bias)
            self.act1 = activation_fn()
            self.dropout1 = nn.Dropout(dropout)

            self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=use_bias)
            self.chomp2 = TCN.Chomp1d(padding)
            self.norm2 = _make_channel_norm(norm_layer, n_outputs, use_bias)
            self.act2 = activation_fn()
            self.dropout2 = nn.Dropout(dropout)

            self.net = nn.Sequential(*[m for m in (self.conv1, self.chomp1, self.norm1, self.act1, self.dropout1,
                                                   self.conv2, self.chomp2, self.norm2, self.act2, self.dropout2)
                                       if m is not None])
            self.downsample = nn.Conv1d(n_inputs, n_outputs, 1, bias=use_bias) if n_inputs != n_outputs else None
            self.act = activation_fn()

        def forward(self, x):
            out = self.net(x)
            res = x if self.downsample is None else self.downsample(x)
            return self.act(out + res)

    def __init__(self, input_dim: int, hidden_dim, embedding_dim: int, n_layers: int,
                 kernel_size: int = default_of('kernel_size'), dropout: float = default_of('dropout'),
                 use_bias: bool = default_of('use_bias'), activation: str = default_of('activation'),
                 norm_layer: Optional[str] = None):
        """
        Parameters
        ----------
        input_dim : int
            The number of input channels.
        hidden_dim : int or list of int
            The number of channels in each TCN temporal block.  When a list is
            given (e.g. ``[32, 64, 32]``), each element sets the channel count
            of that block and ``n_layers`` is ignored.
        embedding_dim : int
            The dimensionality of the output embedding.
        n_layers : int
            The number of temporal blocks (controls depth and receptive field).
            Ignored when ``hidden_dim`` is a list.
        kernel_size : int, optional
            The size of the convolutional kernel. Defaults to 3.
        dropout : float, optional
            Dropout after each convolution of every temporal block.
        activation : str, optional
            The nonlinearity after each convolution and each residual sum, a
            name in ``ACTIVATIONS``. Defaults to 'leaky_relu'.
        norm_layer : {None, 'batch', 'layer'}, optional
            Normalisation over the channels after each convolution, before its
            activation. ``None`` (default) adds none.
        """
        super().__init__()
        layers = []
        num_channels = hidden_widths(hidden_dim, n_layers)
        for i in range(len(num_channels)):
            dilation_size = 2 ** i
            in_channels = input_dim if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers.append(TCN.TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                            padding=(kernel_size-1) * dilation_size, dropout=dropout,
                                            activation_fn=resolve_activation(activation), use_bias=use_bias,
                                            norm_layer=norm_layer))
        self.network = nn.Sequential(*layers)
        self.output_layer = nn.Linear(num_channels[-1], embedding_dim, bias=use_bias)

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        out = self.network(x)
        # Take the last time step's output for the embedding
        return self.output_layer(out[:, :, -1])

        
class Transformer(_WindowEncoder):
    """A Transformer Encoder model for sequential data."""
    zero_preserving = False   # the positional encoding is an additive, input-independent term
    settings = frozenset({'n_heads', 'dropout', 'norm_layer', 'use_bias', 'activation'})
    hidden_dim_list = False

    class PositionalEncoding(nn.Module):
        """The sinusoidal encoding of the positions of a window, added to its samples. The table of positions
        is built for the longest window that the encoder has received, so a window of any length is encoded.
        The table is no part of the saved state, because it follows from ``d_model`` alone."""
        def __init__(self, d_model):
            super().__init__()
            self.d_model = d_model
            self.register_buffer('pe', self._table(0), persistent=False)

        def _table(self, length):
            position = torch.arange(length).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, self.d_model, 2) * (-math.log(10000.0) / self.d_model))
            pe = torch.zeros(length, 1, self.d_model)
            pe[:, 0, 0::2] = torch.sin(position * div_term)
            # An odd width has one cosine fewer than sines.
            pe[:, 0, 1::2] = torch.cos(position * div_term[:self.d_model // 2])
            return pe

        def forward(self, x):
            seq_len = x.size(0)
            if seq_len > self.pe.size(0):
                self.pe = self._table(seq_len).to(self.pe.device)
            return x + self.pe[:seq_len]

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, n_layers: int,
                 n_heads: int = default_of('n_heads'), dropout: float = default_of('dropout'), use_bias: bool = default_of('use_bias'),
                 activation: str = default_of('activation'), norm_layer: Optional[str] = None):
        """
        Parameters
        ----------
        input_dim : int
            The number of input channels.
        hidden_dim : int
            The main model dimension (`d_model`). Must be divisible by n_heads.
        embedding_dim : int
            The dimensionality of the output embedding.
        n_layers : int
            The number of stacked Transformer encoder layers.
        n_heads : int, optional
            The number of multi-head attention heads. Defaults to 4.
        dropout : float, optional
            Dropout inside each encoder layer, as ``nn.TransformerEncoderLayer`` applies it.
        activation : str, optional
            The nonlinearity of each encoder layer's feed-forward block, a name
            in ``ACTIVATIONS``. Defaults to 'leaky_relu'.
        norm_layer : {None, 'batch', 'layer'}, optional
            Normalisation of the features that the output layer maps to the
            embedding. Each encoder layer keeps its own layer norms. ``None``
            (default) adds none.
        """
        super().__init__()
        check_heads(hidden_dim, n_heads)
        
        self.model_dim = hidden_dim
        self.pos_encoder = Transformer.PositionalEncoding(hidden_dim)
        self.input_proj = nn.Linear(input_dim, hidden_dim, bias=use_bias)
        encoder_layers = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads, dropout=dropout,
                                                    activation=resolve_activation(activation)(),
                                                    batch_first=True, bias=use_bias)
        # The nested tensors of torch serve windows with a padding mask, and the encoder gives none. torch warns about
        # each network that cannot use them.
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=n_layers,
                                                         enable_nested_tensor=False)
        self.norm = _norm_or_identity(norm_layer, hidden_dim, use_bias)
        self.output_layer = nn.Linear(hidden_dim, embedding_dim, bias=use_bias)
        xavier(self)

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1) # (batch, seq, features)
        x = self.input_proj(x) * math.sqrt(self.model_dim)
        x = self.pos_encoder(x.permute(1, 0, 2)).permute(1, 0, 2) # Apply positional encoding
        output = self.transformer_encoder(x)
        # Use the output of the first token '[CLS]'-style for the embedding
        return self.output_layer(self.norm(output[:, 0, :]))



class DeepSets(_WindowEncoder):
    """Permutation-invariant encoder for spike windows.

    A spike window is a *set* of times, not an ordered vector. The flattened
    encoders give slot ``j`` its own weight column, so "the third spike" becomes a feature and padded slots stay inert only because zero times any
    weight is zero. This encoder instead applies a shared ``phi`` to each spike
    time, sums over the slots that actually hold a spike using an explicit
    occupancy mask, and maps the sum through ``rho``:

        ``embedding = rho( sum_j mask_j * phi(t_j) )``

    Padding is excluded by the mask instead of by relying on the sentinel
    being zero, and the result does not depend on the order spikes appear in.
    Aggregation is a sum instead of a mean, so a window's spike count still
    reaches the embedding.

    Where it may suit. The aggregation treats a window as an unordered collection of times, matching what a window of raw spike times is. the last
    axis of that tensor is spike rank, not time, so nothing is discarded by
    ignoring its order. That makes it a reasonable choice when the question is *where* spikes fall within a window. It is less suited to binned spike data,
    where the last axis is time and its ordering carries the structure, and to
    signals whose information is in the spike count, since permutation
    invariance drops the slot-occupancy pattern that expresses a count most
    directly.

    Which encoder actually performs best is a property of the data, so it is
    worth comparing against the alternatives on a case with a known answer
    (see :mod:`neural_mi.generators`) instead of choosing on architecture
    alone.

    Parameters
    ----------
    input_dim : int
        Number of neurons (channels).
    hidden_dim : int
        Width of both ``phi`` and ``rho``.
    embedding_dim : int
        Output embedding dimensionality.
    n_layers : int, optional
        Hidden layers in ``phi``. Defaults to 2.
    use_bias : bool, optional
        Defaults to True. Note that ``phi`` maps a scalar spike time, so
        without a bias it is positively homogeneous in that time and cannot
        localise a value; this encoder depends on the bias more than the
        flattened ones do.
    activation : str, optional
        The nonlinearity of each hidden layer of ``phi`` and ``rho``, a name in
        ``ACTIVATIONS``. Defaults to 'leaky_relu'.
    norm_layer : {None, 'batch', 'layer'}, optional
        Normalisation in the hidden layer of ``rho``, before its activation.
        ``None`` (default) adds none.
    padding_value : float, optional
        The padding sentinel to mask out, matching the value the spike
        processor used. Defaults to 0.0.
    """
    hidden_dim_list = False
    settings = frozenset({'norm_layer', 'use_bias', 'activation'})

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int,
                 n_layers: int = default_of('n_layers'), use_bias: bool = default_of('use_bias'),
                 padding_value: float = processor_setting('spike', {}, 'padding_value'),
                 activation: str = default_of('activation'),
                 norm_layer: Optional[str] = None):
        super().__init__()
        self.padding_value = float(padding_value)
        width = hidden_dim
        act = resolve_activation(activation)
        phi = [nn.Linear(1, width, bias=use_bias), act()]
        for _ in range(max(0, n_layers - 1)):
            phi += [nn.Linear(width, width, bias=use_bias), act()]
        self.phi = nn.Sequential(*phi)
        # A norm reads the hidden layer of rho, the summed set. In phi, batch statistics would include the
        # empty slots that the mask removes afterwards.
        self.rho = nn.Sequential(
            *_normed(nn.Linear(width * input_dim, width, bias=use_bias), _make_norm(norm_layer, width, use_bias), act()),
            nn.Linear(width, embedding_dim, bias=use_bias))

    @property
    def readout(self) -> Optional[nn.Module]:
        """The last layer of ``rho``, which gives the embedding."""
        return self.rho[-1]

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_neurons, max_slots)
        mask = (x != self.padding_value).to(x.dtype).unsqueeze(-1)
        h = self.phi(x.unsqueeze(-1))          # (batch, neurons, slots, width)
        h = (h * mask).sum(dim=2)              # masked sum over slots
        return self.rho(h.flatten(1))


class CNN2D(_Convolutional):
    """A 2D CNN embedding network for image-like data with shape (N, C, H, W).

    Uses Conv2d blocks followed by ``AdaptiveAvgPool2d(1)`` to collapse any
    spatial size to a fixed-length vector, then two linear layers to produce
    the embedding.  The adaptive pooling means the network is picklable at
    construction time and handles variable spatial dimensions without any
    ``input_shape`` argument, only the number of input channels is needed.

    Attributes
    ----------
    conv_layers : nn.Sequential
        Sequence of Conv2d + activation blocks.
    final_layers : nn.Sequential
        Adaptive pooling, flatten, and two linear projection layers.
    """
    settings = frozenset({'kernel_size', 'norm_layer', 'use_bias', 'activation'})
    image_input = True
    needs_image = True
    conv = SameConv2d

    def __init__(self, input_dim: int, hidden_dim, embedding_dim: int, n_layers: int,
                 activation: str = default_of('activation'), kernel_size: int = default_of('kernel_size'),
                 use_bias: bool = default_of('use_bias'), norm_layer: Optional[str] = None):
        """
        Parameters
        ----------
        input_dim : int
            Number of input channels (C in (N, C, H, W)).
        hidden_dim : int or list of int
            Number of feature maps in each Conv2d layer.  When a list is given
            (e.g. ``[32, 64, 32]``), each element sets the output channel count
            of that layer and ``n_layers`` is ignored.
        embedding_dim : int
            Dimensionality of the output embedding.
        n_layers : int
            Number of Conv2d layers.  Ignored when ``hidden_dim`` is a list.
        activation : str, optional
            The nonlinearity after each Conv2d layer and in the final layers, a
            name in ``ACTIVATIONS``. Defaults to 'leaky_relu'.
        kernel_size : int, optional
            Convolutional kernel size, for the height and for the width. An even kernel reads one pixel more after
            its place than before it (:class:`SameConv2d`). Defaults to 3.
        norm_layer : {None, 'batch', 'layer'}, optional
            Normalisation over the channels after each convolution and after
            the hidden linear layer of the final layers, before the activation.
            ``None`` (default) adds none.
        """
        super().__init__()
        # AdaptiveAvgPool2d(1) collapses any (H, W) → (1, 1), giving a fixed-size
        # representation that is fully picklable at construction time.
        self._build(input_dim, hidden_widths(hidden_dim, n_layers), embedding_dim,
                    [nn.AdaptiveAvgPool2d(1), nn.Flatten()], 1, kernel_size=kernel_size, activation=activation,
                    use_bias=use_bias, norm_layer=norm_layer)



class TorchvisionEncoder(BaseEncoder):
    """An encoder of images built from a network of ``torchvision.models``, with an MLP head.

    ``Model(encoder='resnet18')`` selects it, as does the name of every other classification network of torchvision
    (``torchvision.models.list_models(module=torchvision.models)``).
    Input shape: ``(N, C, H, W)``, as for ``CNN2D``. The classification head of the network is dropped. A global
    average pool turns its features into one vector for any size of image, and an MLP head maps the vector to the
    embedding, with ``hidden_dim``, ``n_layers`` and ``embedding_dim``. When the images have another number of
    channels than the network expects, a trainable 1x1 convolution maps them. Images of another size than the network
    reads are resized to it by bilinear interpolation. This size is 224 by 224 pixels, or the size that torchvision
    built a ViT for.

    The whole network trains by default. ``use_pretrained_weights=True`` loads its default weights.
    ``Model(freeze_encoder=True)`` keeps the network fixed (:class:`FrozenEncoder`), and the channel adapter and the
    head still train.

    Parameters
    ----------
    input_dim : int
        The number of channels of the images.
    hidden_dim, embedding_dim, n_layers
        The MLP head's.
    network : str
        The name of the network in ``torchvision.models``, such as ``'resnet18'`` or ``'efficientnet_b0'``.
    use_pretrained_weights : bool, optional
        Load the default weights of the network. Defaults to False.
    load_weights : bool, optional
        False builds the network in the form that it has with these weights and loads none, for a saved network,
        whose file has every weight. Defaults to True.
    use_spectral_norm, dropout, norm_layer, use_bias, activation
        The MLP head's, as :class:`MLP` takes them.

    Notes
    -----
    Requires ``torchvision`` (``pip install "neural_mi[vision]"``).
    """
    zero_preserving = False   # a network of torchvision has biases baked into its weights
    input_style = 'channels'
    settings = frozenset({'use_pretrained_weights', 'use_spectral_norm', 'dropout', 'norm_layer', 'use_bias',
                          'activation'})
    image_input = True
    needs_image = True
    hidden_dim_list = True
    needs_rectangular_input = True
    has_pretrained_weights = True

    @classmethod
    def reads(cls, setting: str, n_layers: Optional[int] = None) -> bool:
        """The MLP head reads the settings of an MLP (:meth:`MLP.reads`)."""
        return setting in cls.settings and (setting == 'use_pretrained_weights' or MLP.reads(setting, n_layers))

    def __init__(self, input_dim: int, hidden_dim, embedding_dim: int, n_layers: int, network: str = 'resnet18',
                 use_pretrained_weights: bool = default_of('use_pretrained_weights'), load_weights: bool = True,
                 use_spectral_norm: bool = default_of('use_spectral_norm'), dropout: float = default_of('dropout'),
                 norm_layer: Optional[str] = None, use_bias: bool = default_of('use_bias'),
                 activation: str = default_of('activation')):
        super().__init__()
        self.network = network
        self._pretrained = use_pretrained_weights
        full = _torchvision_network(network, use_pretrained_weights, load_weights)

        # The classification head goes, and the feature extractor stays. A network with a part `features` (VGG,
        # AlexNet, EfficientNet and others) gives it. In the other networks (ResNet, RegNet and others) the last
        # child is the classification head, and the children before it run in order. The features of a Swin network
        # have their channels on the last axis, so such a network runs its own forward, which pools them.
        if isinstance(full, _torchvision_models(network).SwinTransformer):
            self.backbone = _without_classifier(full)
        else:
            self.backbone = full.features if hasattr(full, 'features') else nn.Sequential(*list(full.children())[:-1])

        # The number of channels that the network expects, from its first convolution.
        _backbone_in_ch = 3
        for _m in full.modules():
            if isinstance(_m, nn.Conv2d):
                _backbone_in_ch = _m.in_channels
                break

        # A trainable 1x1 convolution maps the channels of the images to those of the network.
        if input_dim != _backbone_in_ch:
            logger.info(
                f"The network {network!r} of torchvision expects {_backbone_in_ch} channel(s). The images have "
                f"{input_dim}. A trainable 1x1 convolution maps the channels."
            )
            self._channel_adapt: Optional[nn.Module] = nn.Conv2d(input_dim, _backbone_in_ch, kernel_size=1, bias=False)
        else:
            self._channel_adapt = None

        # The size of the features, from one input at the size that the network reads. A ViT reads images of the size
        # that torchvision built it for, and every other network reads images of 224x224 pixels. The children of some
        # networks (GoogLeNet, Inception v3, MaxViT, ViT) do not run in order. Such a network runs its own forward with
        # its classification head replaced (_without_classifier).
        _probe_size = getattr(full, 'image_size', 224)
        probe = torch.zeros(1, _backbone_in_ch, _probe_size, _probe_size)
        self.backbone.eval()
        with torch.no_grad():
            try:
                feat = self.backbone(probe)
            except (RuntimeError, NotImplementedError, AssertionError, ValueError, TypeError):
                self.backbone = _without_classifier(full).eval()
                feat = self.backbone(probe)
        # A global pool turns the features of an image into one vector for any size of image. A network that
        # already gives one vector, such as the class token of a ViT, needs none.
        self.global_pool = (nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()) if feat.dim() == 4
                            else nn.Identity())
        backbone_out_dim = self.global_pool(feat).shape[1]
        self.backbone.train()
        self._expected_spatial = _probe_size
        self._upsample: Optional[nn.Module] = None  # set on the first forward if the size differs

        # The trainable MLP head, built with the call's MLP settings.
        self.head = MLP(backbone_out_dim, hidden_dim, embedding_dim, n_layers, use_linear_path=False,
                        use_spectral_norm=use_spectral_norm, dropout=dropout, norm_layer=norm_layer, use_bias=use_bias,
                        activation=activation)

    @property
    def frozen_part(self) -> nn.Module:
        """The part that ``Model(freeze_encoder=True)`` keeps fixed: the network of torchvision. The channel
        adapter and the MLP head still train."""
        return self.backbone

    @property
    def first_layer(self) -> nn.Module:
        """The part that reads the images first: the channel adapter, or the network of torchvision without one."""
        return self.backbone if self._channel_adapt is None else self._channel_adapt

    @property
    def readout(self) -> Optional[nn.Module]:
        """The readout of the MLP head."""
        return self.head.readout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The features of the network, pooled, through the MLP head: ``(N, C, H, W)`` to ``(N, embedding_dim)``."""
        if self._channel_adapt is not None:
            x = self._channel_adapt(x)
        # The upsampling is created on the first forward, when the size of the images is known. It has no
        # parameters, so it needs no move to the device of the network.
        H, W = x.shape[-2], x.shape[-1]
        if self._upsample is None and (H != self._expected_spatial or W != self._expected_spatial):
            import warnings as _warnings
            size = self._expected_spatial
            lower = (" This can lower the quality of the pretrained features of very small images."
                     if self._pretrained and min(H, W) < size else "")
            _warnings.warn(
                f"The images are {H}x{W}. The encoder resizes them to {size}x{size} by bilinear interpolation before "
                f"the network {self.network!r} of torchvision reads them.{lower}",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
            self._upsample = nn.Upsample(size=(self._expected_spatial, self._expected_spatial), mode='bilinear',
                                         align_corners=False)
        if self._upsample is not None:
            x = self._upsample(x)
        return self.head(self.global_pool(self.backbone(x)))


class FrozenEncoder(BaseEncoder):
    """An encoder that stays fixed while a head on top of it trains (``Model(freeze_encoder=True)``).

    Every parameter of the frozen part keeps its value, and the part stays in eval mode, so that its BatchNorm
    statistics stay as well. An encoder names its frozen part in the property ``frozen_part``, as
    :class:`TorchvisionEncoder` names its network, and the rest of it trains. Every other encoder is frozen whole and
    gets an MLP head that trains. The head maps the embedding of the encoder to an embedding of the same size, with
    ``hidden_dim`` and ``n_layers``. ``head_settings`` are the settings of :class:`MLP` for the head.
    """

    def __init__(self, encoder: nn.Module, embedding_dim: int, hidden_dim, n_layers: int, **head_settings):
        super().__init__()
        self.encoder = encoder
        frozen = self._frozen
        for param in frozen.parameters():
            param.requires_grad = False
        frozen.eval()
        self.head = (None if frozen is not encoder
                     else MLP(embedding_dim, hidden_dim, embedding_dim, n_layers,
                              **{'use_linear_path': False, **head_settings}))

    @property
    def _frozen(self) -> nn.Module:
        """The part that stays fixed, looked up on each use, so that it is no submodule of its own beside
        ``encoder``."""
        return getattr(self.encoder, 'frozen_part', self.encoder)

    @property
    def readout(self) -> Optional[nn.Module]:
        """The readout of the head that trains."""
        return self.head.readout if self.head is not None else getattr(self.encoder, 'readout', None)

    def forward(self, x):
        z = self.encoder(x)
        return z if self.head is None else self.head(z)

    def train(self, mode: bool = True):
        """Set the training mode, but keep the frozen part in eval mode."""
        super().train(mode)
        self._frozen.eval()
        return self


def _without_classifier(full: nn.Module) -> nn.Module:
    """``full`` with its last child, the classification head, replaced by an identity, so that its own forward
    gives the features in front of the head. Its auxiliary heads are switched off, as torchvision does for a
    GoogLeNet or an Inception v3 that is loaded without them."""
    last = list(full.named_children())[-1][0]
    setattr(full, last, nn.Identity())
    if getattr(full, 'aux_logits', False):
        full.aux_logits = False
        for name in ('aux1', 'aux2', 'AuxLogits'):
            if hasattr(full, name):
                setattr(full, name, None)
    return full


def _torchvision_models(network: str):
    """``torchvision.models``, or the error that names the extra that installs it."""
    try:
        import torchvision.models as models
    except ImportError as exc:
        raise ImportError(
            f"Model(encoder={network!r}) names a network of torchvision. Install torchvision with "
            f"pip install \"neural_mi[vision]\"."
        ) from exc
    return models


def _torchvision_network(network: str, use_pretrained_weights: bool, load_weights: bool) -> nn.Module:
    """The network ``network`` of torchvision, with random weights or with its default weights. Without
    ``load_weights`` a network with default weights has the form that torchvision gives it for them, and random
    weights. A ViT is built for the size of the images of its weights. GoogLeNet and Inception v3 move their input to
    the range of their weights, and GoogLeNet has no auxiliary heads."""
    models = _torchvision_models(network)
    if load_weights or not use_pretrained_weights:
        return models.get_model(network, weights='DEFAULT' if use_pretrained_weights else None)
    form = {}
    if network.startswith('vit_'):
        form['image_size'] = models.get_model_weights(network).DEFAULT.meta['min_size'][0]
    elif network in ('googlenet', 'inception_v3'):
        form = {'transform_input': True, 'init_weights': False, 'aux_logits': network == 'inception_v3'}
    return models.get_model(network, weights=None, **form)


@functools.lru_cache(maxsize=None)
def torchvision_names() -> Tuple[str, ...]:
    """The names of the classification networks of torchvision, ``torchvision.models.list_models(module=
    torchvision.models)``, or none without torchvision. The networks for detection, segmentation, video and optical
    flow give no vector of features of an image, so they are no encoders."""
    try:
        import torchvision.models as models
    except ImportError:
        return ()
    return tuple(models.list_models(module=models))


def encoder_class(name: Optional[str]) -> Optional[type]:
    """The class of the encoder ``name``: an encoder of the library (``ENCODERS``), or :class:`TorchvisionEncoder`
    for a name of :func:`torchvision_names`. None for a name that neither has."""
    if name in ENCODERS:
        return ENCODERS[name]
    return TorchvisionEncoder if name in torchvision_names() else None


def loads_pretrained_weights(name: Optional[str]) -> bool:
    """Whether ``Model(use_pretrained_weights=True)`` can load weights for the encoder ``name``: a class with
    ``has_pretrained_weights``, and for a network of torchvision one with default weights."""
    cls = encoder_class(name)
    if not getattr(cls, 'has_pretrained_weights', False):
        return False
    if cls is not TorchvisionEncoder:
        return True
    import torchvision.models as models
    try:
        return len(list(models.get_model_weights(name))) > 0
    except (ValueError, KeyError):
        return False


def unknown_encoder(name: str, key: str = 'encoder', place: Optional[str] = None) -> ValueError:
    """The error for an encoder that neither the library nor torchvision knows. ``place`` writes where the call gave
    it, as ``nmi.Model(encoder=...) in sweep_grid`` for a value of a grid."""
    names = "torchvision.models.list_models(module=torchvision.models) lists their names."
    vision = (f"Every classification network of torchvision is accepted as well. {names}" if torchvision_names()
              else f"Every classification network of torchvision is accepted once torchvision is installed with "
                   f"pip install \"neural_mi[vision]\". {names}")
    return ValueError(wrong_value(place or f"nmi.Model({key}=...)", name, f"an encoder of the library "
                                  f"({listed_as([repr(n) for n in ENCODERS], 'or')}) or a network of torchvision")
                      + f" {vision} A class of your own goes in {setting_place(f'custom_{key}')}.")


# The number of rows that ChannelScaling.fit reads at once. It changes the memory of the fit and no number.
_ROWS_AT_ONCE = 4096


class ChannelScaling(nn.Module):
    """Removes the units and the offset of its input by statistics of the training rows, one scale per unit.

    ``mode`` is how, as the stream behind the input asks (:data:`neural_mi.data.processors.SCALING_OF_KIND`):

    - ``'channel'`` centres each channel and divides it by its own standard deviation, for a stream whose
      channels can each be a different quantity.
    - ``'counts'`` centres each channel and divides every channel by one spread, that of the whole stream,
      for spike counts, whose channels share a unit.
    - ``'times'`` divides every value by one root mean square, that of the whole stream, for spike times.

    An input that several signals share, such as the past of Y and of W, has a pair ``(mode, number of channels)`` for
    each signal in place of one mode. Each signal then has statistics of its own. A mode of None leaves its signal as
    it is.

    ``centre=False`` turns the centring off, for an encoder without biases, which could not add an offset
    back. The mode ``'channel'`` then divides each channel by its root mean square about zero, so a channel of one
    value that is not 0 is divided by the size of that value.

    ``empty`` is the value that marks an empty slot of spike times. It takes no part in the statistics and comes out
    where it went in. A centred value could land on it, so spike times are never centred. No other mode reads it.

    The statistics are buffers, so they are saved with the network and applied
    wherever it is used again. They start as the identity and :meth:`fit` sets
    them, in double precision. A constant channel keeps a scale of 1, as the
    data check judges it (:func:`neural_mi.transforms.constant_channels`). The
    judgement compares a channel with its own values, so data in any unit is
    scaled. ``Model(use_input_scaling=True)`` puts one in front of an encoder's input
    (:class:`InputScaling`), or of each side of the concat critic.
    """

    def __init__(self, n_channels: int, mode: Union[str, tuple] = 'channel', centre: bool = True,
                 empty: Optional[float] = None):
        super().__init__()
        self.signals = mode if isinstance(mode, tuple) else ((mode, n_channels),)
        self.centre, self.empty = centre, empty if any(own == 'times' for own, _ in self.signals) else None
        self.register_buffer('shift', torch.zeros(n_channels))
        self.register_buffer('scale', torch.ones(n_channels))

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> None:
        """Set the statistics from the rows ``x``, shaped ``(n, n_channels, ...)``."""
        start = 0
        for mode, width in self.signals:
            channels = slice(start, start + width)
            if mode:
                for buffer, values in zip((self.shift, self.scale), self._statistics(x[:, channels], mode)):
                    buffer[channels].copy_(values)
            start += width

    def _statistics(self, x: torch.Tensor, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """The shift and the scale of each channel of one signal under ``mode``, from its rows ``x``."""
        dims, centre = [d for d in range(x.ndim) if d != 1], self.centre and mode != 'times'
        view = (1, -1) + (1,) * (x.ndim - 2)

        def total(value) -> torch.Tensor:
            """The sum of ``value(part, real)`` over the rows, for each channel. The rows are read in parts, because
            their copy in double precision takes twice their memory. ``real`` marks the values of a part that are no
            empty slot. The rows are compared with the value of an empty slot in their own precision, as forward
            compares them. Many values, such as -0.1, change with the precision."""
            sums = []
            for part in x.split(_ROWS_AT_ONCE):
                real = (part != self.empty) if self.empty is not None else torch.ones_like(part, dtype=torch.bool)
                # The GPU of a Mac has no double precision, so the statistics of rows that lie there come from the CPU.
                part, real = (part.cpu(), real.cpu()) if part.device.type == 'mps' else (part, real)
                sums.append(value(part.double(), real).sum(dim=dims))
            return torch.stack(sums).sum(dim=0)

        n_real = total(lambda part, real: real)
        count = n_real.clamp_min(1)
        shift = total(lambda part, real: part * real) / count if centre else torch.zeros_like(count).double()
        square = total(lambda part, real: (part - shift.view(view)) ** 2 * real)
        if mode == 'channel':
            spread = (square / (count - 1).clamp_min(1)).sqrt()
            # A centred spread is the standard deviation, which constant_channels compares with the ends of the channel.
            # Without centring the spread is the root mean square about zero. A channel of one value that is not 0 has
            # such a spread.
            ends = ((x.amin(dim=dims).cpu().numpy(), x.amax(dim=dims).cpu().numpy()) if centre and x.numel()
                    else ())
            constant = torch.as_tensor(constant_channels(spread.cpu().numpy(), *ends), device=spread.device)
            scale = torch.where(constant, torch.ones_like(spread), spread)
        else:
            one = float((square.sum() / n_real.sum().clamp_min(1)).sqrt())
            scale = torch.full_like(square, one if one > 0 else 1.0)
        return shift, scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        view = (1, -1) + (1,) * (x.ndim - 2)
        out = (x - self.shift.view(view)) / self.scale.view(view)
        return out if self.empty is None else torch.where(x == self.empty, x, out)


class InputScaling(nn.Module):
    """An encoder whose input passes through :class:`ChannelScaling` first, one per part of a paired input.

    ``modes`` says how each part is scaled (:class:`ChannelScaling`), one entry per part, ``None`` for a part
    left as it is, as a categorical stream is. ``centre=False`` is for an encoder without biases and applies
    to every part. ``empty`` is the padding value of spike times, a pair of them for a paired input, and applies to
    the parts scaled as spike times.
    """

    def __init__(self, encoder: nn.Module, n_channels, modes, centre: bool = True, empty=None):
        super().__init__()
        self.encoder = encoder
        channels = n_channels if isinstance(n_channels, tuple) else (n_channels,)
        empties = empty if isinstance(empty, tuple) else (empty,) * len(channels)
        self.scalers = nn.ModuleList(
            ChannelScaling(c, mode, centre=centre, empty=value) if mode else nn.Identity()
            for c, mode, value in zip(channels, modes, empties))

    def fit(self, x) -> None:
        for scaler, part in zip(self.scalers, x if isinstance(x, (tuple, list)) else (x,)):
            if isinstance(scaler, ChannelScaling):
                scaler.fit(part)

    @property
    def readout(self) -> Optional[nn.Module]:
        """The readout of the encoder behind the scaling."""
        return getattr(self.encoder, 'readout', None)

    def scaled(self, x):
        """The rows ``x`` as the encoder behind the scaling reads them, a pair for a paired input."""
        if isinstance(x, (tuple, list)):
            return tuple(scaler(part) for scaler, part in zip(self.scalers, x))
        return self.scalers[0](x)

    def forward(self, x):
        return self.encoder(self.scaled(x))


class VariationalWrapper(nn.Module):
    """Generic variational wrapper for any embedding model.

    Adds a reparameterized Gaussian latent variable on top of any deterministic
    base encoder.  The base encoder is treated as a feature extractor that maps
    inputs to a deterministic representation of shape ``(batch, embedding_dim)``.
    Two linear heads then project that representation to the mean ``μ`` and
    log-variance ``log σ²`` of a Gaussian distribution.

    At **training time** the forward pass returns a sample
    ``z = μ + ε·σ`` (reparameterization trick) together with the
    per-sample-averaged KL divergence ``KL(N(μ, σ²) ‖ N(0, I))``.

    At **evaluation time** the forward pass returns ``μ`` directly and a KL
    contribution of exactly ``0.0``, giving a deterministic, stable embedding
    for downstream tasks.

    It gives variational embeddings to *all* encoder architectures (MLP, CNN1D,
    GRU, LSTM, TCN, Transformer, and any custom encoder).  Enable it with
    ``Model(use_variational=True)``; ``build_critic`` wraps the selected encoder
    automatically.

    Parameters
    ----------
    base_encoder : nn.Module
        Any embedding model whose ``forward`` method returns a tensor of shape
        ``(batch, embedding_dim)``.
    embedding_dim : int
        The dimensionality of the embedding produced by ``base_encoder``.
    use_bias : bool, default=True
        Whether the two linear heads have biases (``Model(use_bias=...)``).

    Attributes
    ----------
    base_encoder : nn.Module
        The wrapped deterministic encoder.
    mu_head : nn.Linear
        Linear projection from ``embedding_dim → embedding_dim`` producing the mean.
    log_var_head : nn.Linear
        Linear projection from ``embedding_dim → embedding_dim`` producing the
        log-variance.  Output is clamped to ``[−10, 4]`` for numerical
        stability.
    """

    def __init__(self, base_encoder: nn.Module, embedding_dim: int, use_bias: bool = default_of('use_bias')):
        super().__init__()
        self.base_encoder = base_encoder
        self.mu_head = nn.Linear(embedding_dim, embedding_dim, bias=use_bias)
        self.log_var_head = nn.Linear(embedding_dim, embedding_dim, bias=use_bias)
        for head in (self.mu_head, self.log_var_head):
            xavier(head, (nn.Linear,))

    @classmethod
    def sharing(cls, other: 'VariationalWrapper', base_encoder: nn.Module) -> 'VariationalWrapper':
        """A wrapper of ``base_encoder`` that uses ``other``'s heads: the second side of a shared encoder
        whose sides scale their inputs apart, around the same encoder."""
        wrapper = cls.__new__(cls)
        nn.Module.__init__(wrapper)
        wrapper.base_encoder = base_encoder
        wrapper.mu_head, wrapper.log_var_head = other.mu_head, other.log_var_head
        return wrapper

    @property
    def readout(self) -> Optional[nn.Module]:
        """The head that gives the mean of the embedding."""
        return self.mu_head

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode ``x`` through the base encoder and sample from the posterior.

        Parameters
        ----------
        x : torch.Tensor or tuple of torch.Tensor
            Input accepted by ``base_encoder``: any shape, or the pair a
            difference's joint term reads.

        Returns
        -------
        z : torch.Tensor
            Shape ``(batch, embedding_dim)``.  Sampled embedding at training time;
            mean embedding at evaluation time.
        kl_loss : torch.Tensor
            Scalar KL divergence ``KL(N(μ, σ²) ‖ N(0, I))`` normalised by
            batch size.  Returns ``0.0`` at evaluation time.
        """
        h = self.base_encoder(x)                     # (batch, embedding_dim)
        mu = self.mu_head(h)                          # (batch, embedding_dim)
        log_var = self.log_var_head(h).clamp(-10.0, 4.0)

        if not self.training:
            return mu, mu.new_tensor(0.0)

        # Reparameterization trick: z = μ + ε·σ
        std = torch.exp(0.5 * log_var)
        z = mu + torch.randn_like(std) * std

        # KL divergence normalised by batch size for training stability
        kl_loss = -0.5 * torch.sum(1.0 + log_var - mu.pow(2) - log_var.exp())
        kl_loss = kl_loss / h.shape[0]
        return z, kl_loss


class BranchedEncoder(BaseEncoder):
    """The X encoder of every term of a difference quantity: each part of X on a branch of its own, and one MLP
    head over the branches' embeddings.

    A difference such as conditional MI, transfer entropy or interaction information subtracts a term that sees
    the conditioning set ``C`` alone from a joint term that sees ``C`` beside the rest of X, ``A``. The joint
    term's encoder has a branch for ``A`` and one for ``C``; the other term's has the branch for ``C``. Both end
    in the same head, so the path ``C`` takes is the same network in both terms, the conditioning term's being
    the joint term's with ``A``'s branch removed. Both terms then learn their shared part the same way, and the
    errors they make on it largely cancel in the difference (``THEORY.md``, amplification). ``build_critic``
    builds it for every term of a difference, with the call's X encoder (the built-in ``encoder`` or
    ``custom_encoder``) as ``branch_cls``.

    A joint X arrives as the pair ``(a, c)``, each part at its own window length and channel count.

    Parameters
    ----------
    input_dim : int or tuple of (int, int)
        The input size of each part, ``(dim_a, dim_c)`` for a joint X, in ``branch_cls``'s own convention.
    embedding_dim : int
        The width of the embedding of each branch and of the head.
    branch_cls : type
        The encoder class of every branch.
    branch_kwargs : dict
        The keyword arguments of every branch, by name, so ``branch_cls`` can take them in any order. A
        ``window_size`` or a ``padding_value`` in it is a pair for a joint X, and each branch gets the value of its
        part.
    head : dict, optional
        The settings of :class:`MLP` for the head, whatever the class of the
        branches: those of ``MLP.head_settings`` and ``use_linear_path``.
    """
    input_style = 'channels'

    def __init__(self, input_dim, embedding_dim, branch_cls, branch_kwargs: Dict[str, Any],
                 head: Optional[Dict[str, Any]] = None):
        super().__init__()
        dims = input_dim if isinstance(input_dim, tuple) else (input_dim,)
        pairs = {name: branch_kwargs[name] for name in ('window_size', 'padding_value')
                 if isinstance(branch_kwargs.get(name), tuple)}
        self.branches = nn.ModuleList(
            branch_cls(dim, **{**branch_kwargs, **{name: pair[i] for name, pair in pairs.items()}})
            for i, dim in enumerate(dims))
        self.head = MLP(len(dims) * embedding_dim, embedding_dim, embedding_dim, 1, **(head or {}))

    @property
    def frozen_part(self) -> nn.Module:
        """The part that ``Model(freeze_encoder=True)`` keeps fixed: the frozen part of every branch. The head
        that joins the branches still trains."""
        return nn.ModuleList(getattr(branch, 'frozen_part', branch) for branch in self.branches)

    @property
    def readout(self) -> Optional[nn.Module]:
        """The readout of the head that joins the branches."""
        return self.head.readout

    def forward(self, x) -> torch.Tensor:
        parts = x if isinstance(x, (tuple, list)) else (x,)
        return self.head(torch.cat([branch(part) for branch, part in zip(self.branches, parts)], dim=-1))


# Every built-in encoder by the name that `encoder` takes. `encoder` also takes the names of torchvision
# (torchvision_names). MODEL_SETTINGS reads the settings of these classes and of TorchvisionEncoder.
ENCODERS = {
    'mlp': MLP,
    'cnn': CNN1D,
    'cnn2d': CNN2D,
    'gru': GRU,
    'lstm': LSTM,
    'tcn': TCN,
    'transformer': Transformer,
    'lru': LRUEncoder,
    'deepsets': DeepSets,
}
