# neural_mi/models/embeddings.py

import torch
import torch.nn as nn
import math
import numpy as np
from typing import Any, Dict, FrozenSet, List, Optional, Tuple
from torch.nn.utils import spectral_norm as _spectral_norm

from neural_mi.defaults import default_of
from neural_mi.messages import logger, user_stacklevel
from neural_mi.preprocessing import constant_channels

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
    ``bias=False``, which exists so a padded (zero) slot contributes nothing
    downstream. When ``bias=False`` is requested, both are replaced by
    ``RMSNorm`` without an affine shift: it rescales by the root-mean-square and
    never centres, so zeros survive it.
    """
    if kind is None:
        return None
    if kind not in NORM_LAYERS:
        raise ValueError(f"norm_layer must be one of {', '.join(map(repr, NORM_LAYERS))} or None, got {kind!r}.")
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


def _resolve_activation(name: str) -> type:
    """Look up an activation module class by name.

    Raises a clean ``ValueError`` naming the supported options on a
    genuinely unknown name.
    """
    act_cls = ACTIVATIONS.get(name)
    if act_cls is None:
        raise ValueError(
            f"Unknown activation '{name}'. Supported: {sorted(ACTIVATIONS)}."
        )
    return act_cls


class BaseEmbedding(nn.Module):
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
    ``embedding_model`` class that needs the ``'channels'`` convention sets
    ``input_style = 'channels'`` on itself. This is the only thing that
    determines which convention it receives, instead of an unrelated
    ``embedding_model=`` string having to be set purely as a shape hint.

    Class attribute ``zero_preserving`` declares whether the class can honour
    ``bias=False``. With no additive term anywhere, an all-zero input embeds to
    exactly zero, so a window consisting entirely of padding contributes
    nothing. Architectures carrying an input-independent additive term cannot
    do this: the Transformer adds a positional encoding, and a pretrained
    backbone has biases baked into its weights. Those set
    ``zero_preserving = False``, and ``build_critic`` warns when ``bias=False``
    is asked of them.

    Class attribute ``settings`` declares the ``Model`` settings the class
    reads, each under its own name as a keyword of ``__init__``.
    ``build_critic`` passes a built-in class exactly these, and ``run()`` warns
    about a setting that no network of the call reads (``reads``). A custom
    class receives every ``Model`` setting its ``__init__`` names.

    Four more class attributes say what the library may assume about the class.
    ``image_input`` is true for a class that reads an image ``(N, C, H, W)``.
    ``needs_time_axis`` is true for a class that reads its input as a sequence
    in time, so it needs a processor that cuts windows. ``hidden_dim_list`` is
    true for a class that takes a list in ``hidden_dim``, one width for each
    hidden layer, and false for one that builds every layer at one width, so
    that a list is refused. ``None`` means that the class reads ``hidden_dim``
    itself. ``needs_rectangular_input`` is true for a class that reads its input
    as a rectangle of known axes, so it cannot take a set of pixels cut out of
    an image or an image whose axes it would have to guess.
    """
    input_style: str = 'flattened'
    zero_preserving: bool = True
    settings: FrozenSet[str] = frozenset()
    image_input: bool = False
    needs_time_axis: bool = False
    hidden_dim_list: Optional[bool] = None
    needs_rectangular_input: bool = False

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

class _BaseMLP(BaseEmbedding):
    """Internal base class for MLP-style networks to share weight initialization."""
    def _initialize_weights(self):
        """Initializes the weights of the network using Xavier uniform initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

class MLP(_BaseMLP):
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
    settings = frozenset({'use_spectral_norm', 'dropout', 'norm_layer', 'bias', 'activation', 'linear_path'})
    image_input = True
    hidden_dim_list = True
    # A head (the hybrid critic's, the concat critic's network, a branched encoder's) scores or joins
    # embeddings rather than encoding an input, so it reads every setting but the linear path.
    head_settings = settings - {'linear_path'}

    @classmethod
    def reads(cls, setting: str, n_layers: Optional[int] = None) -> bool:
        """An MLP without a hidden layer is one linear layer. Of its settings it reads ``bias`` only."""
        return setting in cls.settings and (setting == 'bias' or n_layers is None or n_layers > 0)

    def __init__(self, input_dim: int, hidden_dim, embedding_dim: int,
                 n_layers: int, activation: str = default_of('activation'),
                 use_spectral_norm: bool = default_of('use_spectral_norm'),
                 dropout: float = default_of('dropout'),
                 norm_layer: Optional[str] = None, bias: bool = default_of('bias'),
                 linear_path: bool = default_of('linear_path')):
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
        linear_path : bool, optional
            Adds a linear map from the flattened input to the embedding, with
            spectral normalisation, multiplied by one trainable number that
            starts at zero. The map starts closed and opens as training finds a
            use for it. It gives the encoder the linear part of the dependence
            directly, which helps when the information is spread over many weak
            directions. Defaults to True. An MLP without hidden layers is
            linear already and has no path. An MLP that serves as a head rather
            than an encoder (the hybrid critic's, the concat critic's network, a
            branched encoder's, a pretrained backbone's) is built with False.
        """
        super().__init__()
        act_fn = _resolve_activation(activation)
        _wrap = _spectral_norm if use_spectral_norm else (lambda x: x)

        def _make_hidden_block(in_dim: int, out_dim: int) -> list:
            block = [_wrap(nn.Linear(in_dim, out_dim, bias=bias))]
            norm = _make_norm(norm_layer, out_dim, bias)
            if norm is not None:
                block.append(norm)
            block.append(act_fn())
            if dropout > 0.0:
                block.append(nn.Dropout(p=dropout))
            return block

        widths = [input_dim, *(hidden_dim if isinstance(hidden_dim, list) else [hidden_dim] * n_layers)]
        self.network = nn.Sequential(*[m for a, b in zip(widths, widths[1:]) for m in _make_hidden_block(a, b)])
        self.output_layer = nn.Linear(widths[-1], embedding_dim, bias=bias)
        # The linear path: spectral norm bounds the map, and one number that starts at zero opens it, at a
        # rate that does not grow with the number of inputs.
        linear_path = linear_path and len(widths) > 1
        self.path = _spectral_norm(nn.Linear(input_dim, embedding_dim, bias=False)) if linear_path else None
        self.path_scale = nn.Parameter(torch.zeros(1)) if linear_path else None
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flattens the input and passes it through the MLP, adding the linear path when it has one."""
        # Use reshape (not view) so that non-contiguous inputs (e.g. from
        # permute() in transfer-entropy history arrays) are handled correctly.
        flat = x.reshape(x.shape[0], -1)
        out = self.output_layer(self.network(flat))
        return out if self.path is None else out + self.path_scale * self.path(flat)

class CNN1D(BaseEmbedding):
    """A 1D CNN embedding network for sequential data.

    This network runs 1D convolutions along the window, then reads their output
    at every position of the window (``cnn_pooling='flatten'``, the default) or
    averages it over the window (``cnn_pooling='mean'``). Flattening keeps where in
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
    embedding_dim : int
        The dimensionality of the output embedding.
    hidden_dim : int
        The number of feature channels after the CNN layers.
    """
    input_style = 'channels'
    settings = frozenset({'kernel_size', 'cnn_pooling', 'norm_layer', 'bias', 'activation'})
    hidden_dim_list = True
    needs_rectangular_input = True

    def __init__(self, input_dim: int, hidden_dim, embedding_dim: int, n_layers: int,
                 activation: str = default_of('activation'), kernel_size: int = default_of('kernel_size'),
                 bias: bool = default_of('bias'), window_size: Optional[int] = None,
                 cnn_pooling: str = default_of('cnn_pooling'), norm_layer: Optional[str] = None):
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
            The size of the convolutional kernel. Must be an odd number.
        window_size : int, optional
            The window length. ``build_critic`` passes it. Needed by
            ``cnn_pooling='flatten'``.
        cnn_pooling : {'flatten', 'mean'}, optional
            Read the convolutions' output at every position of the window
            (``'flatten'``, the default) or average it over the window
            (``'mean'``).
        norm_layer : {None, 'batch', 'layer'}, optional
            Normalisation over the channels after each convolution and after
            the hidden linear layer of the final layers, before the activation.
            ``None`` (default) adds none.
        """
        super().__init__()
        if cnn_pooling not in ('flatten', 'mean'):
            raise ValueError(f"cnn_pooling={cnn_pooling!r} is not a recognised value. Use 'flatten' or 'mean'.")
        if cnn_pooling == 'flatten' and window_size is None:
            raise ValueError(
                "cnn_pooling='flatten' reads every position of the window and needs window_size, the window "
                "length. Pass it, or cnn_pooling='mean' to average over the window."
            )
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be an odd number for 'same' padding.")

        activation_fn = _resolve_activation(activation)
        ch = hidden_dim if isinstance(hidden_dim, list) else [hidden_dim] * n_layers

        layers = []
        for c_in, c_out in zip([input_dim, *ch[:-1]], ch):
            layers += _normed(
                nn.Conv1d(in_channels=c_in, out_channels=c_out, kernel_size=kernel_size, padding='same', bias=bias),
                _make_channel_norm(norm_layer, c_out, bias), activation_fn())
        self.conv_layers = nn.Sequential(*layers)
        # 'same' padding keeps the window length, so flattening gives ch[-1] * window_size
        # features, one set per position. Averaging collapses any length to ch[-1].
        reduce = [nn.Flatten()] if cnn_pooling == 'flatten' else [nn.AdaptiveAvgPool1d(1), nn.Flatten()]
        self.final_layers = nn.Sequential(
            *reduce,
            *_normed(nn.Linear(ch[-1] * (window_size if cnn_pooling == 'flatten' else 1), ch[-1], bias=bias),
                     _make_norm(norm_layer, ch[-1], bias), activation_fn()),
            nn.Linear(ch[-1], embedding_dim, bias=bias)
        )
        self.embedding_dim = embedding_dim
        self.hidden_dim = ch[-1]
        self._initialize_weights()
        self._initialize_final_layers()

    @property
    def readout(self) -> Optional[nn.Module]:
        """The last of the final layers, which gives the embedding."""
        return self.final_layers[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.final_layers(self.conv_layers(x))

    def _initialize_weights(self):
        for m in self.conv_layers.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def _initialize_final_layers(self):
        for m in self.final_layers.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

def _recurrent_reads(cls, setting: str, n_layers: Optional[int] = None) -> bool:
    """A recurrent network applies dropout between stacked layers only, so one layer has none."""
    return setting in cls.settings and (setting != 'dropout' or n_layers is None or n_layers > 1)


class GRU(BaseEmbedding):
    """A Gated Recurrent Unit (GRU) embedding network for sequential data."""
    input_style = 'channels'
    settings = frozenset({'bidirectional', 'dropout', 'norm_layer', 'bias'})
    needs_time_axis = True
    hidden_dim_list = False
    reads = classmethod(_recurrent_reads)

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, n_layers: int,
                 bidirectional: bool = default_of('bidirectional'), dropout: float = default_of('dropout'), bias: bool = default_of('bias'),
                 norm_layer: Optional[str] = None, **kwargs):
        """
        Parameters
        ----------
        input_dim : int
            The number of input channels.
        hidden_dim : int
            The number of features in the hidden state of the GRU.
        embedding_dim : int
            The dimensionality of the output embedding.
        n_layers : int
            The number of recurrent layers.
        bidirectional : bool, optional
            If True, becomes a bidirectional GRU. Defaults to False.
        dropout : float, optional
            Dropout between stacked layers, which a single layer does not have.
        norm_layer : {None, 'batch', 'layer'}, optional
            Normalisation of the features that the output layer maps to the
            embedding. ``None`` (default) adds none.
        """
        super().__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=n_layers, bias=bias,
                          batch_first=True, bidirectional=bidirectional,
                          dropout=dropout if n_layers > 1 else 0.0)
        
        num_directions = 2 if bidirectional else 1
        self.norm = _norm_or_identity(norm_layer, hidden_dim * num_directions, bias)
        self.output_layer = nn.Linear(hidden_dim * num_directions, embedding_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # GRU expects (batch, seq, features), but our data is (batch, features, seq)
        x = x.permute(0, 2, 1)  # Reshape to (batch_size, sequence_length, input_dim)
        _, h_n = self.gru(x)
        
        # h_n is of shape (num_layers * num_directions, batch, hidden_size)
        # We take the hidden state of the last layer
        if self.gru.bidirectional:
            # Concatenate the final forward and backward hidden states
            last_hidden = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)
        else:
            last_hidden = h_n[-1,:,:]
            
        return self.output_layer(self.norm(last_hidden))

class LSTM(BaseEmbedding):
    """An LSTM (Long Short-Term Memory) embedding network for sequential data."""
    input_style = 'channels'
    settings = frozenset({'bidirectional', 'dropout', 'norm_layer', 'bias'})
    needs_time_axis = True
    hidden_dim_list = False
    reads = classmethod(_recurrent_reads)

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, n_layers: int,
                 bidirectional: bool = default_of('bidirectional'), dropout: float = default_of('dropout'), bias: bool = default_of('bias'),
                 norm_layer: Optional[str] = None, **kwargs):
        """
        Parameters
        ----------
        input_dim : int
            The number of input channels.
        hidden_dim : int
            The number of features in the hidden state of the LSTM.
        embedding_dim : int
            The dimensionality of the output embedding.
        n_layers : int
            The number of recurrent layers.
        bidirectional : bool, optional
            If True, becomes a bidirectional LSTM. Defaults to False.
        dropout : float, optional
            Dropout between stacked layers, which a single layer does not have.
        norm_layer : {None, 'batch', 'layer'}, optional
            Normalisation of the features that the output layer maps to the
            embedding. ``None`` (default) adds none.
        """
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=n_layers, bias=bias,
                            batch_first=True, bidirectional=bidirectional,
                            dropout=dropout if n_layers > 1 else 0.0)
        
        num_directions = 2 if bidirectional else 1
        self.norm = _norm_or_identity(norm_layer, hidden_dim * num_directions, bias)
        self.output_layer = nn.Linear(hidden_dim * num_directions, embedding_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
        
        if self.lstm.bidirectional:
            last_hidden = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)
        else:
            last_hidden = h_n[-1,:,:]
            
        return self.output_layer(self.norm(last_hidden))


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
        u1 = torch.rand(hidden_dim)
        u2 = torch.rand(hidden_dim)
        nu_log = torch.log(-0.5 * torch.log(u1 * (1 - 0.999) + 0.999))
        theta_log = torch.log(u2 * np.pi * 2)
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
    def __init__(self, hidden_dim: int, dropout: float, bias: bool = default_of('bias')):
        super().__init__()
        self.norm = (nn.LayerNorm(hidden_dim) if bias
                     else nn.RMSNorm(hidden_dim, elementwise_affine=False))
        self.lru = LRULayer(hidden_dim)
        self.dropout = LockedDropout(dropout)
        self.out_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim, bias=bias), nn.GELU(),
                                      nn.Linear(hidden_dim, hidden_dim, bias=bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        z = self.lru(z)
        z = self.dropout(z)
        return x + self.out_proj(z)


class LRUEmbedding(BaseEmbedding):
    """A Linear Recurrent Unit (LRU) embedding network for sequential data.

    A state-space alternative to GRU/LSTM: a stack of :class:`LRUBlock`s
    (each a complex-valued diagonal linear recurrence, see :class:`LRULayer`)
    over a linear input/output projection, temporally mean-pooled to a
    fixed-size embedding. Reaches the same InfoNCE ceiling as GRU on
    windowed temporal data in this library's own accuracy benchmarks, at
    comparable parameter count.
    """
    input_style = 'channels'
    settings = frozenset({'dropout', 'norm_layer', 'bias'})
    hidden_dim_list = False

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, n_layers: int = default_of('n_layers'),
                 dropout: float = default_of('dropout'), bias: bool = default_of('bias'),
                 norm_layer: Optional[str] = None, **kwargs):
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
        self.in_proj = nn.Linear(input_dim, hidden_dim, bias=bias)
        self.blocks = nn.ModuleList([LRUBlock(hidden_dim, dropout, bias=bias) for _ in range(n_layers)])
        self.norm = _norm_or_identity(norm_layer, hidden_dim, bias)
        self.out_proj = nn.Linear(hidden_dim, embedding_dim, bias=bias)

    @property
    def readout(self) -> Optional[nn.Module]:
        """The output projection, which gives the embedding."""
        return self.out_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.in_proj(x)
        for block in self.blocks:
            x = block(x)
        x = x.mean(dim=1)
        return self.out_proj(self.norm(x))


class TCN(BaseEmbedding):
    """A Temporal Convolutional Network (TCN) for sequential data."""
    input_style = 'channels'
    settings = frozenset({'kernel_size', 'dropout', 'norm_layer', 'bias', 'activation'})
    hidden_dim_list = True

    # Inner class for a Chomp layer to remove padding
    class Chomp1d(nn.Module):
        def __init__(self, chomp_size):
            super().__init__()
            self.chomp_size = chomp_size

        def forward(self, x):
            return x[:, :, :-self.chomp_size].contiguous()

    # Inner class for a TCN block
    class TemporalBlock(nn.Module):
        def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout, activation_fn,
                     bias=default_of('bias'), norm_layer=None):
            super().__init__()
            self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
            self.chomp1 = TCN.Chomp1d(padding)
            self.norm1 = _make_channel_norm(norm_layer, n_outputs, bias)
            self.act1 = activation_fn()
            self.dropout1 = nn.Dropout(dropout)

            self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
            self.chomp2 = TCN.Chomp1d(padding)
            self.norm2 = _make_channel_norm(norm_layer, n_outputs, bias)
            self.act2 = activation_fn()
            self.dropout2 = nn.Dropout(dropout)

            self.net = nn.Sequential(*[m for m in (self.conv1, self.chomp1, self.norm1, self.act1, self.dropout1,
                                                   self.conv2, self.chomp2, self.norm2, self.act2, self.dropout2)
                                       if m is not None])
            self.downsample = nn.Conv1d(n_inputs, n_outputs, 1, bias=bias) if n_inputs != n_outputs else None
            self.act = activation_fn()

        def forward(self, x):
            out = self.net(x)
            res = x if self.downsample is None else self.downsample(x)
            return self.act(out + res)

    def __init__(self, input_dim: int, hidden_dim, embedding_dim: int, n_layers: int,
                 kernel_size: int = default_of('kernel_size'), dropout: float = default_of('dropout'),
                 bias: bool = default_of('bias'), activation: str = default_of('activation'),
                 norm_layer: Optional[str] = None, **kwargs):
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
        num_channels = hidden_dim if isinstance(hidden_dim, list) else [hidden_dim] * n_layers
        for i in range(len(num_channels)):
            dilation_size = 2 ** i
            in_channels = input_dim if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers.append(TCN.TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                            padding=(kernel_size-1) * dilation_size, dropout=dropout,
                                            activation_fn=_resolve_activation(activation), bias=bias,
                                            norm_layer=norm_layer))
        self.network = nn.Sequential(*layers)
        self.output_layer = nn.Linear(num_channels[-1], embedding_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.network(x)
        # Take the last time step's output for the embedding
        return self.output_layer(out[:, :, -1])

        
class Transformer(BaseEmbedding):
    """A Transformer Encoder model for sequential data."""
    zero_preserving = False   # the positional encoding is an additive, input-independent term
    input_style = 'channels'
    settings = frozenset({'nhead', 'dropout', 'norm_layer', 'bias', 'activation'})
    hidden_dim_list = False

    class PositionalEncoding(nn.Module):
        def __init__(self, d_model, max_len=5000):
            super().__init__()
            position = torch.arange(max_len).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
            pe = torch.zeros(max_len, 1, d_model)
            pe[:, 0, 0::2] = torch.sin(position * div_term)
            pe[:, 0, 1::2] = torch.cos(position * div_term)
            self.register_buffer('pe', pe)
        def forward(self, x):
            seq_len = x.size(0)
            if seq_len > self.pe.size(0):
                raise ValueError(
                    f"Input sequence length ({seq_len}) exceeds the Transformer's "
                    f"max_len ({self.pe.size(0)}). Either reduce window_size or "
                    f"increase max_len in PositionalEncoding."
                )
            return x + self.pe[:seq_len]

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, n_layers: int,
                 nhead: int = default_of('nhead'), dropout: float = default_of('dropout'), bias: bool = default_of('bias'),
                 activation: str = default_of('activation'), norm_layer: Optional[str] = None, **kwargs):
        """
        Parameters
        ----------
        input_dim : int
            The number of input channels.
        hidden_dim : int
            The main model dimension (`d_model`). Must be divisible by nhead.
        embedding_dim : int
            The dimensionality of the output embedding.
        n_layers : int
            The number of stacked Transformer encoder layers.
        nhead : int, optional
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
        if hidden_dim % nhead != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by nhead ({nhead}).")
        
        self.model_dim = hidden_dim
        self.pos_encoder = Transformer.PositionalEncoding(hidden_dim)
        self.input_proj = nn.Linear(input_dim, hidden_dim, bias=bias)
        encoder_layers = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dropout=dropout,
                                                    activation=_resolve_activation(activation)(),
                                                    batch_first=True, bias=bias)
        # The nested-tensor fast path needs biased attention and a ReLU or GELU
        # feed-forward block. Without them torch warns on every construction, so
        # the path is enabled only with both.
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers, num_layers=n_layers, enable_nested_tensor=bias and activation in ('relu', 'gelu'))
        self.norm = _norm_or_identity(norm_layer, hidden_dim, bias)
        self.output_layer = nn.Linear(hidden_dim, embedding_dim, bias=bias)
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1) # (batch, seq, features)
        x = self.input_proj(x) * math.sqrt(self.model_dim)
        x = self.pos_encoder(x.permute(1, 0, 2)).permute(1, 0, 2) # Apply positional encoding
        output = self.transformer_encoder(x)
        # Use the output of the first token '[CLS]'-style for the embedding
        return self.output_layer(self.norm(output[:, 0, :]))

    def _initialize_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)


class DeepSets(BaseEmbedding):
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
    bias : bool, optional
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
    no_spike_value : float, optional
        The padding sentinel to mask out, matching the value the spike
        processor used. Defaults to 0.0.
    """
    input_style = 'channels'
    settings = frozenset({'norm_layer', 'bias', 'activation'})

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int,
                 n_layers: int = default_of('n_layers'), bias: bool = default_of('bias'),
                 no_spike_value: float = 0.0, activation: str = default_of('activation'),
                 norm_layer: Optional[str] = None, **kwargs):
        super().__init__()
        self.no_spike_value = float(no_spike_value)
        if isinstance(hidden_dim, (list, tuple)):
            raise ValueError(
                f"DeepSets takes one hidden width, and hidden_dim is the list {list(hidden_dim)}. Pass an int."
            )
        width = hidden_dim
        act = _resolve_activation(activation)
        phi = [nn.Linear(1, width, bias=bias), act()]
        for _ in range(max(0, n_layers - 1)):
            phi += [nn.Linear(width, width, bias=bias), act()]
        self.phi = nn.Sequential(*phi)
        # A norm reads the hidden layer of rho, the summed set. In phi, batch statistics would include the
        # empty slots that the mask removes afterwards.
        self.rho = nn.Sequential(
            *_normed(nn.Linear(width * input_dim, width, bias=bias), _make_norm(norm_layer, width, bias), act()),
            nn.Linear(width, embedding_dim, bias=bias))

    @property
    def readout(self) -> Optional[nn.Module]:
        """The last layer of ``rho``, which gives the embedding."""
        return self.rho[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_neurons, max_slots)
        mask = (x != self.no_spike_value).to(x.dtype).unsqueeze(-1)
        h = self.phi(x.unsqueeze(-1))          # (batch, neurons, slots, width)
        h = (h * mask).sum(dim=2)              # masked sum over slots
        return self.rho(h.flatten(1))


class CNN2D(BaseEmbedding):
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
    embedding_dim : int
    hidden_dim : int
    """
    input_style = 'channels'
    settings = frozenset({'kernel_size', 'norm_layer', 'bias', 'activation'})
    image_input = True
    hidden_dim_list = True
    needs_rectangular_input = True

    def __init__(self, input_dim: int, hidden_dim, embedding_dim: int, n_layers: int,
                 activation: str = default_of('activation'), kernel_size: int = default_of('kernel_size'),
                 bias: bool = default_of('bias'), norm_layer: Optional[str] = None, **kwargs):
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
            Convolutional kernel size; must be odd for symmetric same-padding.
            Defaults to 3.
        norm_layer : {None, 'batch', 'layer'}, optional
            Normalisation over the channels after each convolution and after
            the hidden linear layer of the final layers, before the activation.
            ``None`` (default) adds none.
        """
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be an odd number for 'same' padding.")
        padding = kernel_size // 2
        activation_fn = _resolve_activation(activation)
        ch = hidden_dim if isinstance(hidden_dim, list) else [hidden_dim] * n_layers

        layers = []
        for c_in, c_out in zip([input_dim, *ch[:-1]], ch):
            layers += _normed(nn.Conv2d(c_in, c_out, kernel_size=kernel_size, padding=padding, bias=bias),
                              _make_channel_norm(norm_layer, c_out, bias), activation_fn())
        self.conv_layers = nn.Sequential(*layers)
        # AdaptiveAvgPool2d(1) collapses any (H, W) → (1, 1), giving a fixed-size
        # representation that is fully picklable at construction time.
        self.final_layers = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            *_normed(nn.Linear(ch[-1], ch[-1], bias=bias), _make_norm(norm_layer, ch[-1], bias), activation_fn()),
            nn.Linear(ch[-1], embedding_dim, bias=bias),
        )
        self.embedding_dim = embedding_dim
        self.hidden_dim = ch[-1]
        self._initialize_weights()
        self._initialize_final_layers()

    @property
    def readout(self) -> Optional[nn.Module]:
        """The last of the final layers, which gives the embedding."""
        return self.final_layers[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passes (N, C, H, W) input through conv blocks then the projection head."""
        return self.final_layers(self.conv_layers(x))

    def _initialize_weights(self):
        for m in self.conv_layers.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _initialize_final_layers(self):
        for m in self.final_layers.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


class PretrainedBackboneEmbedding(BaseEmbedding):
    """Image embedding using a frozen pretrained torchvision backbone + trainable MLP head.

    Input shape: ``(N, C, H, W)``: image batch, identical to the input expected
    by ``CNN2D`` and ``cnn2d`` mode.

    **Inductive bias:** A pretrained CNN backbone (e.g. ResNet, VGG, EfficientNet)
    from ``torchvision.models`` encodes powerful visual representations learned from
    large image datasets.  The backbone is used as a fixed feature extractor (all
    weights frozen), and a small trainable MLP head maps the backbone's feature
    vector to the embedding dimension.  This dramatically reduces the number of
    samples needed to estimate MI because the backbone already encodes the
    perceptually relevant structure.

    The backbone's original classification head is stripped; only the convolutional
    / feature-extraction layers are retained.  A global adaptive average pool is
    applied to collapse the spatial dimensions, producing a fixed-size feature
    vector regardless of the input image size.

    The trainable MLP head uses the same ``hidden_dim``, ``embedding_dim``, and
    ``n_layers`` parameters as the standard MLP embedding, so all existing
    hyperparameter sweeps work unchanged.

    Parameters
    ----------
    input_dim : int
        Number of input channels (used to verify compatibility; must match the
        backbone's expected input channels, typically 3 for RGB).
    hidden_dim : int
        Hidden size of the trainable MLP head.
    embedding_dim : int
        Dimensionality of the output embedding.
    n_layers : int
        Number of hidden layers in the MLP head.
    pytorch_predefined : str, optional
        Name of a ``torchvision.models`` model (e.g. ``'resnet18'``, ``'vgg16'``,
        ``'efficientnet_b0'``). Case-insensitive. Defaults to ``'resnet18'``.
    pretrained : bool, optional
        If True, load ImageNet-pretrained weights. Defaults to False.
    use_spectral_norm, dropout, norm_layer, bias
        The trainable head's, as :class:`MLP` takes them.

    Notes
    -----
    Requires ``torchvision``. Install with ``pip install torchvision`` if not
    already available.

    The backbone is always frozen (``requires_grad=False``) regardless of the
    ``pretrained`` flag.  Only the MLP head is trainable.
    """
    zero_preserving = False   # a frozen pretrained backbone has biases baked into its weights
    input_style = 'channels'
    settings = frozenset({'pytorch_predefined', 'pretrained', 'use_spectral_norm', 'dropout', 'norm_layer', 'bias',
                          'activation'})
    image_input = True

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, n_layers: int,
                 pytorch_predefined: Optional[str] = None,
                 pretrained: bool = default_of('pretrained'), use_spectral_norm: bool = default_of('use_spectral_norm'), dropout: float = default_of('dropout'),
                 norm_layer: Optional[str] = None, bias: bool = default_of('bias'),
                 activation: str = default_of('activation'), **kwargs):
        super().__init__()
        try:
            import torchvision.models as _tv_models
        except ImportError as exc:
            raise ImportError(
                "PretrainedBackboneEmbedding requires torchvision. "
                "Install it with:  pip install torchvision"
            ) from exc

        model_name = (pytorch_predefined or 'resnet18').lower()

        # --- Load backbone from torchvision ---
        weights_arg = 'DEFAULT' if pretrained else None
        backbone_full = _tv_models.get_model(model_name, weights=weights_arg)

        # --- Strip classification head, keep feature extractor ---
        # torchvision models expose a consistent .features or children() hierarchy.
        # We use AdaptiveAvgPool2d to make the backbone input-size agnostic.
        if hasattr(backbone_full, 'features'):
            # VGG, AlexNet, EfficientNet, etc.
            self.backbone = backbone_full.features
        else:
            # ResNet, DenseNet, etc.: drop the final (fc / classifier) layer
            children = list(backbone_full.children())
            # The last child is typically the linear classification head
            self.backbone = nn.Sequential(*children[:-1])

        # Global pool to collapse (H, W) → (1, 1), then flatten
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        # --- Detect backbone's expected input channel count from its first Conv2d ---
        _backbone_in_ch = 3  # sensible default for all standard ImageNet models
        for _m in self.backbone.modules():
            if isinstance(_m, nn.Conv2d):
                _backbone_in_ch = _m.in_channels
                break

        # --- Channel adapter: trainable 1×1 conv when input_dim != backbone_in_ch ---
        if input_dim != _backbone_in_ch:
            logger.info(
                f"PretrainedBackboneEmbedding: input has {input_dim} channel(s) but "
                f"backbone '{pytorch_predefined}' expects {_backbone_in_ch}. "
                f"Adding a trainable 1×1 conv channel adapter."
            )
            self._channel_adapt: Optional[nn.Module] = nn.Conv2d(
                input_dim, _backbone_in_ch, kernel_size=1, bias=False
            )
        else:
            self._channel_adapt = None

        # --- Detect expected input spatial size via a dummy forward at standard resolution ---
        _probe_size = 224
        self.backbone.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, _backbone_in_ch, _probe_size, _probe_size)
            feat = self.global_pool(self.backbone(dummy))
            backbone_out_dim = feat.shape[1]

        # --- Spatial mismatch handling ---
        # Store the expected spatial size; actual upsample layer created lazily on first forward.
        self._expected_spatial = _probe_size
        self._pretrained = pretrained
        self._upsample: Optional[nn.Module] = None  # set on first forward if needed

        # Freeze all backbone parameters
        for param in self.backbone.parameters():
            param.requires_grad = False

        # --- Trainable MLP head, built with the call's MLP settings ---
        self.head = MLP(backbone_out_dim, hidden_dim, embedding_dim, n_layers, linear_path=False,
                        use_spectral_norm=use_spectral_norm, dropout=dropout, norm_layer=norm_layer, bias=bias,
                        activation=activation)

    @property
    def readout(self) -> Optional[nn.Module]:
        """The readout of the MLP head on the frozen backbone."""
        return self.head.readout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract frozen backbone features then project via the trainable head.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(N, C, H, W)``.

        Returns
        -------
        torch.Tensor
            Shape ``(N, embedding_dim)``.
        """
        # Channel adapter: map input channels to backbone's expected channel count
        if self._channel_adapt is not None:
            x = self._channel_adapt(x)

        # Lazy upsample: detect spatial size on first forward and add bilinear resize if needed.
        # Created here instead of in __init__ because the required size isn't known
        # until the first real input arrives. This module is never moved by an
        # earlier `.to(device)` call on the parent -- it only works because
        # nn.Upsample is parameter-free (no weights to be on the wrong device);
        # a lazily-created submodule with actual parameters would need an
        # explicit `.to(x.device)` here.
        H, W = x.shape[-2], x.shape[-1]
        if self._upsample is None and (H != self._expected_spatial or W != self._expected_spatial):
            import warnings as _warnings
            _warnings.warn(
                f"PretrainedBackboneEmbedding: input spatial size ({H}×{W}) does not match "
                f"the expected size ({self._expected_spatial}×{self._expected_spatial}). "
                f"Adding a bilinear upsample layer. This may reduce the quality of pretrained "
                f"features at very small input sizes but is generally acceptable.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
            self._upsample = nn.Upsample(
                size=(self._expected_spatial, self._expected_spatial),
                mode='bilinear',
                align_corners=False,
            )
        if self._upsample is not None:
            x = self._upsample(x)
        # No torch.no_grad() here: the backbone params are already frozen via
        # requires_grad=False, and no_grad would additionally sever the
        # gradient path back through self._channel_adapt.
        feat = self.global_pool(self.backbone(x))  # (N, backbone_out_dim)
        return self.head(feat)

    def train(self, mode: bool = True):
        """Set training mode, but keep the frozen backbone in eval() always.

        A frozen pretrained backbone with BatchNorm must stay in eval mode so
        its running stats and normalization are fixed; otherwise the
        trainer's ``.train()`` call would put BN into batch-statistic mode
        and corrupt the "frozen features" guarantee.
        """
        super().train(mode)
        self.backbone.eval()
        return self


class ChannelScaling(nn.Module):
    """Removes the units and the offset of its input by statistics of the training rows, one scale per unit.

    ``mode`` is how, as the stream behind the input asks (:data:`neural_mi.data.processors.SCALING_OF_KIND`):

    - ``'channel'`` centres each channel and divides it by its own standard deviation, for a stream whose
      channels can each be a different quantity.
    - ``'counts'`` centres each channel and divides every channel by one spread, that of the whole stream,
      for spike counts, whose channels share a unit.
    - ``'times'`` divides every value by one root mean square, that of the whole stream, for spike times.

    ``centre=False`` turns the centring off, for an encoder without biases, which could not add an offset
    back. ``empty`` is a value that marks an empty slot, such as the padding of spike times. It takes no part
    in the statistics and comes out where it went in. A centred value could land on it, so an input with one
    is never centred.

    The statistics are buffers, so they are saved with the network and applied
    wherever it is used again. They start as the identity and :meth:`fit` sets
    them, in double precision. A channel that does not vary keeps a scale of 1,
    judged against the channel that varies most, as the data check judges it
    (:func:`neural_mi.preprocessing.constant_channels`), so data in any unit is
    scaled. ``Model(input_scaling='auto')`` puts one in front of an encoder's input
    (:class:`InputScaling`), or of each side of the concat critic.
    """

    def __init__(self, n_channels: int, mode: str = 'channel', centre: bool = True,
                 empty: Optional[float] = None):
        super().__init__()
        self.mode, self.empty = mode, empty
        self.centre = centre and mode != 'times' and empty is None
        self.register_buffer('shift', torch.zeros(n_channels))
        self.register_buffer('scale', torch.ones(n_channels))

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> None:
        """Set the statistics from the rows ``x``, shaped ``(n, n_channels, ...)``."""
        x = x.double()
        dims = [d for d in range(x.ndim) if d != 1]
        real = (x != self.empty) if self.empty is not None else torch.ones_like(x, dtype=torch.bool)
        count = real.sum(dim=dims).clamp_min(1)
        shift = ((x * real).sum(dim=dims) / count if self.centre
                 else torch.zeros(x.shape[1], dtype=x.dtype, device=x.device))
        view = (1, -1) + (1,) * (x.ndim - 2)
        square = ((x - shift.view(view)) ** 2) * real
        if self.mode == 'channel':
            spread = (square.sum(dim=dims) / (count - 1).clamp_min(1)).sqrt()
            constant = torch.as_tensor(constant_channels(spread.cpu().numpy()), device=spread.device)
            scale = torch.where(constant, torch.ones_like(spread), spread)
        else:
            one = float((square.sum() / real.sum().clamp_min(1)).sqrt())
            scale = torch.full((x.shape[1],), one if one > 0 else 1.0, dtype=x.dtype, device=x.device)
        self.shift.copy_(shift)
        self.scale.copy_(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        view = (1, -1) + (1,) * (x.ndim - 2)
        out = (x - self.shift.view(view)) / self.scale.view(view)
        return out if self.empty is None else torch.where(x == self.empty, x, out)


class InputScaling(nn.Module):
    """An encoder whose input passes through :class:`ChannelScaling` first, one per part of a paired input.

    ``modes`` says how each part is scaled (:class:`ChannelScaling`), one mode per part, ``None`` for a part
    left as it is, as a categorical stream is. ``centre=False`` is for an encoder without biases and applies
    to every part. ``empty`` is the padding value of spike times and applies to the parts scaled as spike
    times.
    """

    def __init__(self, encoder: nn.Module, n_channels, modes, centre: bool = True, empty: Optional[float] = None):
        super().__init__()
        self.encoder = encoder
        channels = n_channels if isinstance(n_channels, tuple) else (n_channels,)
        self.scalers = nn.ModuleList(
            ChannelScaling(c, mode, centre=centre, empty=empty if mode == 'times' else None) if mode
            else nn.Identity() for c, mode in zip(channels, tuple(modes)))

    def fit(self, x) -> None:
        for scaler, part in zip(self.scalers, x if isinstance(x, (tuple, list)) else (x,)):
            if isinstance(scaler, ChannelScaling):
                scaler.fit(part)

    @property
    def readout(self) -> Optional[nn.Module]:
        """The readout of the encoder behind the scaling."""
        return getattr(self.encoder, 'readout', None)

    def forward(self, x):
        if isinstance(x, (tuple, list)):
            return self.encoder(tuple(scaler(part) for scaler, part in zip(self.scalers, x)))
        return self.encoder(self.scalers[0](x))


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

    def __init__(self, base_encoder: nn.Module, embedding_dim: int, bias: bool = default_of('bias')):
        super().__init__()
        self.base_encoder = base_encoder
        self.mu_head = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.log_var_head = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        # Xavier uniform + zero-bias for both projection heads
        for head in (self.mu_head, self.log_var_head):
            nn.init.xavier_uniform_(head.weight)
            if head.bias is not None:
                nn.init.zeros_(head.bias)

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


class BranchedEmbedding(BaseEmbedding):
    """The X encoder of every term of a difference quantity: each part of X on a branch of its own, and one MLP
    head over the branches' embeddings.

    A difference such as conditional MI, transfer entropy or interaction information subtracts a term that sees
    the conditioning set ``C`` alone from a joint term that sees ``C`` beside the rest of X, ``A``. The joint
    term's encoder has a branch for ``A`` and one for ``C``; the other term's has the branch for ``C``. Both end
    in the same head, so the path ``C`` takes is the same network in both terms, the conditioning term's being
    the joint term's with ``A``'s branch removed. Both terms then learn their shared part the same way, and the
    errors they make on it largely cancel in the difference (``THEORY.md``, amplification). ``build_critic``
    builds it for every term of a difference, with the call's X encoder (the built-in ``embedding_model`` or
    ``custom_embedding_cls``) as ``branch_cls``.

    A joint X arrives as the pair ``(a, c)``, each part at its own window length and channel count.

    Parameters
    ----------
    input_dim : int or tuple of (int, int)
        The input size of each part, ``(dim_a, dim_c)`` for a joint X, in ``branch_cls``'s own convention.
    hidden_dim, embedding_dim, n_layers
        Passed to every branch.
    branch_cls : type
        The encoder class of every branch.
    window_size : int or tuple of (int, int), optional
        The parts' window lengths, for a ``branch_cls`` that takes ``window_size``.
    head : dict, optional
        The head's :class:`MLP` settings (``use_spectral_norm``, ``dropout``,
        ``norm_layer``, ``bias``), whatever the branches' class.
    **branch_kwargs
        Passed to every branch.
    """
    input_style = 'channels'

    def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers, branch_cls,
                 window_size=None, head: Optional[Dict[str, Any]] = None, **branch_kwargs):
        super().__init__()
        dims = input_dim if isinstance(input_dim, tuple) else (input_dim,)
        windows = window_size if isinstance(window_size, tuple) else (window_size,) * len(dims)
        self.branches = nn.ModuleList(
            branch_cls(dim, hidden_dim, embedding_dim, n_layers,
                       **(branch_kwargs if window is None else dict(branch_kwargs, window_size=window)))
            for dim, window in zip(dims, windows))
        self.head = MLP(len(dims) * embedding_dim, embedding_dim, embedding_dim, 1, **(head or {}))

    @property
    def readout(self) -> Optional[nn.Module]:
        """The readout of the head that joins the branches."""
        return self.head.readout

    def forward(self, x) -> torch.Tensor:
        parts = x if isinstance(x, (tuple, list)) else (x,)
        return self.head(torch.cat([branch(part) for branch, part in zip(self.branches, parts)], dim=-1))


# Every built-in encoder by the name that `embedding_model` takes. The allowed values of `embedding_model`
# and MODEL_SETTINGS follow from this table.
ENCODERS = {
    'mlp': MLP,
    'cnn': CNN1D,
    'cnn2d': CNN2D,
    'gru': GRU,
    'lstm': LSTM,
    'tcn': TCN,
    'transformer': Transformer,
    'pretrained_backbone': PretrainedBackboneEmbedding,
    'lru': LRUEmbedding,
    'deepsets': DeepSets,
}
