# neural_mi/models/critics.py
"""Defines the critic models for neural mutual information estimation.

This module contains various critic architectures used to compute a score
function `f(x, y)`, the core of many lower-bound estimators of
mutual information. The critics are designed to be flexible and can be
combined with different embedding models.
"""
import copy
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn

from neural_mi.defaults import default_of
from neural_mi.models.embeddings import ChannelScaling, InputScaling


def batch_size_of(x) -> int:
    """Batch size of x, whether x is a plain tensor or a tuple/list of
    tensors sharing a leading (sample) dimension, BranchedEncoder's
    paired ``(a_batch, c_batch)`` input, in particular."""
    return (x[0] if isinstance(x, (tuple, list)) else x).shape[0]


def _device_of(x) -> torch.device:
    return (x[0] if isinstance(x, (tuple, list)) else x).device


def _flat(x) -> torch.Tensor:
    """x as one ``(batch, features)`` matrix. A pair X (the joint term of a
    difference) is flattened part by part and the parts are joined."""
    if isinstance(x, (tuple, list)):
        return torch.cat([part.reshape(part.shape[0], -1) for part in x], dim=1)
    return x.reshape(x.shape[0], -1)


# The most values one block of pair activations may hold: rows of the score
# matrix times N pairs times the head's hidden width. A training batch of a few
# hundred samples fits in one block and a large evaluation set in a few dozen.
_PAIR_BLOCK_ELEMENTS = 2 ** 24


def _is_plain_mlp(net) -> bool:
    """An MLP whose first module is a linear layer applied to the whole input."""
    network = getattr(net, 'network', None)
    return (isinstance(network, nn.Sequential) and len(network) > 0
            and isinstance(network[0], nn.Linear) and hasattr(net, 'output_layer'))


def _score_pairs(mlp: nn.Module, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``mlp([a_i, b_j])`` for every pair, as an ``(len(a), len(b))`` matrix.

    The first layer is affine, so its value on a pair is the layer applied to
    ``[a_i, 0]`` plus the layer applied to ``[0, b_j]`` minus one bias. Both
    sides pass through that layer once and together, which also runs a
    spectral norm's power iteration once per call. The rest of the network runs
    on the pair sums in blocks of at most ``_PAIR_BLOCK_ELEMENTS`` values. A
    linear path (:class:`~neural_mi.models.embeddings.MLP`) has no bias, so its
    value on a pair is the sum of its values on the two sides.
    """
    first, rest = mlp.network[0], mlp.network[1:]
    n_a, n_b = a.shape[0], b.shape[0]
    both = torch.cat([torch.cat([a, a.new_zeros(n_a, b.shape[1])], dim=1),
                      torch.cat([b.new_zeros(n_b, a.shape[1]), b], dim=1)], dim=0)
    hidden = first(both)
    h_a, h_b = hidden[:n_a], hidden[n_a:]
    if first.bias is not None:
        h_b = h_b - first.bias
    path = getattr(mlp, 'path', None)
    if path is not None:
        linear = mlp.path_scale * path(both)
        l_a, l_b = linear[:n_a], linear[n_a:]
    width = hidden.shape[1]
    rows = max(1, _PAIR_BLOCK_ELEMENTS // max(1, n_b * width))
    blocks = []
    for start in range(0, n_a, rows):
        pre = h_a[start:start + rows].unsqueeze(1) + h_b.unsqueeze(0)
        out = mlp.output_layer(rest(pre.reshape(-1, width)))
        if path is not None:
            out = out + (l_a[start:start + rows].unsqueeze(1) + l_b.unsqueeze(0)).reshape(out.shape)
        blocks.append(out.view(-1, n_b))
    return torch.cat(blocks, dim=0)


def _score_pairs_in_chunks(net: nn.Module, a: torch.Tensor, b: torch.Tensor, chunk_rows: int,
                           with_kl: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """``net([a_i, b_j])`` for every pair, as an ``(n, n)`` matrix, scored ``chunk_rows`` rows of ``a`` at a time, so
    that the tensor of all the pairs is never built at once. With ``with_kl`` a network that also returns the KL
    term of a chunk, the mean over its pairs, gives the mean of that term over all the pairs. The variational
    network of a concat critic is such a network. The KL term is 0 otherwise."""
    n = a.shape[0]
    scores = torch.zeros(n, n, device=b.device)
    total_kl = torch.tensor(0.0, device=b.device)
    n_kl_chunks = 0
    b_rows = b.unsqueeze(0)  # (1, N, d), shared view, no copy
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        n_rows = end - start
        pairs = torch.cat([a[start:end].unsqueeze(1).expand(-1, n, -1), b_rows.expand(n_rows, -1, -1)],
                          dim=2).reshape(n_rows * n, -1)
        out = net(pairs)
        if isinstance(out, tuple):
            out, kl = out
            if with_kl and not isinstance(kl, float):
                # The KL term of a chunk is the mean over its pairs. Weighting it by their number gives the sum, as
                # _compute_embeddings_chunked accumulates it.
                total_kl = total_kl + kl * (n_rows * n)
                n_kl_chunks += 1
        scores[start:end] = out.squeeze(-1).view(n_rows, n)
    kl = total_kl / (n * n) if with_kl and n_kl_chunks > 0 else torch.tensor(0.0, device=b.device)
    return scores, kl


def _slice_batch(x, start: int, end: int):
    """Slice the leading (batch) dimension of x, whether x is a plain
    tensor or a tuple/list of tensors sharing that dimension."""
    if isinstance(x, (tuple, list)):
        return tuple(t[start:end] for t in x)
    return x[start:end]


# When a critic of the caller gives an embedding of each side, as the refusals of a call and of extract_embeddings()
# say it.
OWN_EMBEDDINGS = ("A critic of Model(custom_critic=...) gives embeddings when it defines get_embeddings(x, y) "
                  "returning (z_x, z_y). It also does when it is a subclass of BaseCritic whose encoders, self.encoder "
                  "and self.encoder_y, read the rows as they are and return one vector for each row.")


def _gives_embeddings(critic: nn.Module) -> bool:
    """Whether a custom critic gives its embeddings: through a ``get_embeddings`` of its own, or through the one of
    :class:`BaseCritic`, which needs an encoder per side."""
    own = getattr(type(critic), 'get_embeddings', None)
    return _has_encoders(critic) if own is BaseCritic.get_embeddings else own is not None


def _has_encoders(critic: nn.Module) -> bool:
    """Whether a critic has an encoder per side, ``encoder`` and ``encoder_y``."""
    return all(callable(getattr(critic, name, None)) for name in ('encoder', 'encoder_y'))


def try_inherited_embeddings(critic: nn.Module, x, y) -> Optional[str]:
    """Try the ``get_embeddings`` that a custom critic has from :class:`BaseCritic` on the rows ``x`` and ``y``. The
    method gives the rows to ``encoder`` and ``encoder_y`` as they are. The encoders of a critic whose ``forward``
    prepares the rows first can stop on them. Those of a critic whose ``forward`` works on their output can return
    something else than one vector for each row. Such a critic gives no embeddings, and the critic records it for
    :func:`embeds_each_side`. Returns the reason as a sentence, or None."""
    if (getattr(type(critic), 'embeds_each_side', None) is not None or not _has_encoders(critic)
            or getattr(type(critic), 'get_embeddings', None) is not BaseCritic.get_embeddings):
        return None
    try:
        shapes = [tuple(z.shape) for z in _embeddings_before_training(critic, x, y)]
    except Exception as error:
        critic.embeds_each_side = False
        return f"The encoders of this critic stop on the rows with {type(error).__name__}: {error}."
    wrong = next((shape for shape in shapes if len(shape) != 2), None)
    if wrong is None:
        return None
    critic.embeds_each_side = False
    return (f"An encoder of this critic returns an array of the shape {wrong} for {batch_size_of(x)} rows. That is not "
            f"one vector for each row.")


def embeds_each_side(critic) -> bool:
    """Whether a critic gives an embedding of each side: the one fact that the settings, decoders and
    embedding outputs needing an encoder per side are checked against.

    ``critic`` is a ``critic`` name or a built critic. The library's critics
    declare it: the separable and hybrid critics embed each side with an encoder
    of its own, and the concat critic scores the pair without embedding either
    side. A custom critic gives its embeddings through a ``get_embeddings``
    of its own or through an encoder per side that reads the rows as they are
    (:func:`try_inherited_embeddings`), or gives none.
    """
    if isinstance(critic, str):
        return CRITICS[critic].embeds_each_side
    declared = getattr(critic, 'embeds_each_side', None)
    return declared if declared is not None else _gives_embeddings(critic)


def side_embedding_sizes(critic: nn.Module, x, y) -> Tuple[int, int]:
    """The size of the embedding that a critic gives of each side. A decoder rebuilds the side from it. A call with
    ``use_decoder=True`` refuses a critic that gives none (:func:`embeds_each_side`).

    The sizes are read on the rows ``x`` and ``y`` (:func:`_embeddings_before_training`).
    """
    z_x, z_y = _embeddings_before_training(critic, x, y)
    return int(z_x.shape[-1]), int(z_y.shape[-1])


def _embeddings_before_training(critic: nn.Module, x, y) -> Tuple[torch.Tensor, torch.Tensor]:
    """The embeddings that a critic gives of the rows ``x`` and ``y``, in eval mode, without gradients and on a forked
    random stream. A layer of torch that has no weights yet, such as ``LazyLinear``, draws them at its first call, so a
    copy of a critic with such a layer is asked. Asking therefore changes nothing in the training that follows."""
    asked = copy.deepcopy(critic) if any(nn.parameter.is_lazy(p) for p in critic.parameters()) else critic
    was_training = asked.training
    asked.eval()
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            return asked.get_embeddings(x, y)
    finally:
        asked.train(was_training)


def _trained_weight(layer: Optional[nn.Module]) -> Optional[torch.Tensor]:
    """The weight of a linear layer that trains, behind a spectral norm when it has one. None for a layer of another
    kind and for one whose weight does not exist yet or is computed from several parameters. The rows of such a layer
    cannot be set to zero."""
    if not isinstance(layer, nn.Linear) or any(nn.parameter.is_lazy(p) for p in layer.parameters()):
        return None
    if hasattr(layer, 'parametrizations') and hasattr(layer.parametrizations, 'weight'):
        return getattr(layer.parametrizations.weight, 'original', None)
    weight = getattr(layer, 'weight_orig', layer.weight)
    return weight if isinstance(weight, nn.Parameter) else None


def _zero_rows(layer: nn.Module, rows: slice) -> None:
    """Set ``rows`` of a linear layer's weight and bias to zero, through a spectral norm when it has one."""
    weight = _trained_weight(layer)
    with torch.no_grad():
        weight[rows] = 0.0
        if getattr(layer, 'bias', None) is not None:
            layer.bias[rows] = 0.0


def _start_head_at_zero(head: nn.Module) -> None:
    """Start a network that scores pairs at zero: its last layer, all of it, which still receives a gradient
    from the layer below."""
    readout = getattr(head, 'readout', None)
    if readout is not None:
        _zero_rows(readout, slice(None))


class BaseCritic(nn.Module):
    """Abstract base class for critic models.

    All critic models should inherit from this class. The main role of a critic
    is to produce a score matrix indicating the relationship between pairs of
    samples from two variables, X and Y.
    """
    def __init__(self, max_rows_at_once: int = default_of('max_rows_at_once'),
                 use_variational: bool = default_of('use_variational')):
        """Store what every critic reads: the most rows that one of its networks reads at once in evaluation
        (``max_rows_at_once``) and whether its embeddings are variational (``use_variational``). A row is a sample for
        an encoder and a pair for a network that scores pairs."""
        super().__init__()
        self.max_rows_at_once = max_rows_at_once
        self.use_variational = use_variational

    def _set_encoders(self, encoder: nn.Module, encoder_y: Optional[nn.Module]) -> None:
        """The encoder of each side. Y shares the encoder of X when it has none of its own."""
        self.encoder = encoder
        self.encoder_y = encoder_y or encoder

    def start_at_zero(self) -> None:
        """Start every score at exactly zero (``Model(use_zero_start=True)``). A score that starts at zero gives the
        training no spread of first scores to inherit, so the start does not depend on the data's dimension. Each
        library critic does it in the way its scores allow, and a critic without a way keeps its start. Under
        ``Model(use_variational=True)`` the training draws around the mean that a network gives
        (:class:`~neural_mi.models.embeddings.VariationalWrapper`), so the scores of the separable and the concat
        critic are zero in evaluation only. The hybrid critic keeps its start then."""

    def _get_embeddings_and_kl(self, x_out: Any, y_out: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Helper to unpack embeddings and KL loss from variational models."""
        kl_loss_x = torch.tensor(0.0, device=x_out[0].device if isinstance(x_out, tuple) else x_out.device)
        kl_loss_y = torch.tensor(0.0, device=y_out[0].device if isinstance(y_out, tuple) else y_out.device)

        if isinstance(x_out, tuple):
            x_embedded, kl_loss_x = x_out
        else:
            x_embedded = x_out

        if isinstance(y_out, tuple):
            y_embedded, kl_loss_y = y_out
        else:
            y_embedded = y_out
            
        total_kl_loss = kl_loss_x + kl_loss_y
        return x_embedded, y_embedded, total_kl_loss

    def _compute_embeddings_chunked(self, x, y, net_x, net_y, max_rows_at_once, use_variational):
        """Computes embeddings efficiently, accumulating KL from the variational wrappers.

        In evaluation an encoder embeds at most ``max_rows_at_once`` rows at once, which bounds the memory of an
        evaluation of many rows. In training it embeds the whole batch at once. Chunks would split the statistics
        of a batch-norm layer, and autograd would keep the activations of every chunk for the backward pass, so
        chunks save no memory there.

        ``VariationalWrapper.forward`` already returns a per-sample-mean KL (raw KL
        summed over the embedding dimensions and batch, then divided by batch size).
        We accumulate those per-sample means across chunks and average them, no
        additional division by the full batch size is applied, as that would
        double-count the normalization already performed inside the wrapper.
        """
        batch_size = batch_size_of(x)
        n_chunks = 0

        # One pass in training and for few rows. The wrapper already gives per-sample mean KL.
        if self.training or batch_size <= max_rows_at_once:
            x_out = net_x(x)
            y_out = net_y(y)
            x_embedded, y_embedded, total_kl = self._get_embeddings_and_kl(x_out, y_out)
            return x_embedded, y_embedded, total_kl

        # Chunked processing to prevent OOM
        x_embeds, y_embeds = [], []
        total_kl_acc = torch.tensor(0.0, device=_device_of(x))

        for i in range(0, batch_size, max_rows_at_once):
            end_idx = min(i + max_rows_at_once, batch_size)
            chunk_size = end_idx - i

            x_out = net_x(_slice_batch(x, i, end_idx))
            y_out = net_y(_slice_batch(y, i, end_idx))

            x_emb, y_emb, kl = self._get_embeddings_and_kl(x_out, y_out)

            x_embeds.append(x_emb)
            y_embeds.append(y_emb)

            if use_variational:
                # kl is already per-sample mean for this chunk; weight by chunk size
                # so we recover the true sum of KL values across the chunk.
                total_kl_acc = total_kl_acc + kl * chunk_size
                n_chunks += 1

        x_embedded = torch.cat(x_embeds, dim=0)
        y_embedded = torch.cat(y_embeds, dim=0)

        if use_variational and n_chunks > 0:
            # Divide by total batch_size to get the true per-sample mean over the
            # full batch (weighted average across possibly unequal chunk sizes).
            total_kl = total_kl_acc.to(x_embedded.device) / batch_size
        else:
            total_kl = torch.tensor(0.0, device=x_embedded.device)

        return x_embedded, y_embedded, total_kl

    
    def get_embeddings(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The embedding of each side of the rows ``x`` and ``y``: ``(z_x, z_y)``, each of shape
        ``(rows, embedding_dim)``.

        A critic with an encoder per side embeds the rows with its encoders (:meth:`_compute_embeddings_chunked`).
        The method does not wrap ``torch.no_grad()``, so the caller decides whether gradients flow back through
        the encoders. The trainer trains the decoders through it, and evaluation reads it without gradients. A
        custom critic gives its embeddings by defining this method. A critic that scores the pair as a whole has
        no embedding of either side and raises.
        """
        if not _has_encoders(self):
            name = next((key for key, cls in CRITICS.items() if type(self) is cls), None)
            raise ValueError(
                (f"Model(critic={name!r})" if name else f"The critic {type(self).__name__}")
                + " gives no embedding of either side, because it scores the pair as a whole. A critic with an "
                "encoder per side, or a custom critic with a get_embeddings of its own, has embeddings to read."
            )
        zx, zy, _ = self._compute_embeddings_chunked(x, y, self.encoder, self.encoder_y,
                                                     self.max_rows_at_once, self.use_variational)
        return zx, zy

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

class SeparableCritic(BaseCritic):
    """A critic with a separable architecture based on a dot product."""
    # Whether the critic gives an embedding of each side (an encoder per side); see
    # embeds_each_side.
    # Whether it builds an MLP that scores the pair (the hybrid critic's head, the
    # concat critic's network), which reads the MLP settings.
    has_mlp_head = False
    embeds_each_side = True

    def __init__(self, 
                 encoder: nn.Module, *,
                 encoder_y: Optional[nn.Module] = None,
                 max_rows_at_once: int = default_of('max_rows_at_once'),
                 use_variational: bool = default_of('use_variational')):
        super().__init__(max_rows_at_once, use_variational)
        self._set_encoders(encoder, encoder_y)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_embedded, y_embedded, total_kl_loss = self._compute_embeddings_chunked(
            x, y, self.encoder, self.encoder_y,
            self.max_rows_at_once, self.use_variational
        )
        scores = torch.matmul(x_embedded, y_embedded.t())
        return scores, total_kl_loss

    def start_at_zero(self) -> None:
        """Half of each side's readout rows start at zero, the first half of X's and the second half of Y's.
        The two embeddings then start in complementary halves, so their dot product is zero for every pair,
        while each zeroed row receives a gradient from the other side's live half. A shared encoder has one
        readout, which could start at zero only as a whole and would then never move, so it keeps its start. So do
        two encoders of which one has no linear layer as its readout."""
        rx = getattr(self.encoder, 'readout', None)
        ry = getattr(self.encoder_y, 'readout', None)
        if rx is ry or _trained_weight(rx) is None or _trained_weight(ry) is None:
            return
        half = rx.out_features // 2
        # An embedding of one dimension has no second half, so all of Y's readout would start at zero. A spectral norm
        # divides the weight by its norm, which is then zero.
        if not half and _trained_weight(ry) is not ry.weight:
            return
        _zero_rows(rx, slice(None, half))
        _zero_rows(ry, slice(half, None))


class HybridCritic(BaseCritic):
    """A hybrid critic that embeds inputs independently, then scores their concatenation.
    
    Combines the computational efficiency of the SeparableCritic's independent 
    embeddings with the expressive interaction of the ConcatCritic.
    """
    has_mlp_head = True
    embeds_each_side = True

    def __init__(self, 
                 encoder: nn.Module, *,
                 encoder_y: Optional[nn.Module] = None,
                 decision_head: nn.Module,
                 max_rows_at_once: int = default_of('max_rows_at_once'),
                 use_variational: bool = default_of('use_variational')):
        super().__init__(max_rows_at_once, use_variational)
        self._set_encoders(encoder, encoder_y)
        self.decision_head = decision_head

    def start_at_zero(self) -> None:
        """The last layer of the decision head starts at zero, so every pair scores zero, and it receives a gradient
        from the head's layer below. A variational critic keeps its random start, because its training with the
        default settings does not leave a start at zero: its estimate stays at 0 whatever the data."""
        if not self.use_variational:
            _start_head_at_zero(self.decision_head)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x may be a plain tensor or a tuple (BranchedEncoder's paired
        # (a_batch, c_batch) input) -- batch_size_of handles both.
        batch_size = batch_size_of(x)

        # 1. Embed inputs (chunked over samples to bound encoder memory).
        x_embedded, y_embedded, total_kl_loss = self._compute_embeddings_chunked(
            x, y, self.encoder, self.encoder_y,
            self.max_rows_at_once, self.use_variational
        )

        # 2. Score all N² pairs. The head built by build_critic is a plain MLP
        #    and takes the fast route; any other head scores pairs in row-chunks
        #    so the full (N², 2d) pair tensor is never materialized at once.
        if _is_plain_mlp(self.decision_head):
            return _score_pairs(self.decision_head, x_embedded, y_embedded), total_kl_loss
        # In evaluation a chunk holds the pairs of at least one row of x: at most max_rows_at_once pairs while the
        # rows do not outnumber max_rows_at_once, else the N pairs of one row. In training the head scores the whole
        # batch at once, as the encoders embed it (_compute_embeddings_chunked).
        chunk_rows = batch_size if self.training else max(1, self.max_rows_at_once // batch_size)
        return _score_pairs_in_chunks(self.decision_head, x_embedded, y_embedded, chunk_rows)[0], total_kl_loss

class ConcatCritic(BaseCritic):
    """A critic that processes raw concatenated input pairs.

    The network receives ``[x_i, y_j]`` for every (i, j) pair and learns a scalar
    score directly from the concatenation.  This makes it the most expressive critic
    but also the most expensive (O(N²) forward passes per batch).

    .. note:: **Variational mode with ConcatCritic**

        With ``use_variational=True`` the variational layer sits on the output of
        the network, the score of the pair ``[x_i, y_j]``. Each score becomes a
        draw from a Gaussian whose mean and variance the network produces, and
        the KL term pulls every score toward the standard normal prior. That
        regularises the critic, but there is no embedding of X or of Y for it to
        compress, so it carries no information-bottleneck reading. The separable
        and hybrid critics give that reading.
    """
    has_mlp_head = True
    embeds_each_side = False

    def __init__(self,
                 network: nn.Module,
                 max_rows_at_once: int = default_of('max_rows_at_once'),
                 use_variational: bool = default_of('use_variational'),
                 scaling: Optional[Tuple[nn.Module, nn.Module]] = None):
        super().__init__(max_rows_at_once, use_variational)
        self.network = network
        # Model(use_input_scaling=True): each side's InputScaling, applied before
        # the pair is formed.
        self.scaling = nn.ModuleList(scaling) if scaling is not None else None

    @staticmethod
    def reads_max_rows_at_once(use_variational: bool, n_hidden_layers: int) -> bool:
        """Whether the critic that build_critic builds reads ``max_rows_at_once``. It scores in chunks a variational
        network and a network without a hidden layer. A plain MLP scores the pairs in blocks of
        ``_PAIR_BLOCK_ELEMENTS`` values (:func:`_score_pairs`)."""
        return use_variational or n_hidden_layers == 0

    def start_at_zero(self) -> None:
        """The last layer of the network that scores the pair starts at zero, so every pair scores zero, and it receives a gradient from the layer below."""
        _start_head_at_zero(self.network)

    def forward(self, x, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.scaling is not None:
            x, y = self.scaling[0](x), self.scaling[1](y)
        batch_size = batch_size_of(x)
        x_flat, y_flat = _flat(x), _flat(y)
        if not self.use_variational and _is_plain_mlp(self.network):
            return (_score_pairs(self.network, x_flat, y_flat),
                    torch.tensor(0.0, device=y.device))

        # Row-wise chunking in evaluation: process chunk_rows rows of x per
        # iteration. Each chunk contains chunk_rows * N pairs: at most
        # max_rows_at_once pairs while N does not exceed max_rows_at_once, else the
        # N pairs of one row. In training the network scores the whole batch
        # at once, as the encoders embed it (_compute_embeddings_chunked).
        chunk_rows = batch_size if self.training else max(1, self.max_rows_at_once // batch_size)
        return _score_pairs_in_chunks(self.network, x_flat, y_flat, chunk_rows, self.use_variational)

# The library's critics by critic, for what each declares (embeds_each_side).
CRITICS = {'separable': SeparableCritic, 'hybrid': HybridCritic, 'concat': ConcatCritic}


def fit_input_scaling(critic: nn.Module, x, y) -> None:
    """Set every input scaling of ``critic`` (``Model(use_input_scaling=...)``) from the training rows ``x`` and
    ``y``, each side from its own rows. The two sides of a shared encoder have scalers of their own, so
    neither takes the other's statistics. Nothing happens without one."""
    scaling = getattr(critic, 'scaling', None)
    if scaling is not None:
        scaling[0].fit(x)
        scaling[1].fit(y)
        return

    for scaler, rows in zip(_input_scaling_of_each_side(critic), (x, y)):
        if scaler is not None:
            scaler.fit(rows)


def _input_scaling_of_each_side(critic: nn.Module) -> List[Optional[InputScaling]]:
    """The input scaling in front of the encoder of X and of the encoder of Y, None for a side without one."""
    return [next((m for m in net.modules() if isinstance(m, InputScaling)), None) if net is not None else None
            for net in (getattr(critic, 'encoder', None), getattr(critic, 'encoder_y', None))]


def read_by_encoders(critic: nn.Module, x, y) -> tuple:
    """The rows ``x`` and ``y`` as the encoders of ``critic`` read them: behind the scaling of the input of each side
    (``Model(use_input_scaling=True)``), and as they are where a side has none."""
    if not has_input_scaling(critic):
        return x, y
    return tuple(scaler.scaled(rows) if scaler is not None else rows
                 for scaler, rows in zip(_input_scaling_of_each_side(critic), (x, y)))


def has_input_scaling(critic: nn.Module) -> bool:
    """Whether ``critic`` scales its inputs (``Model(use_input_scaling=True)``)."""
    return any(isinstance(m, ChannelScaling) for m in critic.modules())
