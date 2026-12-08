"""What the chunking of an encoder by `max_n_batches` does during training (T-07, item 4).

A separable critic embeds a batch in chunks of at most `max_n_batches` rows (`_compute_embeddings_chunked`). The
script trains nothing. It passes one batch of 256 rows through a critic whose encoders have a batch-norm layer, in
training mode, once in one pass (`max_n_batches=512`) and once in four chunks (`max_n_batches=64`).

Part 1 compares the embeddings and the running mean of the batch-norm layer after the pass.
Part 2 counts the bytes of the tensors that autograd keeps for the backward pass. These bytes stay in memory until
the backward pass, so they bound the memory of a training step from below.
Part 3 repeats part 1 in evaluation mode, where a batch-norm layer reads its running statistics.

Result on 8 Dec 2026 (T-07, CPU):

Part 1, training mode: largest difference of the embeddings 2.77; of the running mean 0.0251
Part 2, bytes kept for backward: one pass 926,080; four chunks 1,172,992
Part 3, evaluation mode: largest difference of the embeddings 0
"""
import torch

from neural_mi.models.factory import build_critic

torch.manual_seed(0)
params = dict(embedding_model='mlp', hidden_dim=64, n_layers=2, embedding_dim=8, norm_layer='batch',
              input_dim_x=10, input_dim_y=10, n_channels_x=10, n_channels_y=10, use_variational=False,
              shared_encoder=False)
x = torch.randn(256, 10, 1) * torch.linspace(0.5, 3, 256)[:, None, None]
y = torch.randn(256, 10, 1)


def critic_with(max_n_batches):
    torch.manual_seed(1)
    return build_critic('separable', dict(params, max_n_batches=max_n_batches))


def batch_norm(critic):
    return next(m for m in critic.modules() if isinstance(m, torch.nn.BatchNorm1d))


def saved_bytes(critic):
    total = [0]

    def pack(tensor):
        total[0] += tensor.numel() * tensor.element_size()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        critic.get_embeddings(x, y)
    return total[0]


whole, chunked = critic_with(512).train(), critic_with(64).train()
zx_whole, _ = whole.get_embeddings(x, y)
zx_chunked, _ = chunked.get_embeddings(x, y)
print(f"Part 1, training mode: largest difference of the embeddings {(zx_whole - zx_chunked).abs().max():.3g}; "
      f"of the running mean "
      f"{(batch_norm(whole).running_mean - batch_norm(chunked).running_mean).abs().max():.3g}")
print(f"Part 2, bytes kept for backward: one pass {saved_bytes(critic_with(512).train()):,}; "
      f"four chunks {saved_bytes(critic_with(64).train()):,}")
whole, chunked = critic_with(512).eval(), critic_with(64).eval()
with torch.no_grad():
    difference = (whole.get_embeddings(x, y)[0] - chunked.get_embeddings(x, y)[0]).abs().max()
print(f"Part 3, evaluation mode: largest difference of the embeddings {difference:.3g}")
