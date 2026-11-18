import torch
from neural_mi.models.embeddings import MLP
from neural_mi.models.critics import SeparableCritic

def build(mx):
    torch.manual_seed(0)
    net = MLP(input_dim=8, hidden_dim=16, embedding_dim=4, n_layers=2, norm_layer='batch', dropout=0.0)
    return SeparableCritic(net, embedding_dim=4, max_n_batches=mx)

if __name__ == '__main__':
    torch.manual_seed(1)
    x = torch.randn(1200, 8) + 3.0 * torch.randn(1, 8)
    y = x + torch.randn(1200, 8)
    for mode in ('eval', 'train'):
        c = build(512)
        # give BN non-trivial running stats like after training
        c.train()
        for _ in range(20):
            c.embedding_net_x(torch.randn(256, 8) * 2 + 1)
        getattr(c, mode)()
        with torch.no_grad():
            zc, _, _ = c._compute_embeddings_chunked(x, y, c.embedding_net_x, c.embedding_net_y, 512, False)
            c2 = build(10**6); c2.load_state_dict(c.state_dict()); getattr(c2, mode)()
            zw, _, _ = c2._compute_embeddings_chunked(x, y, c2.embedding_net_x, c2.embedding_net_y, 10**6, False)
        print(mode, 'max |chunked(512) - one piece| =', (zc - zw).abs().max().item())
