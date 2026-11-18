import warnings, torch
from neural_mi.models.decoders import TransformerDecoder
from neural_mi.models.embeddings import Transformer

if __name__ == '__main__':
    for hd, nh in [(30, 4), (3, 4), (32, 4)]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            d = TransformerDecoder(embedding_dim=8, hidden_dim=hd, n_channels=2, window_size=5, nhead=nh)
        print(f"decoder hidden_dim={hd} nhead={nh}: actual width={d.memory_proj.out_features} messages={[str(m.message) for m in w]}")
        try:
            Transformer(input_dim=2, hidden_dim=hd, embedding_dim=8, n_layers=1, nhead=nh)
            print(f"  encoder hidden_dim={hd} nhead={nh}: built")
        except Exception as e:
            print(f"  encoder hidden_dim={hd} nhead={nh}: {type(e).__name__}: {e}")
