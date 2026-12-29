"""The estimate of a network with and without a decoder when the unit of X changes. X has four channels and Y is X with
noise of the same size, so the exact value is 2.000 bits. The third value is the loss of the decoders at the epoch of
the estimate with its weight of 0.001.

Output on 28 Dec 2026, after the steps of the final check:

    use_decoder=False | X times 0.001  | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=False | X times 1      | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=False | X times 10     | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=False | X times 100    | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=False | X times 1000   | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=False | X times 10000  | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=True  | X times 0.001  | 1.894 bits | loss of the decoders 4.33e-05 | 0 warnings on the scale
    use_decoder=True  | X times 1      | 1.904 bits | loss of the decoders 6.18e-05 | 0 warnings on the scale
    use_decoder=True  | X times 10     | 1.906 bits | loss of the decoders 0.0024 | 0 warnings on the scale
    use_decoder=True  | X times 100    | 1.921 bits | loss of the decoders 2.57 | 0 warnings on the scale
    use_decoder=True  | X times 1000   | 1.270 bits | loss of the decoders 581 | 0 warnings on the scale
    use_decoder=True  | X times 10000  | 1.252 bits | loss of the decoders 8.82e+04 | 0 warnings on the scale

Output on 29 Dec 2026, after the step F-178:

    use_decoder=False | X times 0.001  | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=False | X times 1      | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=False | X times 10     | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=False | X times 100    | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=False | X times 1000   | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=False | X times 10000  | 1.935 bits | loss of the decoders none | 0 warnings on the scale
    use_decoder=True  | X times 0.001  | 1.906 bits | loss of the decoders 3.9e-05 | 0 warnings on the scale
    use_decoder=True  | X times 1      | 1.906 bits | loss of the decoders 3.9e-05 | 0 warnings on the scale
    use_decoder=True  | X times 10     | 1.905 bits | loss of the decoders 3.9e-05 | 0 warnings on the scale
    use_decoder=True  | X times 100    | 1.906 bits | loss of the decoders 3.9e-05 | 0 warnings on the scale
    use_decoder=True  | X times 1000   | 1.906 bits | loss of the decoders 3.9e-05 | 0 warnings on the scale
    use_decoder=True  | X times 10000  | 1.906 bits | loss of the decoders 3.9e-05 | 0 warnings on the scale
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import neural_mi as nmi


def one(job):
    torch.set_num_threads(1)
    use_decoder, unit = job
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 4))
    y = x + rng.normal(size=(3000, 4))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.mi(unit * x, y, device='cpu', seed=0, show_progress=False,
                        model=nmi.Model(embedding_dim=8, hidden_dim=32, n_layers=2, use_decoder=use_decoder),
                        training=nmi.Training(max_epochs=30, batch_size=128))
    row = result.repeats.iloc[0]
    loss = f"{row['decoder_recon_loss']:.3g}" if use_decoder else 'none'
    on_the_scale = sum('unit scale' in str(w.message) for w in caught)
    return (f"use_decoder={use_decoder!s:5} | X times {unit:<6g} | {result.estimate:.3f} bits | loss of the decoders "
            f"{loss} | {on_the_scale} warnings on the scale")


if __name__ == '__main__':
    jobs = [(use_decoder, unit) for use_decoder in (False, True) for unit in (1e-3, 1.0, 10.0, 100.0, 1e3, 1e4)]
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(one, jobs):
            print(line, flush=True)
