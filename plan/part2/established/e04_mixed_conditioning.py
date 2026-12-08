"""E-04: transfer entropy with a conditioning group that mixes kinds (a continuous Y with a binned spike W).

Run from the root of a checkout. It prints the estimate and both terms, in bits.

On the commit before E-04 (c69873a) and after it, the output is the same to every digit:
{"mi_mean": 0.06792695571537835, "i_xypast_yfuture": 0.0681519090227069, "i_ypast_yfuture": 0.00022495330732855368}

Before E-04 the joint term scaled the part made of the histories of Y and W as their common scaling, and left
it unscaled when their scalings differed. After E-04 the group of those histories has the kind 'mixed', which
leaves it unscaled. A continuous Y and a binned W scale differently, so both routes leave the group unscaled.
"""
import json
import numpy as np
import torch
import neural_mi as nmi


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(3)
    duration, rate = 60.0, 50.0                      # seconds, samples per second of the continuous streams
    t = np.arange(int(duration * rate)) / rate
    x = rng.standard_normal((len(t), 1)).astype(np.float32)
    y = (np.roll(x, 1, axis=0) + 0.5 * rng.standard_normal((len(t), 1))).astype(np.float32)
    w = [np.sort(rng.uniform(0, duration, 600)), np.sort(rng.uniform(0, duration, 400))]   # spike times
    step = 1.0 / rate
    processing = nmi.Processing(x='continuous', x_time=t, x_params={'window_size': step},
                                y='continuous', y_time=t, y_params={'window_size': step},
                                w='spike', w_params={'window_size': step, 'bin_size': step})
    result = nmi.conditional_transfer_entropy(
        x, y, w, history_window=3, processing=processing, seed=0,
        model=nmi.Model(embedding_dim=4, hidden_dim=16), training=nmi.Training(n_epochs=4, batch_size=128),
        show_progress=False, verbose=False)
    row = result.dataframe.iloc[0]
    out = {'mi_mean': float(row['mi_mean']),
           'i_xypast_yfuture': float(row['i_xypast_yfuture_mean']),
           'i_ypast_yfuture': float(row['i_ypast_yfuture_mean'])}
    print(json.dumps(out))


if __name__ == '__main__':
    main()
