"""E-08 h2: the two cells of the table of E-08 marked "check", a lag and a pair of a quantity of several terms.

Run from the root of a checkout. It prints the conditional MI of each estimate in nats, rounded to 6 digits.

After E-08 h2: {'lag 0 and 2': [0.000606, 0.000535], 'as they are': [0.000606], 'shifted by hand': [0.000535],
               'pair (0, 1)': [0.000116], 'channels by hand': [0.000116]}

A lag moves X against Y and W. The estimate at the lag 2 equals the conditional MI of the streams shifted by
hand (X without its last 2 samples, W and Y without their first 2). The estimate at the lag 0 equals the
conditional MI of the streams as they are. A pair keeps W whole. The estimate of the pair (0, 1) equals the
conditional MI of channel 0 of X, the whole of W and channel 1 of Y. The script calls the engine directly,
because run() gives a lag or a pair a quantity of its own from E-09 on.
"""
from collections import OrderedDict

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.analysis.modes import produce
from neural_mi.analysis.quantity import QUANTITIES
from neural_mi.data.plan import RowPlan, resolve_stream


def plan_of(x, w, y, params):
    """The plan of three continuous streams, cut as the call cuts them."""
    window = params['processor_params_x']
    return RowPlan(OrderedDict((name, resolve_stream(data, None, 'continuous', window))
                               for name, data in (('x', x), ('w', w), ('y', y))))


def conditional_mi(mode, plan, params, **ctx):
    """The conditional MI of each row of the analysis ``mode`` on ``plan``."""
    produced = produce(mode, plan, None, None, params, None,
                       ctx={'rigorous': None, 'quantity': QUANTITIES['conditional'], **ctx},
                       to_bits=False, n_workers=1)
    return [round(row['mi_raw'], 6) for row in produced['rows']]


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    n = 600
    x = rng.standard_normal((n, 2)).astype(np.float32)
    w = rng.standard_normal((n, 1)).astype(np.float32)
    y = (np.roll(x, 2, axis=0) + 0.5 * w + 0.5 * rng.standard_normal((n, 2))).astype(np.float32)
    settings = dict(model=nmi.Model(embedding_dim=4, hidden_dim=16), training=nmi.Training(n_epochs=3, batch_size=64),
                    processing=nmi.Processing(x='continuous', x_params={'window_size': 1}),
                    seed=0, show_progress=False, verbose=False)
    # The resolved parameters of a call with these settings.
    params = dict(nmi.run(x, y, mode='conditional', conditional=nmi.Conditional(w_data=w), **settings)
                  .params['base_params'])
    print({
        'lag 0 and 2': conditional_mi('lag', plan_of(x, w, y, params), params, lag_range=[0, 2]),
        'as they are': conditional_mi('conditional', plan_of(x, w, y, params), params),
        'shifted by hand': conditional_mi('conditional', plan_of(x[:-2], w[2:], y[2:], params), params),
        'pair (0, 1)': conditional_mi('pairwise', plan_of(x, w, y, params), params, pairs=[(0, 1)]),
        'channels by hand': conditional_mi('conditional', plan_of(x[:, [0]], w, y[:, [1]], params), params),
    })


if __name__ == '__main__':
    main()
