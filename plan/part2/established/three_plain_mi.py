"""How the three functions for plain MI relate: `run`, `instantaneous_mi` and `block_mi`.

Run it with `python plan/part2/established/three_plain_mi.py`. It takes about half a minute.

The script is behind point 12 of `plan/part2/README.md`. After the renaming the function `run` is
`mi`, so plain MI has three functions. The script trains each on the same two arrays at one seed and
prints the estimates in bits. Part 1 uses the default settings. Part 2 uses a random split and an
evaluation subset, the case in which step B-13 of Part 1 found that `run` and `instantaneous_mi`
differ.

The output shows three things.

1. `block_mi` gives the estimate of `run` with the same window in `processing`.
2. `instantaneous_mi` gives the estimate of `block_mi` with a window of one sample, in both parts.
3. `run` without a processor gives the same estimate as these two in part 1 and another one in
   part 2. It reads its rows as rows without an order in time.

The output of the run of 5 Dec 2026, at the commit of B-24 (03bcacd):

1. The default settings.
  run(x, y)                                   1.067358
  instantaneous_mi(x, y)                      1.067358
  block_mi(x, y, window_size=1)               1.067358
  block_mi(x, y, window_size=10)              1.124321
  run(x, y, processing=<a window of 10>)      1.124321
2. A random split and an evaluation subset of 500 rows.
  run(x, y)                                   1.076309
  instantaneous_mi(x, y)                      1.167862
  block_mi(x, y, window_size=1)               1.167862
"""
import warnings

import numpy as np

import neural_mi as nmi


def data():
    """Two recordings of 3000 samples that share a slow signal of two dimensions."""
    rng = np.random.default_rng(0)
    n = 3000
    z = np.sin(np.cumsum(rng.normal(size=(n, 2)), axis=0) * 0.05)
    x = (z @ rng.normal(size=(2, 5)) + 0.5 * rng.normal(size=(n, 5))).astype('float32')
    y = (z @ rng.normal(size=(2, 4)) + 0.5 * rng.normal(size=(n, 4))).astype('float32')
    return x, y


def show(label, result):
    print(f"  {label:<43} {float(result.mi_estimate):.6f}")


def main():
    warnings.simplefilter('ignore')
    x, y = data()
    window = nmi.Processing(x='continuous', x_params={'window_size': 10},
                            y='continuous', y_params={'window_size': 10})

    print("1. The default settings.")
    kw = dict(training=nmi.Training(n_epochs=30), seed=0, show_progress=False, verbose=False)
    show("run(x, y)", nmi.run(x, y, mode='estimate', **kw))
    show("instantaneous_mi(x, y)", nmi.instantaneous_mi(x, y, **kw))
    show("block_mi(x, y, window_size=1)", nmi.block_mi(x, y, window_size=1, **kw))
    show("block_mi(x, y, window_size=10)", nmi.block_mi(x, y, window_size=10, **kw))
    show("run(x, y, processing=<a window of 10>)", nmi.run(x, y, mode='estimate', processing=window, **kw))

    print("2. A random split and an evaluation subset of 500 rows.")
    kw = dict(training=nmi.Training(n_epochs=30, max_eval_samples=500), split=nmi.Split(mode='random'),
              seed=0, show_progress=False, verbose=False)
    show("run(x, y)", nmi.run(x, y, mode='estimate', **kw))
    show("instantaneous_mi(x, y)", nmi.instantaneous_mi(x, y, **kw))
    show("block_mi(x, y, window_size=1)", nmi.block_mi(x, y, window_size=1, **kw))


if __name__ == '__main__':
    main()
