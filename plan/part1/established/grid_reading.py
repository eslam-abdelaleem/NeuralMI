"""On the grid in time a continuous stream is read by interpolation. How much does that change its values?"""
import warnings
from collections import OrderedDict
import numpy as np
from neural_mi.data.plan import RowPlan, resolve_stream

def rows_of(first_spike, signal, rate=100.0, seconds=60.0):
    rng = np.random.default_rng(0)
    spikes = [np.sort(np.concatenate([[first_spike], rng.uniform(first_spike, seconds, 600)]))]
    streams = OrderedDict(
        x=resolve_stream(spikes, None, 'spike', {'window_size': 1.0, 'drop_empty_windows': False}),
        y=resolve_stream(signal, None, 'continuous', {'window_size': 1.0, 'sample_rate': rate}))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        plan = RowPlan(streams); rows = plan.rows()
    return plan.route, rows['times'], rows['windows']['y'][:, 0, :].numpy()

def main():
    rng = np.random.default_rng(1)
    n = 6000
    noise = rng.standard_normal((n, 1))
    t = np.arange(n) / 100.0
    smooth = np.sin(2 * np.pi * 2.0 * t).reshape(-1, 1) + 0.0 * noise          # a 2 Hz sine sampled at 100 Hz
    for label, sig in (('white noise at 100 Hz', noise), ('a 2 Hz sine at 100 Hz', smooth)):
        print(f"== continuous Y: {label}, raw variance {sig.var():.3f}")
        for first in (0.0, 0.0137, 0.005):
            route, times, wy = rows_of(first, sig)
            print(f"   first spike at {first:<7g} s -> route {route}, first row starts at {times[0]:.4f} s, "
                  f"variance of Y in the rows {wy.var():.3f}")

if __name__ == '__main__':
    main()
