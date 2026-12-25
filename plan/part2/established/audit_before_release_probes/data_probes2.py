"""Second set of probes for the findings of the data layer (a scratch script, run from the root of the repository)."""
import warnings
import numpy as np, torch
import neural_mi as nmi
from neural_mi.data import create_dataset, build_offset_arrays

def run(f, show=True):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try:
            r = f()
        except Exception as e:
            r = None
            print('   STOPS:', type(e).__name__, ' '.join(str(e).split())[:420])
    if show:
        for x in rec:
            print('   WARNS:', ' '.join(str(x.message).split())[:420])
    return r

rng = np.random.default_rng(0)
x = rng.standard_normal((1000, 1)); lab = rng.integers(0, 3, 1000)

print("D8. a window longer than a categorical signal, beside an interpolated continuous signal")
run(lambda: create_dataset(nmi.Categorical(lab[:5], sample_rate=10), nmi.Continuous(x, sample_rate=10, interpolation_method='linear'), window_size=1.0))

print("D9. the same neuron sets the width of the rows of x and of y")
s = [np.sort(rng.uniform(0, 100, 100)) for _ in range(4)] + [np.sort(rng.uniform(0, 100, 5000))]
run(lambda: create_dataset(nmi.Spikes(s), nmi.Spikes(s), window_size=1.0))

print("D10. a first interval that differs from the others, in x and in y")
t = np.arange(1000) * 0.01; t[0] -= 0.004
run(lambda: create_dataset(nmi.Continuous(x, timestamps=t), nmi.Continuous(x, timestamps=t), window_size=0.1))

print("D11. bin_size=2 with window_size=1")
sp = [np.sort(rng.uniform(0, 100, 300)) for _ in range(2)]
run(lambda: create_dataset(nmi.Spikes(sp, bin_size=2.0), nmi.Spikes(sp, bin_size=2.0), window_size=1.0))

print("D17. a continuous record of three dimensions")
run(lambda: create_dataset(nmi.Continuous(rng.standard_normal((200, 2, 3))), nmi.Continuous(rng.standard_normal((200, 2))), window_size=10))

print("D20. more time stamps than samples")
run(lambda: create_dataset(nmi.Continuous(x, timestamps=np.arange(999.0)), nmi.Continuous(x), window_size=10))
run(lambda: create_dataset(nmi.Categorical(lab, timestamps=np.arange(999.0)), nmi.Continuous(x), window_size=10))

print("D31. build_offset_arrays with a NaN and with a ragged list")
xn = x.copy(); xn[5, 0] = np.nan
out = run(lambda: build_offset_arrays({'x': xn, 'y': x}, {'A': [('x', 0)], 'B': [('y', 1)]}))
if out is not None:
    print("   returns arrays with", int(torch.isnan(torch.as_tensor(out[0])).sum()), "NaN in A")
run(lambda: build_offset_arrays({'x': [[1.0, 2.0], [3.0]], 'y': x}, {'A': [('x', 0)], 'B': [('y', 1)]}))
print("   create_dataset on the same array with a NaN:")
run(lambda: create_dataset(xn, x))
