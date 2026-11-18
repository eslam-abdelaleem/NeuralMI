import warnings, numpy as np, torch
import neural_mi as nmi
from neural_mi.data import create_dataset

def spikes(seed=0, n=6, dur=20.0):
    r = np.random.default_rng(seed)
    out = []
    for i in range(n):
        k = 200 if i < n - 1 else 2000     # last neuron bursty
        out.append(np.sort(r.uniform(0, dur * 0.8, k)))   # recording ends at 16 s of 20 s
    return out

def build(extra, form):
    base = {'window_size': 1.0, 'step_size': 1.0}
    if form == 'binned': base['bin_size'] = 0.1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        ds = create_dataset(spikes(), spikes(1), processor_type_x='spike',
                            processor_params_x={**base, **extra},
                            processor_type_y='spike', processor_params_y={**base, **extra})
    x = ds.x_data
    return x.shape, float(x.float().sum()), [str(m.message)[:70] for m in w]

if __name__ == '__main__':
    tests = [('n_seconds', 20.0, 'padded'), ('max_spikes_per_window', 5, 'padded'),
             ('exclude_bursty_neurons', True, 'padded'), ('no_spike_value', -1.0, 'padded'),
             ('normalize_bins', True, 'binned')]
    for name, val, reads in tests:
        for form in ('padded', 'binned'):
            ref = build({}, form)
            got = build({name: val}, form)
            changed = (ref[0], ref[1]) != (got[0], got[1])
            print(f"{name:24s} read by {reads:6s} | form={form:6s} | shape {ref[0]}->{got[0]} sum {ref[1]:.1f}->{got[1]:.1f} | changed={changed} | msgs={got[2]}")
