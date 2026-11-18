import warnings, numpy as np
from neural_mi.data import create_dataset

def run(kind, t, n):
    r = np.random.default_rng(0)
    if kind == 'continuous':
        d = r.standard_normal((len(t), 2)); pt, pp = 'continuous', {'window_size': 1.0}
    else:
        d = r.integers(0, 3, (len(t), 2)); pt, pp = 'categorical', {'window_size': 1.0}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            ds = create_dataset(d, d.copy(), x_time=t, y_time=t, processor_type_x=pt, processor_params_x=pp,
                                processor_type_y=pt, processor_params_y=pp)
            res = f"windows={ds.x_data.shape[0]}"
        except Exception as e:
            res = f"RAISED {type(e).__name__}: {str(e)[:80]}"
    return res, sorted({str(m.message)[:90] for m in w})

if __name__ == '__main__':
    rng = np.random.default_rng(1)
    n = 400
    base = np.arange(n) * 0.05
    jit_all = base + rng.uniform(-0.45, 0.45, n) * 0.05          # irregular everywhere, first step off
    jit_first_ok = jit_all.copy(); jit_first_ok[:2] = base[:2]   # first interval regular, rest jittered
    gap = np.concatenate([base[:150], base[250:] ])              # 5 s hole
    for name, t in [('jitter(all)', jit_all), ('jitter(first interval regular)', jit_first_ok), ('gap 5s', gap)]:
        for kind in ('continuous', 'categorical'):
            res, msgs = run(kind, t, n)
            print(f"{name:32s} {kind:12s} {res} | warnings: {msgs}")
