import math, time, warnings
import numpy as np
import neural_mi as nmi
from neural_mi import Conditional, Lag, Model, Training
from neural_mi.analysis.transfer import te_spec
from neural_mi.generators import generate_shared_latent_gaussian, generate_lagged_pair

def main():
    warnings.simplefilter('ignore'); nmi.set_verbosity('ERROR')
    data, oracle = generate_shared_latent_gaussian(T=3000, dims={'x': 1, 'y': 1, 'w': 1}, seed=1)
    x, y, w = (np.asarray(data[k], dtype=np.float32) for k in ('x', 'y', 'w'))
    xs, ys, ws = x[:800], y[:800], w[:800]
    past = lambda n: [(n, -2), (n, -1)]
    FAST = dict(training=Training(n_epochs=3, batch_size=64), model=Model(embedding_dim=4, hidden_dim=16),
                seed=0, verbose=False, show_progress=False, device='cpu')
    KSG = dict(estimator='ksg', seed=0, verbose=False, show_progress=False)
    num = lambda r: {c: round(float(r.runs[c].iloc[0]), 6) for c in r.runs.columns
                     if c.startswith(('mi', 'i_', 'te_')) and np.issubdtype(r.runs[c].dtype, np.number)}

    print('1. The two routes of transfer entropy, raw terms of the first repeat')
    print('   transfer_entropy :', num(nmi.transfer_entropy(xs, ys, history_window=2, **FAST)))
    print('   offset_quantity  :', num(nmi.offset_quantity({'x': xs, 'y': ys}, te_spec(2), **FAST)))
    print('   conditional TE   :', num(nmi.conditional_transfer_entropy(xs, ys, ws, history_window=2, **FAST)))
    print('   offsets with w   :', num(nmi.offset_quantity({'x': xs, 'y': ys, 'w': ws}, te_spec(2, conditioned_on_w=True), **FAST)))

    print('2. Sign of the lag, on a pair where y follows x')
    out = generate_lagged_pair(n_samples=4000, lag=3, dim=1)
    xl, yl = (np.asarray(a, dtype=np.float32) for a in out[:2])
    cc = {l: abs(np.corrcoef(xl[max(0, -l):len(xl) - max(0, l), 0], yl[max(0, l):len(yl) - max(0, -l), 0])[0, 1])
          for l in range(-5, 6)}
    r = nmi.run(xl, yl, mode='lag', lag=Lag(lag_range=list(range(-5, 6))), **KSG)
    got = {int(l): round(float(v), 3) for l, v in zip(r.dataframe['lag'], r.dataframe['mi_mean'])}
    print(f"   corr(x[t], y[t+l]) peaks at l={max(cc, key=cc.get)}; mode='lag' peaks at lag={max(got, key=got.get)}; curve={got}")

    print('3. The ladder with KSG, default gammas, against exact values (bits)')
    for name, call, ex in (
        ('plain MI', lambda: nmi.run(x, y, mode='rigorous', **KSG), oracle.exact([('x', 0)], [('y', 0)])),
        ('conditional MI', lambda: nmi.run(x, y, mode='conditional', conditional=Conditional(w_data=w, rigorous=True), **KSG),
         oracle.exact([('x', 0)], [('y', 0)], [('w', 0)])),
        ('transfer entropy y to x', lambda: nmi.transfer_entropy(y, x, history_window=2, rigorous=True, **KSG),
         oracle.exact(past('y'), [('x', 0)], past('x'))),
    ):
        t = time.time()
        try:
            r = call(); row = r.dataframe.iloc[0]
            print(f"   {name}: corrected={row.get('mi_mean'):.4f} exact={ex:.4f} error={row.get('mi_error', float('nan'))} "
                  f"reliable={r.runs['is_reliable'].iloc[0] if 'is_reliable' in r.runs else '?'} [{time.time() - t:.0f}s]")
        except Exception as exc:
            print(f"   {name}: ERROR {type(exc).__name__}: {str(exc)[:200]}")

    print('4. Trained estimates against exact values (bits), 60 epochs')
    TRAIN = dict(training=Training(n_epochs=60, batch_size=128), seed=0, verbose=False, show_progress=False, device='cpu')
    for name, call, ex in (
        ('I(X;Y) infonce', lambda: nmi.run(x, y, **TRAIN), oracle.exact([('x', 0)], [('y', 0)])),
        ('I(X;Y) smile', lambda: nmi.run(x, y, estimator='smile', **TRAIN), oracle.exact([('x', 0)], [('y', 0)])),
        ('I(X;Y|W) infonce', lambda: nmi.run(x, y, mode='conditional', conditional=Conditional(w_data=w), **TRAIN),
         oracle.exact([('x', 0)], [('y', 0)], [('w', 0)])),
        ('AIS k=2 infonce', lambda: nmi.active_information_storage(x, k=2, **TRAIN), oracle.exact(past('x'), [('x', 0)])),
    ):
        t = time.time()
        try:
            r = call(); row = r.dataframe.iloc[0]
            print(f"   {name}: train={row.get('mi_mean'):.4f} held-out={row.get('test_mi_mean', float('nan')):.4f} exact={ex:.4f} [{time.time() - t:.0f}s]")
        except Exception as exc:
            print(f"   {name}: ERROR {type(exc).__name__}: {str(exc)[:200]}")

if __name__ == '__main__':
    main()
