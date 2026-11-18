import math, warnings
import numpy as np
import neural_mi as nmi
from neural_mi import Split, Training
from neural_mi.generators import generate_shared_latent_gaussian

def main():
    warnings.simplefilter('ignore'); nmi.set_verbosity('ERROR')
    rng = np.random.default_rng(7)
    exact = 0.3176
    rho = math.sqrt(1 - 2 ** (-2 * exact))
    xi = rng.normal(size=(3000, 1)).astype(np.float32)
    yi = (rho * xi + math.sqrt(1 - rho ** 2) * rng.normal(size=(3000, 1))).astype(np.float32)
    data, oracle = generate_shared_latent_gaussian(T=3000, dims={'x': 1, 'y': 1}, seed=1)
    xa, ya = (np.asarray(data[k], dtype=np.float32) for k in ('x', 'y'))
    common = dict(mode='sweep', sweep_grid={'run_id': list(range(6))}, training=Training(n_epochs=60, batch_size=128),
                  seed=0, verbose=False, show_progress=False, device='cpu')
    for name, x, y, ex, split in (
        ('independent rows, random split', xi, yi, exact, Split(mode='random')),
        ('independent rows, blocked split (default)', xi, yi, exact, None),
        ('autocorrelated series, blocked split (default)', xa, ya, oracle.exact([('x', 0)], [('y', 0)]), None),
    ):
        r = nmi.run(x, y, split=split, **common)
        runs = r.runs
        tr = runs['mi'].to_numpy(float); te = runs['test_mi'].to_numpy(float)
        n_eval = runs['eval_size'].iloc[0] if 'eval_size' in runs else '?'
        print(f"{name}: exact={ex:.3f} | train-side {np.round(tr, 3).tolist()} mean={tr.mean():.3f} | "
              f"held-out {np.round(te, 3).tolist()} mean={te.mean():.3f} | held-out rows={n_eval}")

if __name__ == '__main__':
    main()
