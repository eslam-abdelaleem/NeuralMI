"""Three ways to read a 3 Hz stream at a time that lies between two of its samples.

X at 3 Hz and Y at 10 Hz share a signal z. X = z + noise, Y = z + noise, the noise white with variance 1.
One row is one value of X and the four samples of Y in the same third of a second. Rows start every 2.5 s,
so every second row starts half-way between two samples of X. For those rows the value of X is taken as
  exact    : what a sensor would have recorded at that time (known here, because the data are simulated),
  averaged : the mean of the two neighbouring samples, which is what the library does today,
  nearest  : the nearest recorded sample.
KSG trains no network, so no number here can come from overfitting."""
import warnings
import numpy as np
import torch
import neural_mi as nmi

def ksg(xr, yr):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = nmi.run(torch.as_tensor(xr, dtype=torch.float32), torch.as_tensor(yr, dtype=torch.float32),
                    estimator='ksg', seed=0, verbose=False, show_progress=False)
    return float(r.dataframe['mi_mean'].iloc[0])

def one(kernel_seconds, seconds=60000.0, seed=0):
    rng = np.random.default_rng(seed)
    fine = 30                                              # ticks per second: X every 10th tick, Y every 3rd
    n = int(seconds * fine)
    k = max(1, int(kernel_seconds * fine))
    z = np.convolve(rng.standard_normal(n + 2 * k), np.ones(k) / k, mode='same')[k: k + n]
    z = z / z.std()
    x = z[::10] + rng.standard_normal(len(z[::10]))        # the recorded 3 Hz stream
    y = z[::3] + rng.standard_normal(len(z[::3]))          # the recorded 10 Hz stream
    n_rows = int((seconds - 5) / 2.5)
    i = np.arange(n_rows)
    tick = 75 * i                                          # the start of row i on the fine clock
    y_rows = np.stack([y[25 * i + j] for j in range(4)], axis=1).reshape(n_rows, 1, 4)
    between = (tick % 10) != 0
    lo = tick // 10
    exact = z[tick] + rng.standard_normal(n_rows)          # a sample taken exactly at the row's start
    averaged = np.where(between, 0.5 * (x[lo] + x[lo + 1]), x[lo])
    nearest = np.where(between, x[lo + 1], x[lo])          # half-way: the later neighbour
    out = {}
    for name, xr in (('exact', exact), ('averaged', averaged), ('nearest', nearest)):
        xr = xr.reshape(n_rows, 1, 1)
        out[name] = (ksg(xr, y_rows), ksg(xr[between], y_rows[between]))
    out['on_sample'] = ksg(exact.reshape(n_rows, 1, 1)[~between], y_rows[~between])
    return out

def main():
    print(f"{'the shared signal changes over':34s} {'reading of X':10s} {'all rows':>9s} {'rows between samples':>21s}")
    for kernel in (20.0, 2.0, 0.5):
        res = one(kernel)
        for name in ('exact', 'averaged', 'nearest'):
            print(f"{('about %g s' % kernel):34s} {name:10s} {res[name][0]:9.3f} {res[name][1]:21.3f}")
        print()

if __name__ == '__main__':
    main()
