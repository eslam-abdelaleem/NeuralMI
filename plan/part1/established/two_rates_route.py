"""Two streams of two sample rates: which route the plan takes, where its rows start, and what the rows contain."""
import warnings
from collections import OrderedDict
import numpy as np
import neural_mi as nmi
from neural_mi.data.plan import RowPlan, resolve_stream

def plan_of(step, rate_x=30.0, rate_y=100.0, seconds=60.0, window=1.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((int(seconds * rate_x), 1))
    y = rng.standard_normal((int(seconds * rate_y), 1))
    px = {'window_size': window, 'step_size': step, 'sample_rate': rate_x}
    py = {'window_size': window, 'step_size': step, 'sample_rate': rate_y}
    streams = OrderedDict(x=resolve_stream(x, None, 'continuous', px), y=resolve_stream(y, None, 'continuous', py))
    return RowPlan(streams), x, y

def main():
    for step in (0.5, 0.25):
        plan, x, y = plan_of(step)
        rows = plan.rows()
        wx, wy = rows['windows']['x'], rows['windows']['y']
        print(f"== 30 Hz and 100 Hz, window 1.0 s, step {step} s: {step*30:g} samples of X, {step*100:g} samples of Y")
        print(f"   route: {plan.route}   rows: {len(rows['times'])}   row starts (s): {np.round(rows['times'][:5], 4).tolist()} ...")
        print(f"   shape of X rows {tuple(wx.shape)}, of Y rows {tuple(wy.shape)}")
        # Is a row of X made of raw samples? Compare its first value with the sample stamped at the row start.
        xr = wx[:, 0, 0].numpy()
        starts = rows['times']
        idx = starts * 30.0
        on_grid = np.isclose(idx, np.round(idx))
        raw_first = x[np.clip(np.round(idx).astype(int), 0, len(x) - 1), 0]
        same = np.isclose(xr, raw_first, atol=1e-6)
        print(f"   rows of X that start on a sample of X: {int(on_grid.sum())} of {len(on_grid)}; "
              f"rows whose first value is that raw sample: {int(same.sum())}")
        v = wx[:, 0, :].numpy()
        if (~on_grid).any():
            print(f"   variance of the X values in rows that start on a sample: {v[on_grid].var():.3f}; "
                  f"in rows that start between samples: {v[~on_grid].var():.3f}  (the series has variance {x.var():.3f})")

    # What the user sees through the public call: no warning names the route or the reading.
    plan, x, y = plan_of(0.25)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.run(x, y, processing=nmi.Processing(
                    x='continuous', x_params={'window_size': 1.0, 'step_size': 0.25, 'sample_rate': 30.0},
                    y='continuous', y_params={'window_size': 1.0, 'step_size': 0.25, 'sample_rate': 100.0}),
                training=nmi.Training(n_epochs=1, patience=1), model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                seed=0, verbose=False, show_progress=False)
    about_reading = [str(c.message)[:120] for c in caught
                     if any(k in str(c.message).lower() for k in ('interpol', 'between its samples', 'grid in time'))]
    print("== warnings of run() about the route or the reading, for the step of 0.25 s:", about_reading or 'none')

if __name__ == '__main__':
    main()
