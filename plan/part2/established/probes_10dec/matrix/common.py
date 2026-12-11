import os, sys, json, time, warnings, traceback, math
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import neural_mi as nmi

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)
LN2 = math.log(2)
PYERR = (TypeError, KeyError, IndexError, AttributeError, ZeroDivisionError, OverflowError, RuntimeError, NameError, AssertionError)

KSG = lambda: nmi.Estimator('ksg')
BASE = dict(seed=0, show_progress=False, device='cpu')
TINY = dict(training=nmi.Training(max_epochs=2), model=nmi.Model(embedding_dim=2, hidden_dim=8))

def make_data(n=300, c=3, delay=3, seed=1):
    r = np.random.default_rng(seed)
    x = r.standard_normal((n + delay, c))
    y = np.roll(x, delay, axis=0) + 0.5 * r.standard_normal((n + delay, c))
    w = r.standard_normal((n + delay, c))
    return x[delay:], y[delay:], w[delay:]

def spikes(n_neurons=3, dur=30.0, seed=2, rate=8.0, delay=0.0):
    r = np.random.default_rng(seed)
    out_x, out_y = [], []
    base = r.random(int(dur * 10) + 2)  # shared slow rate
    for k in range(n_neurons):
        tx = np.sort(r.uniform(0, dur, int(rate * dur)))
        ty = np.sort(np.concatenate([r.uniform(0, dur, int(rate * dur / 2)), np.clip(tx[::2] + 0.02 + delay, 0, dur)]))
        out_x.append(tx); out_y.append(ty)
    return out_x, out_y

def df_equal(a, b):
    try:
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-12)
        return True, ''
    except AssertionError as e:
        return False, str(e)[:300]

LOG = []

def classify(e):
    if isinstance(e, PYERR) or (isinstance(e, ValueError) and type(e).__module__ == 'builtins' and False):
        return 'PYERR'
    return 'REFUSAL'

def plot_check(r):
    plt.close('all')
    try:
        r.plot()
    except ValueError as e:
        if 'config_id' in str(e):
            plt.close('all')
            r.plot(config_id=0)
            r._needs_cfg = True
        else:
            raise
    figs = [plt.figure(n) for n in plt.get_fignums()]
    n = 0
    for f in figs:
        for ax in f.axes:
            n += len(ax.lines) + len(ax.patches) + len(ax.collections) + len(ax.images) + len(ax.texts)
    plt.close('all')
    return n

def cell(label, fn, *, expect_rows=None, expect_cols=(), network=False, checks=('plot', 'saveload', 'seed', 'units'), workers=False, **kw):
    """Run one cell, apply checks. Returns dict."""
    rec = {'label': label, 'status': 'ok', 'notes': []}
    t0 = time.time()
    kwb = {**BASE, **kw}
    if network:
        for k, v in TINY.items():
            kwb.setdefault(k, v)
    else:
        kwb.setdefault('estimator', KSG())
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        try:
            r = fn(**kwb)
        except BaseException as e:
            rec['status'] = classify(e)
            rec['err'] = f"{type(e).__name__}: {str(e)[:260]}"
            rec['warn'] = [str(w.message)[:120] for w in W][:3]
            rec['time'] = round(time.time() - t0, 1)
            LOG.append(rec); print(rec['status'], label, rec['err'][:200], flush=True)
            return None
    rec['warn'] = [str(w.message)[:140] for w in W][:4]
    df = r.dataframe
    rec['nrows'] = len(df)
    if expect_rows is not None and len(df) != expect_rows:
        rec['status'] = 'FAIL'; rec['notes'].append(f'rows {len(df)} != expected {expect_rows}')
    miss = [c for c in expect_cols if c not in df.columns]
    if miss:
        rec['status'] = 'FAIL'; rec['notes'].append(f'missing columns {miss}')
    if 'estimate_mean' not in df.columns:
        rec['notes'].append('no estimate_mean column')
    else:
        nn = int(df['estimate_mean'].isna().sum())
        if nn:
            rec['status'] = 'FAIL'; rec['notes'].append(f'{nn} NaN in estimate_mean')
    if 'plot' in checks:
        try:
            n = plot_check(r)
            if getattr(r, '_needs_cfg', False): rec['notes'].append('plot needs config_id (refusal with reason)')
            if n == 0:
                rec['status'] = 'FAIL'; rec['notes'].append('plot drew nothing')
        except BaseException as e:
            plt.close('all')
            rec['status'] = 'FAIL'; rec['notes'].append(f'plot {type(e).__name__}: {str(e)[:200]}')
    if 'saveload' in checks:
        try:
            p = r.save(os.path.join(OUT, f"{label.replace('/','_')}.pkl"))
            r2 = nmi.Results.load(p)
            ok, msg = df_equal(r.dataframe, r2.dataframe)
            ok2, msg2 = df_equal(r.repeats, r2.repeats)
            if not ok or not ok2:
                rec['status'] = 'FAIL'; rec['notes'].append(f'saveload differs {msg} {msg2}')
            try:
                plot_check(r2)
            except BaseException as e:
                plt.close('all'); rec['status'] = 'FAIL'; rec['notes'].append(f'loaded plot {type(e).__name__}: {str(e)[:150]}')
            try:
                os.remove(p)
            except Exception: pass
        except BaseException as e:
            rec['status'] = 'FAIL'; rec['notes'].append(f'saveload {type(e).__name__}: {str(e)[:200]}')
    if 'seed' in checks:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                r3 = fn(**kwb)
                ok, msg = df_equal(r.dataframe, r3.dataframe)
                if not ok:
                    rec['status'] = 'FAIL'; rec['notes'].append(f'seed not reproducible {msg}')
            except BaseException as e:
                rec['status'] = 'FAIL'; rec['notes'].append(f'seed rerun {type(e).__name__}: {str(e)[:150]}')
    if 'units' in checks:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                kn = {**kwb, 'output': nmi.Output(units='nats')}
                r4 = fn(**kn)
                bad = []
                for tname, a, b in (('df', r.dataframe, r4.dataframe), ('rep', r.repeats, r4.repeats)):
                  for col in a.columns:
                    if col in b.columns and pd.api.types.is_float_dtype(a[col]) and pd.api.types.is_float_dtype(b[col]):
                        va, vb = a[col].to_numpy(float), b[col].to_numpy(float)
                        m = np.isfinite(va) & np.isfinite(vb) & (np.abs(vb) > 1e-9)
                        if m.any():
                            ratio = va[m] / vb[m]
                            if np.allclose(ratio, 1 / LN2, rtol=1e-6):
                                continue
                            elif np.allclose(ratio, 1.0, rtol=1e-6):
                                bad.append((tname + ':' + col, 'same'))
                            else:
                                bad.append((tname + ':' + col, f'ratio {np.round(ratio[:3],4).tolist()}'))
                IGN=('amplification','directionality','p_value','row_step','row_span','retained','r_squared','max_residual','leverage','curvature','n_','is_','best_epoch','peak_epoch','band_first','band_last','ceiling_fraction','_rows','_fraction')
                EXACT=('lag','window_size','step_size')
                rec['units_same'] = [c for c, t in bad if t == 'same' and not any(i in c for i in IGN) and c.split(':')[1] not in EXACT]
                rec['units_bad'] = [(c, t) for c, t in bad if t != 'same']
            except BaseException as e:
                rec['notes'].append(f'units rerun {type(e).__name__}: {str(e)[:150]}')
    if workers:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                r5 = fn(**{**kwb, 'n_workers': 2})
                ok, msg = df_equal(r.dataframe, r5.dataframe)
                if not ok:
                    rec['status'] = 'FAIL'; rec['notes'].append(f'n_workers=2 differs {msg}')
            except BaseException as e:
                rec['status'] = 'FAIL'; rec['notes'].append(f'workers {type(e).__name__}: {str(e)[:200]}')
    rec['time'] = round(time.time() - t0, 1)
    LOG.append(rec)
    print(rec['status'], label, rec['nrows'], rec['notes'], rec.get('units_bad'), rec.get('units_same'), flush=True)
    return r

def dump(name):
    with open(os.path.join(OUT, name + '.json'), 'w') as f:
        json.dump(LOG, f, indent=1, default=str)
