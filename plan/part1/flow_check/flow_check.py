"""Flow check of neural_mi as it is: agreement between routes, known answers, nulls, display.

Read-only on the repository. Every check prints one line: STATUS group name: detail.
"""
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import time
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import neural_mi as nmi
from neural_mi import (Conditional, Dimensionality, Interaction, Lag, Model, Output, Pairwise,
                       Precision, Processing, Rigorous, Training, Transfer)
from neural_mi.analysis.transfer import te_spec
from neural_mi.generators import generate_shared_latent_gaussian

warnings.simplefilter('ignore')
nmi.set_verbosity('ERROR')
LN2 = math.log(2)
ROWS, SCHEMA, KEPT = [], {}, {}
ONLY = set(sys.argv[1:])


def rec(group, name, status, detail, t0):
    ROWS.append(dict(group=group, name=name, status=status, detail=detail))
    print(f"{status:5} {group} {name}: {detail}  [{time.time() - t0:.1f}s]", flush=True)


def check(group, name):
    def deco(fn):
        if ONLY and group not in ONLY:
            return fn
        t0 = time.time()
        try:
            status, detail = fn()
        except Exception as exc:  # the table reports it
            status, detail = 'ERROR', f"{type(exc).__name__}: {str(exc)[:220]}"
        rec(group, name, status, detail, t0)
        return fn
    return deco


def note(r, label):
    """Remember the result's kind and columns, for the map and the display checks."""
    key = f"{label} -> mode={r.mode} quantity={r.params.get('quantity')}"
    SCHEMA[key] = sorted(map(str, r.dataframe.columns))
    KEPT[label] = r
    return r


def val(r, col='mi_mean', where=None):
    df = r.dataframe
    if where:
        for k, v in where.items():
            df = df[df[k] == v]
    for c in (col, 'mi_mean', 'mi'):
        if c in df.columns:
            return float(df[c].iloc[0])
    raise KeyError(f"no value column among {list(r.dataframe.columns)}")


def agree(a, b, tol=1e-6, names=('a', 'b')):
    ok = abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return ('PASS' if ok else 'FAIL'), f"{names[0]}={a:.6f} {names[1]}={b:.6f} diff={a - b:+.2e}"


def near(est, exact, rel=0.25, floor=0.05):
    ok = abs(est - exact) <= max(floor, rel * abs(exact))
    return ('PASS' if ok else 'FAIL'), f"estimate={est:.4f} exact={exact:.4f} bits"


# ---------------------------------------------------------------------------- data
data, oracle = generate_shared_latent_gaussian(T=3000, dims={'x': 1, 'y': 1, 'w': 1}, seed=1)
x, y, w = (np.asarray(data[k], dtype=np.float32) for k in ('x', 'y', 'w'))
xs, ys, ws = x[:800], y[:800], w[:800]
rng = np.random.default_rng(0)
xi, yi, wi = (rng.normal(size=(3000, 1)).astype(np.float32) for _ in range(3))

r_xy = np.corrcoef(x[:, 0], y[:, 0])[0, 1]
gauss_nats = -0.5 * math.log(1 - r_xy ** 2)
ex_raw = oracle.exact([('x', 0)], [('y', 0)])
EXACT_IN_NATS = abs(ex_raw - gauss_nats) < abs(ex_raw - gauss_nats / LN2)
print(f"INFO  oracle.exact returns {'nats' if EXACT_IN_NATS else 'bits'}: exact={ex_raw:.4f}, "
      f"sample Gaussian MI={gauss_nats:.4f} nats", flush=True)


def exact(A, B, C=()):
    v = oracle.exact(A, B, C)
    return v / LN2 if EXACT_IN_NATS else v


def past(name, K=2):
    return [(name, s) for s in range(-K, 0)]


FAST = dict(training=Training(n_epochs=3, batch_size=64), model=Model(embedding_dim=4, hidden_dim=16),
            seed=0, verbose=False, show_progress=False, device='cpu')
KSG = dict(estimator='ksg', seed=0, verbose=False, show_progress=False)
WIN = lambda n: Processing(x='continuous', x_params={'window_size': n})

# ---------------------------------------------------------------------------- A: two routes agree
base = {}


@check('A', 'same seed twice')
def _():
    base['est'] = val(note(nmi.run(xs, ys, **FAST), 'estimate'))
    return agree(base['est'], val(nmi.run(xs, ys, **FAST)))


@check('A', 'estimate vs sweep with one repeat')
def _():
    r = note(nmi.run(xs, ys, mode='sweep', sweep_grid={'run_id': [0]}, **FAST), 'sweep')
    return agree(base['est'], val(r), names=('estimate', 'sweep'))


@check('A', 'n_workers 1 vs 2')
def _():
    a = nmi.run(xs, ys, mode='sweep', sweep_grid={'run_id': [0, 1]}, n_workers=1, **FAST)
    b = nmi.run(xs, ys, mode='sweep', sweep_grid={'run_id': [0, 1]}, n_workers=2, **FAST)
    return agree(val(a), val(b), names=('1 worker', '2 workers'))


@check('A', 'rows given vs windows of one sample')
def _():
    return agree(base['est'], val(nmi.run(xs, ys, processing=WIN(1), **FAST)), names=('given', 'window=1'))


@check('A', 'block_mi vs run with a windowed Processing')
def _():
    a = val(note(nmi.block_mi(xs, ys, window_size=4, **FAST), 'block_mi'))
    base['win4'] = val(nmi.run(xs, ys, processing=WIN(4), **FAST))
    return agree(a, base['win4'], names=('block_mi', 'run'))


@check('A', 'lag at 0 vs estimate, windows of 4')
def _():
    r = note(nmi.run(xs, ys, mode='lag', lag=Lag(lag_range=[0]), processing=WIN(4), **FAST), 'lag')
    return agree(val(r), base['win4'], names=('lag 0', 'estimate'))


@check('A', 'grid over window_size vs separate calls')
def _():
    g = nmi.run(xs, ys, mode='sweep', sweep_grid={'window_size': [2, 4]}, processing=WIN(2), **FAST)
    two = val(nmi.run(xs, ys, processing=WIN(2), **FAST))
    s1, d1 = agree(val(g, where={'window_size': 2}), two, names=('grid w=2', 'call w=2'))
    s2, d2 = agree(val(g, where={'window_size': 4}), base['win4'], names=('grid w=4', 'call w=4'))
    return ('PASS' if s1 == s2 == 'PASS' else 'FAIL'), d1 + ' | ' + d2


@check('A', 'pairwise for one pair vs estimate')
def _():
    r = note(nmi.run(np.hstack([xs, ys]), mode='pairwise', **FAST), 'pairwise')
    return agree(val(r), base['est'], names=('pair (0,1)', 'estimate'))


@check('A', 'bits vs nats')
def _():
    n = val(nmi.run(xs, ys, output=Output(units='nats'), **FAST))
    return agree(base['est'], n / LN2, names=('bits', 'nats/ln2'))


@check('A', 'transfer_entropy vs offset_quantity with te_spec')
def _():
    base['te'] = note(nmi.transfer_entropy(xs, ys, history_window=2, **FAST), 'transfer_entropy')
    b = note(nmi.offset_quantity({'x': xs, 'y': ys}, te_spec(2), **FAST), 'offset_quantity(te_spec)')
    return agree(val(base['te']), val(b), names=("mode='transfer'", 'offsets'))


@check('A', 'conditional_transfer_entropy vs offset_quantity')
def _():
    a = note(nmi.conditional_transfer_entropy(xs, ys, ws, history_window=2, **FAST), 'conditional_te')
    b = nmi.offset_quantity({'x': xs, 'y': ys, 'w': ws}, te_spec(2, conditioned_on_w=True), **FAST)
    return agree(val(a), val(b), names=("mode='transfer'", 'offsets'))


@check('A', 'bidirectional forward value vs one direction')
def _():
    r = note(nmi.transfer_entropy(xs, ys, history_window=2, bidirectional=True, **FAST), 'te_bidirectional')
    return agree(val(r), val(base['te']), names=('bidirectional', 'forward only'))


@check('A', "mode='conditional' vs offset_quantity at offset 0")
def _():
    a = note(nmi.run(xs, ys, mode='conditional', conditional=Conditional(w_data=ws), **FAST), 'conditional')
    b = nmi.offset_quantity({'x': xs, 'y': ys, 'w': ws},
                            {'A': [('x', 0)], 'B': [('y', 0)], 'C': [('w', 0)]}, **FAST)
    return agree(val(a), val(b), names=('plan', 'offsets'))


@check('A', 'interaction_information vs mode=interaction')
def _():
    a = note(nmi.interaction_information(xs, ys, ws, **FAST), 'interaction')
    b = nmi.run(xs, ys, mode='interaction', interaction=Interaction(w_data=ws), **FAST)
    return agree(val(a), val(b), names=('function', 'mode'))


@check('A', 'named function with a list vs separate calls')
def _():
    g = note(nmi.active_information_storage(xs, k=[1, 2], **FAST), 'ais_list')
    one = val(note(nmi.active_information_storage(xs, k=1, **FAST), 'ais'))
    two = val(nmi.active_information_storage(xs, k=2, **FAST))
    s1, d1 = agree(val(g, where={'k': 1}), one, names=('list k=1', 'call k=1'))
    s2, d2 = agree(val(g, where={'k': 2}), two, names=('list k=2', 'call k=2'))
    return ('PASS' if s1 == s2 == 'PASS' else 'FAIL'), d1 + ' | ' + d2


@check('A', 'save and load')
def _():
    with tempfile.TemporaryDirectory() as d:
        path = KEPT['sweep'].save(os.path.join(d, 'r'))
        back = nmi.Results.load(path)
    same = back.dataframe.equals(KEPT['sweep'].dataframe)
    return ('PASS' if same else 'FAIL'), f"dataframe equal after load: {same}"


# ---------------------------------------------------------------------------- B: known answers, with KSG
@check('B', 'run(x, y)')
def _():
    return near(val(note(nmi.run(x, y, **KSG), 'estimate_ksg')), exact([('x', 0)], [('y', 0)]))


@check('B', 'instantaneous_mi')
def _():
    return near(val(nmi.instantaneous_mi(x, y, **KSG)), exact([('x', 0)], [('y', 0)]))


@check('B', 'active_information_storage k=2')
def _():
    return near(val(nmi.active_information_storage(x, k=2, **KSG)), exact(past('x'), [('x', 0)]))


@check('B', 'predictive_information k=2')
def _():
    return near(val(nmi.predictive_information(x, k=2, **KSG)), exact(past('x'), [('x', 0), ('x', 1)]))


@check('B', 'cross_predictive_information k=2')
def _():
    return near(val(nmi.cross_predictive_information(x, y, k=2, **KSG)), exact(past('x'), [('y', 0), ('y', 1)]))


@check('B', 'block_mi window=2')
def _():
    return near(val(nmi.block_mi(x, y, window_size=2, **KSG)),
                exact([('x', 0), ('x', 1)], [('y', 0), ('y', 1)]))


@check('B', 'transfer_entropy x to y')
def _():
    return near(val(nmi.transfer_entropy(x, y, history_window=2, **KSG)), exact(past('x'), [('y', 0)], past('y')))


@check('B', 'transfer_entropy y to x (arguments swapped)')
def _():
    return near(val(nmi.transfer_entropy(y, x, history_window=2, **KSG)), exact(past('y'), [('x', 0)], past('x')))


@check('B', 'transfer_entropy bidirectional, reverse column')
def _():
    r = nmi.transfer_entropy(x, y, history_window=2, bidirectional=True, **KSG)
    col = next((c for c in ('te_yx_mean', 'te_yx') if c in r.dataframe.columns), None)
    if col is None:
        return 'FAIL', f"no reverse column among {list(r.dataframe.columns)}"
    return near(float(r.dataframe[col].iloc[0]), exact(past('y'), [('x', 0)], past('x')))


@check('B', 'conditional_transfer_entropy')
def _():
    return near(val(nmi.conditional_transfer_entropy(x, y, w, history_window=2, **KSG)),
                exact(past('x'), [('y', 0)], past('y') + past('w')))


@check('B', 'instantaneous_exchange k=2')
def _():
    return near(val(nmi.instantaneous_exchange(x, y, k=2, **KSG)),
                exact([('x', 0)], [('y', 0)], past('x') + past('y')))


@check('B', 'directed_information_rate k=2')
def _():
    return near(val(nmi.directed_information_rate(x, y, k=2, **KSG)),
                exact([('x', s) for s in range(-2, 1)], [('y', 0)], past('y')))


@check('B', 'mi_rate h=2 half_width=1')
def _():
    return near(val(note(nmi.mi_rate(x, y, h=2, half_width=1, **KSG), 'mi_rate')),
                exact([('x', s) for s in (-1, 0, 1)], [('y', 0)], past('y')))


@check('B', "mode='conditional'")
def _():
    r = nmi.run(x, y, mode='conditional', conditional=Conditional(w_data=w), **KSG)
    return near(val(r), exact([('x', 0)], [('y', 0)], [('w', 0)]))


@check('B', "mode='interaction'")
def _():
    r = nmi.run(x, y, mode='interaction', interaction=Interaction(w_data=w), **KSG)
    ex = exact([('x', 0), ('w', 0)], [('y', 0)]) - exact([('x', 0)], [('y', 0)]) - exact([('w', 0)], [('y', 0)])
    return near(val(r), ex)


@check('B', "mode='lag' sign of the lag")
def _():
    r = note(nmi.run(x, y, mode='lag', lag=Lag(lag_range=[-2, -1, 0, 1, 2]), **KSG), 'lag_ksg')
    got = {int(l): float(v) for l, v in zip(r.dataframe['lag'], r.dataframe['mi_mean'])}
    conv = {'y later by lag': {l: exact([('x', 0)], [('y', l)]) for l in got},
            'x later by lag': {l: exact([('x', l)], [('y', 0)]) for l in got}}
    fits = {name: all(abs(got[l] - e[l]) <= max(0.05, 0.25 * abs(e[l])) for l in got) for name, e in conv.items()}
    shown = ' '.join(f"{l:+d}:{got[l]:.3f}" for l in sorted(got))
    exact_shown = ' '.join(f"{l:+d}:{conv['y later by lag'][l]:.3f}" for l in sorted(got))
    which = [n for n, ok in fits.items() if ok]
    return ('PASS' if which else 'FAIL'), f"got {shown} | exact if y later {exact_shown} | matches: {which}"


@check('B', "mode='pairwise' map")
def _():
    r = nmi.run(np.hstack([x, y, w]), mode='pairwise', **KSG)
    names = ['x', 'y', 'w']
    out, ok = [], True
    for _, row in r.dataframe.iterrows():
        i, j = int(row['ch_x']), int(row['ch_y'])
        e = exact([(names[i], 0)], [(names[j], 0)])
        ok &= abs(row['mi_mean'] - e) <= max(0.05, 0.25 * abs(e))
        out.append(f"({names[i]},{names[j]}) {row['mi_mean']:.3f}/{e:.3f}")
    return ('PASS' if ok else 'FAIL'), ' '.join(out)


# ---------------------------------------------------------------------------- C: nulls, with KSG
@check('C', 'independent signals give about zero')
def _():
    v = val(nmi.run(xi, yi, **KSG))
    return ('PASS' if abs(v) < 0.03 else 'FAIL'), f"MI={v:.4f} bits"


@check('C', 'transfer entropy between independent series')
def _():
    v = val(nmi.transfer_entropy(xi, yi, history_window=2, **KSG))
    return ('PASS' if abs(v) < 0.03 else 'FAIL'), f"TE={v:.4f} bits"


@check('C', 'conditioning on an independent signal changes nothing')
def _():
    a = val(nmi.run(x, y, **KSG))
    b = val(nmi.run(x, y, mode='conditional', conditional=Conditional(w_data=wi), **KSG))
    return ('PASS' if abs(a - b) < 0.05 else 'FAIL'), f"I(X;Y)={a:.4f} I(X;Y|W)={b:.4f} bits"


@check('C', 'interaction with an independent signal is about zero')
def _():
    v = val(nmi.run(x, y, mode='interaction', interaction=Interaction(w_data=wi), **KSG))
    return ('PASS' if abs(v) < 0.05 else 'FAIL'), f"II={v:.4f} bits"


# ---------------------------------------------------------------------------- D: more kinds of result
@check('D', "mode='rigorous' runs")
def _():
    r = note(nmi.run(xs, ys, mode='rigorous', rigorous=Rigorous(gamma_range=range(1, 4)), **FAST), 'rigorous')
    return 'PASS', f"mi_mean={val(r):.4f}"


@check('D', 'rigorous on a difference quantity runs')
def _():
    r = note(nmi.run(xs, ys, mode='conditional',
                     conditional=Conditional(w_data=ws, rigorous=True, gamma_range=range(1, 4)), **FAST),
             'conditional_rigorous')
    return 'PASS', f"mi_mean={val(r):.4f}"


@check('D', "mode='dimensionality' runs")
def _():
    big, _o = generate_shared_latent_gaussian(T=800, dims={'x': 4, 'y': 4}, seed=3)
    r = note(nmi.run(np.asarray(big['x'], dtype=np.float32), np.asarray(big['y'], dtype=np.float32),
                     mode='dimensionality', dimensionality=Dimensionality(embedding_dims=[1, 2], n_restarts=1),
                     **FAST), 'dimensionality')
    return 'PASS', f"rows={len(r.dataframe)}"


@check('D', 'permutation test runs')
def _():
    r = note(nmi.run(xs, ys, permutation_test=True, n_permutations=3, **FAST), 'permutation')
    p = r.dataframe['p_value'].iloc[0] if 'p_value' in r.dataframe.columns else None
    return ('PASS' if p is not None else 'FAIL'), f"p_value={p}"


@check('D', 'summary and plot of every kind of result')
def _():
    out, bad = [], []
    for label, r in KEPT.items():
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                r.summary()
            first = [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()][:2]
        except Exception as exc:
            bad.append(f"{label}.summary {type(exc).__name__}: {str(exc)[:80]}"); first = ['-']
        try:
            ax = r.plot()
            axes = ax if hasattr(ax, 'get_title') else plt.gcf().axes[0]
            title = axes.get_title() if hasattr(axes, 'get_title') else ''
        except Exception as exc:
            bad.append(f"{label}.plot {type(exc).__name__}: {str(exc)[:80]}"); title = '-'
        plt.close('all')
        out.append(f"{label}: {' / '.join(first)[:70]} | plot title: {title[:40]!r}")
    print('\n'.join('      ' + o for o in out), flush=True)
    return ('PASS' if not bad else 'FAIL'), ('; '.join(bad) or f"{len(KEPT)} kinds summarised and drawn")


here = os.path.dirname(os.path.abspath(__file__))
json.dump(dict(rows=ROWS, schema=SCHEMA), open(os.path.join(here, 'flow_check_results.json'), 'w'), indent=1)
counts = {s: sum(r['status'] == s for r in ROWS) for s in ('PASS', 'FAIL', 'ERROR')}
print(f"TOTAL {counts}", flush=True)
