"""Probes of the audit before the release for the findings on the results and the figures (a scratch script, run
from the root of the repository). Each part prints what the library returns."""
import warnings, io, contextlib, os, tempfile, json
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import neural_mi as nmi
warnings.simplefilter('ignore')

def attempt(label, f):
    try:
        out = f()
        print(f"   {label}: {out}")
        return out
    except Exception as e:
        print(f"   {label}: STOPS {type(e).__name__}: {' '.join(str(e).split())[:260]}")

def warned(f):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try: r = f()
        except Exception as e:
            r = None; print('   STOPS:', type(e).__name__, ' '.join(str(e).split())[:300])
    return r, [' '.join(str(w.message).split()) for w in rec]

rng = np.random.default_rng(0)
x = rng.standard_normal((300, 3)); x[:, 1] += x[:, 0]; y = x + rng.standard_normal((300, 3))
e = nmi.Estimator('ksg')
t = nmi.Training(max_epochs=2, batch_size=64)
Q = dict(show_progress=False, verbose=False)

print("E0. the heatmap of pairs between x and y")
p = nmi.mi(x, y, estimator=e, pairwise=[(0, 0), (1, 1)], seed=0, **Q)
print("   estimate_matrix:", np.round(p.details[0]['estimate_matrix'], 3).tolist())
ax = p.plot(show=False); print("   numbers written in the cells:", [c.get_text() for c in ax.texts]); plt.close('all')
p1 = nmi.mi(x[:, :1], y[:, :1], estimator=e, pairwise=True, seed=0, **Q)
print("   one channel each, estimate_matrix:", np.round(p1.details[0]['estimate_matrix'], 3).tolist())
ax = p1.plot(show=False); print("   numbers written in the cells:", [c.get_text() for c in ax.texts]); plt.close('all')

print("E1-E3. compare() and plot(units=...)")
a = nmi.mi(x, y, estimator=e, lag=[0, 1, 2], seed=0, **Q)
b = nmi.mi(x, y, estimator=e, lag=[0, 1, 2], seed=1, output=nmi.Output(units='nats'), **Q)
shown = []
real_show = plt.show
plt.show = lambda *args, **kw: shown.append(1)
ax = nmi.Results.compare([a, b], show=False)
print("   compare([a, b], show=False) called plt.show", len(shown), "times")
print("   a is in", a.settings['units'], np.round(a.dataframe.estimate_mean, 3).tolist(), "| b is in", b.settings['units'], np.round(b.dataframe.estimate_mean, 3).tolist())
print("   compare: axis label", repr(ax.get_ylabel()), "| lines", [np.round(l.get_ydata(), 3).tolist() for l in ax.lines])
plt.close('all')
ax = a.plot(units='nats', show=False)
print("   a.plot(units='nats'): axis label", repr(ax.get_ylabel()), "| line", np.round(ax.lines[0].get_ydata(), 3).tolist())
plt.show = real_show; plt.close('all')

print("E4. Results.best of a result with pairs and of dimensionality()")
q = nmi.mi(x, pairwise=True, estimator=e, seed=0, **Q)
attempt("columns of best (pairwise)", lambda: (len(q.best), [c for c in q.best.columns if c in ('channel_x', 'channel_y', 'config_id')]))
attempt("columns of dataframe (pairwise)", lambda: [c for c in q.dataframe.columns if c in ('channel_x', 'channel_y', 'config_id')])
x4 = rng.standard_normal((200, 4)); y4 = x4 + rng.standard_normal((200, 4))
d = nmi.dimensionality(x4, embedding_dims=[2, 4], n_restarts=1, n_channel_splits=2, training=nmi.Training(max_epochs=2, batch_size=32), device='cpu', seed=0, **Q)
attempt("columns of best (dimensionality)", lambda: (len(d.best), [c for c in d.best.columns if c in ('channel_split_id', 'embedding_dim', 'config_id')]))
attempt("columns of dataframe (dimensionality)", lambda: [c for c in d.dataframe.columns if c in ('channel_split_id', 'embedding_dim', 'config_id')])

print("E5. compare() of a result with pairs over lag=[0, 1]")
al = nmi.mi(x, pairwise=True, lag=[0, 1], estimator=e, seed=0, **Q)
attempt("x of the first line", lambda: list(nmi.Results.compare([al, al], show=False).lines[0].get_xdata())); plt.close('all')

print("E6. the band of a rigorous result over a lag, in plot() and in compare()")
r = nmi.mi(x, y, lag=[0, 1], estimator=e, seed=0, rigorous=True, **Q)
print("  ", r.dataframe[['lag', 'estimate_mean', 'estimate_std', 'estimate_error']].round(4).to_dict('records'))
attempt("bands in plot()", lambda: len(r.plot(show=False).collections)); plt.close('all')
attempt("bands in compare()", lambda: sum(len(c.get_paths()) for c in nmi.Results.compare([r, r], show=False).collections)); plt.close('all')

print("E7. keywords that plot() of one configuration does not read")
c = nmi.mi(x, y, training=t, seed=0, device='cpu', **Q)
res, ws = warned(lambda: c.plot(show=False, colour='red', linewidth=9, kind='heatmap', nonsense=1)); plt.close('all')
print("   runs:", res is not None, "| warnings:", len(ws))

print("E8. plot(title=...) and plot(ax=..., figsize=...)")
attempt("a.plot(title='T') on a result over lag", lambda: a.plot(title='T', show=False).get_title()); plt.close('all')
attempt("r.plot(title='T') on a rigorous result of one configuration", lambda: nmi.mi(x, y, estimator=e, seed=0, rigorous=True, **Q).plot(title='T', show=False).get_title()); plt.close('all')
g2 = nmi.mi(x, y, training=t, seed=0, device='cpu', sweep_grid={'hidden_dim': [16, 8]}, **Q)
attempt("plot(ax=ax, figsize=(3, 3))", lambda: g2.plot(ax=plt.subplots()[1], figsize=(3, 3), show=False) is not None); plt.close('all')

print("E9-E10. plot() of a grid over a setting whose values are lists, None, or not sorted")
attempt("sweep_grid={'hidden_dim': [[16], [16, 16]]}", lambda: nmi.mi(x, y, training=t, seed=0, device='cpu', sweep_grid={'hidden_dim': [[16], [16, 16]]}, **Q).plot(show=False) is not None); plt.close('all')
attempt("sweep_grid={'norm_layer': [None, 'layer']}", lambda: nmi.mi(x, y, training=t, seed=0, device='cpu', sweep_grid={'norm_layer': [None, 'layer']}, **Q).plot(show=False) is not None); plt.close('all')
attempt("sweep_grid={'hidden_dim': [16, 4, 8]}: x of the line", lambda: list(nmi.mi(x, y, training=t, seed=0, device='cpu', sweep_grid={'hidden_dim': [16, 4, 8]}, **Q).plot(show=False).lines[0].get_xdata())); plt.close('all')

print("E11-E14. animate()")
m = nmi.mi(x, y, training=t, seed=0, device='cpu', output=nmi.Output(track_embeddings=True), **Q)
res, ws = warned(lambda: m.animate(show=False, panels=['mi', 'spectrm', 'spectral_metrics', 'spectrum']))
print("   panels=['mi', 'spectrm', 'spectral_metrics', 'spectrum']: axes", None if res is None else [ax.get_title() for ax in res._fig.axes], "| warnings:", [w[:120] for w in ws]); plt.close('all')
m2 = nmi.mi(x, y, training=t, seed=0, device='cpu', output=nmi.Output(track_embeddings=True), model=nmi.Model(embedding_dim=2), **Q)
attempt("embedding_dim=2, reduction='pac': label of the x axis", lambda: m2.animate(show=False, panels=['embeddings'], reduction_method='pac')._fig.axes[0].get_xlabel()); plt.close('all')
attempt("plot_embeddings on 2 columns: label of the x axis", lambda: nmi.visualize.plot_embeddings(x[:, :2], show=False).get_xlabel()); plt.close('all')
attempt("animate(n_components=4)", lambda: m.animate(show=False, panels=['embeddings'], n_components=4) is not None); plt.close('all')
x7 = rng.standard_normal((700, 3)); y7 = x7 + rng.standard_normal((700, 3))
m7 = nmi.mi(x7, y7, training=t, seed=0, device='cpu', output=nmi.Output(track_embeddings=True), **Q)
attempt("animate(embedding_labels=one label for each of the 700 rows)", lambda: m7.animate(show=False, panels=['embeddings'], embedding_labels=(x7[:, 0] > 0).astype(int)) is not None); plt.close('all')

print("E16. plot_embeddings(method='tsne') with the number of iterations")
for kw in ({'max_iter': 300}, {'n_iter': 300}):
    attempt(str(kw), lambda: nmi.visualize.plot_embeddings(rng.standard_normal((60, 5)), reduction_method='tsne', show=False, **kw) is not None); plt.close('all')

print("E17, E20, E21. summary()")
buf = io.StringIO()
with contextlib.redirect_stdout(buf): q.summary()
print("   pairs of one signal:", [l.strip() for l in buf.getvalue().split('\n') if 'matrix' in l.lower()], "| matrix", np.round(q.details[0]['estimate_matrix'], 3).tolist())
cp = nmi.coding_precision(x4, y4, corruption_levels=[0.1, 1.0], n_noise_draws=2, training=nmi.Training(max_epochs=2, batch_size=32), seed=0, device='cpu', **Q)
buf = io.StringIO()
with contextlib.redirect_stdout(buf): cp.summary()
print("   coding_precision, one configuration:", [l.strip() for l in buf.getvalue().split('\n') if 'MI' in l or 'recision' in l])
cg = nmi.coding_precision(x4, y4, corruption_levels=[0.1, 1.0], n_noise_draws=2, training=nmi.Training(max_epochs=2, batch_size=32), seed=0, device='cpu', sweep_grid={'hidden_dim': [8, 16]}, **Q)
buf = io.StringIO()
with contextlib.redirect_stdout(buf): cg.summary()
print("   coding_precision, a grid of two:", [l.strip() for l in buf.getvalue().split('\n') if l.strip()])

print("E18. the warning of few samples")
xs = rng.standard_normal((80, 4))
_, ws = warned(lambda: nmi.dimensionality(xs, embedding_dims=[2], n_restarts=1, n_channel_splits=1, training=nmi.Training(max_epochs=1, batch_size=32), device='cpu', seed=0, **Q))
print("   dimensionality():", [w[:330] for w in ws if 'rigorous' in w][:1])
_, ws = warned(lambda: nmi.mi(xs, xs + rng.standard_normal((80, 4)), estimator=e, rigorous=True, seed=0, **Q))
print("   mi(..., rigorous=True):", [w[:330] for w in ws if 'rigorous=True' in w][:1])

print("E44. to_json of a result with one repeat")
path = os.path.join(tempfile.mkdtemp(dir='/private/tmp/claude-505/s/376931306150/scratchpad/audit/verify'), 'r.json')
one = nmi.mi(x, y, estimator=e, seed=0, **Q); one.to_json(path)
text = open(path).read()
print("   the file holds the word NaN:", 'NaN' in text)
try:
    json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))); print("   a strict JSON reader reads it")
except ValueError as err:
    print("   a strict JSON reader stops at:", err)
