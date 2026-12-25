"""Second set of probes for the findings on the results and the figures (a scratch script)."""
import warnings, io, contextlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import neural_mi as nmi
warnings.simplefilter('ignore')
rng = np.random.default_rng(0)
x = rng.standard_normal((300, 3)); x[:, 1] += x[:, 0]; y = x + rng.standard_normal((300, 3))
e = nmi.Estimator('ksg'); Q = dict(show_progress=False, verbose=False)
t = nmi.Training(max_epochs=2, batch_size=64)

print("E4. best of a result with pairs from a trained network")
r = nmi.mi(x, y, pairwise=True, training=t, seed=0, device='cpu', **Q)
print("   rows:", len(r.best), "| columns:", list(r.best.columns))

print("E17. summary() of one estimated pair of three channels")
q = nmi.mi(x, pairwise=[(0, 1)], estimator=e, seed=0, **Q)
buf = io.StringIO()
with contextlib.redirect_stdout(buf): q.summary()
print("   matrix:", np.round(q.details[0]['estimate_matrix'], 3).tolist())
print("  ", [l.strip() for l in buf.getvalue().split('\n') if 'matrix' in l.lower()])

print("E20. summary() of coding_precision over a grid of two configurations")
x4 = rng.standard_normal((200, 4)); y4 = x4 + rng.standard_normal((200, 4))
cg = nmi.coding_precision(x4, y4, corruption_levels=[0.1, 1.0], n_noise_draws=2, training=nmi.Training(max_epochs=2, batch_size=32), seed=0, device='cpu', sweep_grid={'hidden_dim': [8, 16]}, **Q)
buf = io.StringIO()
with contextlib.redirect_stdout(buf): cg.summary()
for l in buf.getvalue().split('\n'):
    if l.strip() and '──' not in l: print("   |", l.rstrip()[:200])

print("E18. the last sentences of the warning of few rows, from dimensionality()")
xs = rng.standard_normal((80, 4))
with warnings.catch_warnings(record=True) as rec:
    warnings.simplefilter('always')
    nmi.dimensionality(xs, embedding_dims=[2], n_restarts=1, n_channel_splits=1, training=nmi.Training(max_epochs=1, batch_size=32), device='cpu', seed=0, **Q)
for w in rec:
    text = ' '.join(str(w.message).split())
    if 'rows reach the estimator' in text: print("   ...", text[-330:])
import inspect
print("   dimensionality takes rigorous:", 'rigorous' in inspect.signature(nmi.dimensionality).parameters, "| coding_precision takes rigorous:", 'rigorous' in inspect.signature(nmi.coding_precision).parameters)
