"""Probes for findings of the readers that the audit had set aside (a scratch script, run from the root of the
repository)."""
import warnings
import numpy as np
import neural_mi as nmi
from neural_mi.analysis import permutation as P

Q = dict(show_progress=False, verbose=False)
rng = np.random.default_rng(0)

print("E7. the block of a block shuffle, for one estimate and for pairs")
orig = P._window_rows
def spy(plan, settings):
    n = orig(plan, settings)
    print(f"      the block holds {n} row(s); X of the plan has the shape {tuple(np.asarray(plan.streams['x'].data).shape)}")
    return n
P._window_rows = spy
x = rng.normal(size=(400, 2)); y = rng.normal(size=(400, 2))
for kw in (dict(), dict(pairwise=True)):
    for stride in (1, 10):
        print(f"   transfer_entropy(history_window=9, stride={stride}{', pairwise=True' if kw else ''}), Training(use_random_window_offset=False)")
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            nmi.transfer_entropy(source=x, target=y, history_window=9, stride=stride, permutation=nmi.Permutation(n_permutations=1, shuffle_method='block'),
                                 estimator=nmi.Estimator('ksg'), training=nmi.Training(use_random_window_offset=False), seed=1, **Q, **kw)
P._window_rows = orig

print("F35. PCA with more components than channels")
from neural_mi import transforms as TR
z = rng.normal(size=(300, 3)); w = z + 0.5 * rng.normal(size=(300, 3))
with warnings.catch_warnings(record=True) as rec:
    warnings.simplefilter('always')
    r = nmi.mi(z, w, preprocessing=nmi.Preprocessing(channel_transform=TR.PCA(n_components=10)), estimator=nmi.Estimator('ksg'), **Q)
print("   estimate", round(r.estimate, 4), "| warnings that name PCA or components:", sum('pca' in str(m.message).lower() or 'component' in str(m.message).lower() for m in rec))
print("   the result records:", {k: v for k, v in (r.settings if hasattr(r, 'settings') else {}).items() if 'transform' in str(k)} if isinstance(getattr(r, 'settings', None), dict) else getattr(r, 'settings', None))

print("E16. the line of dimensionality() when no split has a reading")
from neural_mi.analysis import dimensionality as DM
print("   _dimensions(None) ->", repr(DM._dimensions(None)))

print("G29. compare() of results that draw different figures")
a = nmi.mi(z, w, estimator=nmi.Estimator('ksg'), **Q)
b = nmi.mi(z, w, estimator=nmi.Estimator('ksg'), sweep_grid={'n_neighbors': [3, 5]}, **Q)
print("   overlay of each:", a.view.get('overlay'), b.view.get('overlay'))
try:
    nmi.Results.compare([a, b], show=False)
    print("   runs")
except Exception as e:
    print("   STOPS", type(e).__name__, str(e)[:200])
