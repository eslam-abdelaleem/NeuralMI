"""Second set of probes for the findings on the training and the generators (a scratch script, run from the root
of the repository)."""
import warnings, inspect
import numpy as np, torch
import neural_mi as nmi

Q = dict(show_progress=False, verbose=False)
g = np.random.default_rng(0)

def run(label, f, keep=None):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try:
            r = f(); print(f"   {label}: " + (r if isinstance(r, str) else 'runs'))
        except Exception as e:
            r = None; print(f"   {label}: STOPS {type(e).__name__}: {' '.join(str(e).split())[:300]}")
    texts = [' '.join(str(w.message).split()) for w in rec]
    for t in texts:
        if keep is not None and any(k in t for k in keep): print('      WARNS:', t[:380])
    return r, texts

print("T2. the result and the warnings of Estimator('smile') on 144 rows")
x = g.normal(size=(144, 2)); y = x + 0.5 * g.normal(size=(144, 2))
with warnings.catch_warnings(record=True) as rec:
    warnings.simplefilter('always')
    r = nmi.mi(x, y, estimator=nmi.Estimator('smile'), split=nmi.Split(split_method='random'), training=nmi.Training(max_epochs=8), seed=0, device='cpu', **Q)
print("   estimate:", r.estimate, "| training rows:", r.details[0].get('n_train') if hasattr(r, 'details') else None)
for t in sorted({' '.join(str(w.message).split())[:330] for w in rec}):
    if 'NaN' in t or 'failed' in t or 'batch' in t: print("   WARNS:", t)
from neural_mi.estimators.bounds import smile_lower_bound, tuba_lower_bound, nwj_lower_bound, infonce_lower_bound
one = torch.tensor([[0.3]], requires_grad=True)
for f in (smile_lower_bound, tuba_lower_bound, nwj_lower_bound, infonce_lower_bound):
    try: print(f"   {f.__name__} on a matrix of one score: {float(f(one))}")
    except Exception as e: print(f"   {f.__name__} on a matrix of one score: STOPS {type(e).__name__}: {str(e)[:120]}")

print("T13. the whitening of the embeddings")
from neural_mi.training.spectrum import cross_covariance_svd
zx = g.normal(size=(300, 3)) * [20.0, 5.0, 1.0]; zy = zx + g.normal(size=(300, 3))
for wm in (None, 'std', 'none'):
    out = cross_covariance_svd(zx, zy, whitening=wm)
    key = [k for k in out if 'sing' in k.lower() or k in ('S', 's')]
    print(f"   whitening={wm!r}: keys {list(out)[:5]} | {key[0] if key else '?'} = {np.round(np.asarray(out[key[0]], dtype=float)[:3], 3).tolist() if key else None}")
xs = g.normal(size=(300, 4)).astype('float32'); ys = (xs + 0.3 * g.normal(size=(300, 4))).astype('float32')
for wm in (None, 'std', 'none'):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = nmi.mi(xs, ys, training=nmi.Training(max_epochs=5), output=nmi.Output(embedding_whitening_method=wm), seed=0, device='cpu', **Q)
    d = r.repeats.iloc[0]
    print(f"   Output(embedding_whitening_method={wm!r}): participation_ratio_singular {d.get('participation_ratio_singular'):.4f} | the result records {r.params.get('embedding_whitening_method') if hasattr(r, 'params') else '?'!r}")

print("T17. an epoch whose held-out value is NaN and Training(patience=1)")
from neural_mi.training import trainer as T
src = inspect.getsource(T.Trainer.train)
print("   the branch of the loop: 'if not np.isnan(smoothed_nats) and (...)' then 'else: no_improve += 1' ->", "'no_improve += 1'" in src.replace('"', "'") or 'no_improve += 1' in src)

print("T10. gaussian_blur with an even kernel")
from neural_mi.training import augmentations as A
names = [n for n in dir(A) if 'blur' in n.lower()]
print("   functions:", names)
img = torch.tensor(g.normal(size=(4, 1, 12, 12)), dtype=torch.float32)
try:
    f = getattr(A, names[0])
    sig = inspect.signature(f); print("   signature:", sig)
    torch.manual_seed(0); a4 = f(img, kernel_size=4, sigma=(1.0, 1.0)) if 'sigma' in sig.parameters else f(img, 4)
    torch.manual_seed(0); a5 = f(img, kernel_size=5, sigma=(1.0, 1.0)) if 'sigma' in sig.parameters else f(img, 5)
    print("   kernel_size=4 and kernel_size=5 give the same rows:", bool(torch.allclose(a4, a5)))
except Exception as e:
    print("   STOPS", type(e).__name__, str(e)[:200])

print("T5, T24, T26. generators")
from neural_mi import generators as G
print("   names of the oracle:", [n for n in dir(G) if not n.startswith('_')][:40])
