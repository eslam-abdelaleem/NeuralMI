"""Probes of the audit before the release for the findings on the training and the generators (a scratch script,
run from the root of the repository). Each part prints what the library returns."""
import warnings
import numpy as np, torch
import neural_mi as nmi

Q = dict(show_progress=False, verbose=False)

def run(label, f, keep=None):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try:
            r = f(); print(f"   {label}: " + (r if isinstance(r, str) else 'runs'))
        except Exception as e:
            r = None; print(f"   {label}: STOPS {type(e).__name__}: {' '.join(str(e).split())[:300]}")
    texts = [' '.join(str(w.message).split()) for w in rec]
    for t in texts:
        if keep is not None and any(k in t for k in keep): print('      WARNS:', t[:300])
    return r, texts

g = np.random.default_rng(0)

print("T8, T7. the blocked split")
from neural_mi.training.split import create_blocked_split
last = sum(99 in create_blocked_split(100, 0.9, 5, np.random.RandomState(s), 0.0)[1] for s in range(3000))
first = sum(0 in create_blocked_split(100, 0.9, 5, np.random.RandomState(s), 0.0)[1] for s in range(3000))
print(f"   create_blocked_split(100, 0.9, 5) over 3000 seeds: the last row is held out {last} times, the first row {first} times")
xs = g.normal(size=(100, 2)); ys = xs + 0.5 * g.normal(size=(100, 2))
run("nmi.mi on 100 rows with Split(train_fraction=0.2, n_test_blocks=60)", lambda: f"{nmi.mi(xs, ys, split=nmi.Split(train_fraction=0.2, n_test_blocks=60), training=nmi.Training(max_epochs=2), seed=0, device='cpu', **Q).estimate:.3f}")

print("T2. a last batch of one row with an estimator other than InfoNCE")
x = g.normal(size=(144, 2)); y = x + 0.5 * g.normal(size=(144, 2))
for est in ('smile', 'infonce'):
    for n in (144, 143):
        run(f"Estimator('{est}') on {n} rows, random split", lambda: f"estimate {nmi.mi(x[:n], y[:n], estimator=nmi.Estimator(est), split=nmi.Split(split_method='random'), training=nmi.Training(max_epochs=8), seed=0, device='cpu', **Q).estimate}")

print("T3. Training(scheduler=...) with the name 'plateau' and with the class of torch")
from neural_mi.training.optim import build_optimizer_and_scheduler
from neural_mi.training.trainer import _step_scheduler
for sch in ('plateau', torch.optim.lr_scheduler.ReduceLROnPlateau):
    net = torch.nn.Linear(2, 2)
    opt, s = build_optimizer_and_scheduler({'learning_rate': 1e-3, 'max_epochs': 100, 'scheduler': sch}, net)
    for e in range(60): _step_scheduler(s, 0.05 * e)          # a held-out MI that rises at every epoch
    print(f"   {sch if isinstance(sch, str) else 'the class'}: mode {s.mode}, learning rate after 60 rising epochs {opt.param_groups[0]['lr']:.1e}")

print("T0. coding_precision with Evaluation(peak_fraction=0.5)")
x6 = g.normal(size=(600, 4)).astype('float32'); y6 = (x6 + 0.3 * g.normal(size=(600, 4))).astype('float32')
for pf in (1.0, 0.5):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = nmi.coding_precision(x6, y6, corruption_levels=[0.5], corruption_method='rounding', threshold_fraction=0.9, evaluation=nmi.Evaluation(peak_fraction=pf),
                                 training=nmi.Training(max_epochs=40, learning_rate=0.005), split=nmi.Split(split_method='random'), seed=0, device='cpu', **Q)
    d = r.details[0]
    print(f"   peak_fraction={pf}: baseline_mi {d.get('baseline_mi'):.3f} | threshold_mi {d.get('threshold_mi'):.3f} | the row at level 0: {r.dataframe[r.dataframe.corruption_level == 0]['estimate_mean'].round(3).tolist()} | at level 0.5: {r.dataframe[r.dataframe.corruption_level == 0.5]['estimate_mean'].round(3).tolist()}")

print("T14. the warning of a ceiling with Estimator('smile')")
x4 = g.normal(size=(400, 6)); y4 = x4 + 0.05 * g.normal(size=(400, 6))
r, texts = run("smile on 400 rows", lambda: f"estimate {nmi.mi(x4, y4, estimator=nmi.Estimator('smile'), split=nmi.Split(split_method='random'), training=nmi.Training(max_epochs=60, learning_rate=0.005), seed=0, device='cpu', **Q).estimate:.3f}", keep=['ceiling'])

print("T6. a random split of windows that move")
xw = g.normal(size=(3000, 1)); yw = xw + 0.5 * g.normal(size=(3000, 1))
for label, split in (("random", nmi.Split(split_method='random')), ("blocked, split_gap_fraction=0", nmi.Split(split_gap_fraction=0.0))):
    _, texts = run(f"window_size=10, {label}", lambda: nmi.mi(xw, yw, window_size=10, split=split, training=nmi.Training(max_epochs=1), seed=0, device='cpu', **Q) and 'runs')
    print("      warnings that name shared samples:", sum('share' in t for t in texts))

print("T10-T12. augmentations")
from neural_mi.training.augmentations import check_augmentations
img = g.normal(size=(200, 1, 6, 10)).astype('float32'); sq = g.normal(size=(200, 1, 4, 4)).astype('float32')
M = nmi.Model(encoder='cnn2d', hidden_dim=8, embedding_dim=4)
run("random_rotation_90 on rows (200, 1, 6, 10)", lambda: nmi.mi(img, img + 0.1, model=M, training=nmi.Training(max_epochs=3, augmentation_params={'random_rotation_90': True}), seed=0, device='cpu', **Q) and 'runs')
run("random_crop with its default padding of 4 on rows (200, 1, 4, 4)", lambda: nmi.mi(sq, sq + 0.1, model=M, training=nmi.Training(max_epochs=2, augmentation_params={'random_crop': True}), seed=0, device='cpu', **Q) and 'runs')
run("gaussian_blur with kernel_size=4", lambda: nmi.mi(img, img + 0.1, model=M, training=nmi.Training(max_epochs=1, augmentation_params={'gaussian_blur': {'kernel_size': 4}}), seed=0, device='cpu', **Q) and 'runs', keep=['kernel'])

print("T13. Output(embedding_whitening_method=None)")
from neural_mi.training.spectrum import cross_covariance_svd
zx = torch.tensor(g.normal(size=(300, 3)) * [20.0, 5.0, 1.0]); zy = zx + torch.tensor(g.normal(size=(300, 3)))
for wm in (None, 'std', 'none'):
    try:
        out = cross_covariance_svd(zx, zy, wm)
        sv = out[1] if isinstance(out, tuple) else out
        print(f"   whitening={wm!r}: singular values {np.round(np.asarray(sv.detach() if hasattr(sv, 'detach') else sv, dtype=float)[:3], 3).tolist()}")
    except Exception as e:
        print(f"   whitening={wm!r}: STOPS {type(e).__name__}: {str(e)[:200]}")

print("T20. Training(use_mixed_precision=True) on the CPU")
_, texts = run("use_mixed_precision=True, device='cpu'", lambda: nmi.mi(xs, ys, training=nmi.Training(max_epochs=1, use_mixed_precision=True), seed=0, device='cpu', **Q) and 'runs')
print("      warnings that name the setting:", sum('mixed' in t for t in texts))

print("T1, T5, T22, T23. generators")
from neural_mi import generators as G
for noise in (1e-2, 1e-4, 2e-5, 1e-5, 1e-6):
    run(f"generate_xor_pair(10, noise={noise:g}): exact value", lambda: f"{float(G.generate_xor_pair(10, noise=noise)[2]):.3f} bits")
run("generate_nonlinear_from_latent(5, 2, 3, 1.0, seed=None)", lambda: G.generate_nonlinear_from_latent(5, 2, 3, 1.0, seed=None) and 'runs')
run("generate_correlated_gaussians(10, 2, -1.0)", lambda: G.generate_correlated_gaussians(10, 2, -1.0) and 'runs')
