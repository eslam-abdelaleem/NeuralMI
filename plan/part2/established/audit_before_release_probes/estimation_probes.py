"""Probes of the audit before the release for the findings on the analyses (a scratch script, run from the root of
the repository). Each part prints what the library returns."""
import warnings
import numpy as np
import neural_mi as nmi

Q = dict(show_progress=False, verbose=False)

def run(f, keep=None, show=True):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try: r = f()
        except Exception as e:
            r = None; print('   STOPS:', type(e).__name__, ' '.join(str(e).split())[:300])
    texts = [' '.join(str(w.message).split()) for w in rec]
    if show:
        for t in texts:
            if keep is None or any(k in t for k in keep): print('   WARNS:', t[:300])
    return r, texts

rng = np.random.default_rng(0)
ksg = nmi.Estimator('ksg')

print("S1. coding_precision with threshold_fraction=[0.5, 0.9]")
x = rng.normal(size=(600, 3)); y = x + 0.3 * rng.normal(size=(600, 3))
r, _ = run(lambda: nmi.coding_precision(x, y, corruption_levels=[0.1, 0.5, 1.0, 2.0, 4.0], threshold_fraction=[0.5, 0.9], n_noise_draws=2,
                                       training=nmi.Training(max_epochs=15, batch_size=64), seed=0, device='cpu', **Q), show=False)
d = r.details[0]
print("   keys of the details:", sorted(k for k in d if 'precision' in k or 'threshold' in k))
print("   threshold_mi", d.get('threshold_mi'), "| baseline_mi", d.get('baseline_mi'), "| ratio threshold_mi / baseline_mi:", None if not d.get('baseline_mi') else round(d['threshold_mi'] / d['baseline_mi'], 3))
print("   coding_precision", d.get('coding_precision'), "| by ratio:", {k: v for k, v in d.items() if isinstance(v, dict) and 'precision' in k})

print("S2. transfer entropy from channel 1 to channel 0 under a lag (channel 1 drives channel 0 after 3 samples)")
z = rng.normal(size=(600, 2)); z[3:, 0] += 2 * z[:-3, 1]
kw = dict(history_window=2, estimator=ksg, seed=1, **Q)
for lag in (1, -1):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a = nmi.transfer_entropy(z, pairwise=True, both_directions=True, lag=lag, **kw).details[0]['estimate_matrix'][1, 0]
        b = nmi.transfer_entropy(z, pairwise=[(1, 0)], lag=lag, **kw).details[0]['estimate_matrix'][1, 0]
        c = nmi.transfer_entropy(source=z[:, [1]], target=z[:, [0]], lag=lag, **kw).estimate
    print(f"   lag={lag}: pairwise=True, both_directions=True gives {a:.3f} | pairwise=[(1, 0)] gives {b:.3f} | source=channel 1, target=channel 0 gives {c:.3f}")

print("S3. active_information_storage on a signal with a pause, history_window=[1, 40]")
t = np.concatenate([np.arange(0, 400), np.arange(600, 1000)]).astype(float)
s = rng.normal(size=(len(t), 1))
for eq in (False, True):
    r, texts = run(lambda: nmi.active_information_storage(nmi.Continuous(s, timestamps=t), history_window=[1, 40], estimator=ksg, equalize_rows=eq, seed=1, **Q), show=False)
    cols = [c for c in ('history_window', 'n_windows_built', 'n_windows_retained', 'retained_window_fraction') if c in r.repeats.columns]
    print(f"   equalize_rows={eq}:", r.repeats[cols].round(3).to_dict('records'), "| warnings that name dropped rows:", sum('dropped' in w for w in texts))

print("S4. transfer_entropy on two signals with a pause, with and without pairs")
t2 = np.concatenate([np.arange(0, 30), np.arange(400, 430)]).astype(float)
a2 = rng.normal(size=(len(t2), 2)); b2 = rng.normal(size=(len(t2), 2))
for pw in (False, True):
    r, texts = run(lambda: nmi.transfer_entropy(source=nmi.Continuous(a2, timestamps=t2), target=nmi.Continuous(b2, timestamps=t2), history_window=5, pairwise=pw, estimator=ksg, seed=1, **Q), show=False)
    print(f"   pairwise={pw}: warnings", [w[:90] for w in texts if 'dropped' in w or 'rows reach' in w], "| has retained_window_fraction:", 'retained_window_fraction' in r.repeats.columns)

print("S5. a permutation test with two repeats on strongly dependent data")
xp = rng.normal(size=(600, 3)).astype('float32'); yp = (xp + 0.2 * rng.normal(size=xp.shape)).astype('float32')
r, texts = run(lambda: nmi.mi(xp, yp, n_repeats=2, permutation=nmi.Permutation(n_permutations=4), training=nmi.Training(max_epochs=25, patience=25, learning_rate=1e-2, batch_size=64),
                              model=nmi.Model(hidden_dim=16, embedding_dim=4), seed=1, device='cpu', **Q), show=False)
print("   the estimates of the two repeats:", r.repeats['estimate'].round(3).tolist())
print("   warnings on a repeat that produced nothing:", [w[:170] for w in texts if 'produced nothing' in w])

print("S6. dimensionality on an image that is one pixel high")
img = rng.normal(size=(300, 1, 1, 8)).astype('float32')
for method in ('diagonal', 'horizontal'):
    r, _ = run(lambda: nmi.dimensionality(img, channel_split_method=method, embedding_dims=[1], reference_dim=4, n_restarts=1, training=nmi.Training(max_epochs=1), seed=1, device='cpu', **Q), show=False)
    if r is not None: print(f"   {method}: runs, estimate", r.dataframe['estimate_mean'].round(4).tolist())

print("S10-S11. an image beside rows, with an encoder that reads no image")
flat = rng.normal(size=(200, 4, 8)).astype('float32'); im = rng.normal(size=(200, 1, 6, 6)).astype('float32')
for name, (a, b) in {'the image is x': (im, flat), 'the image is y': (flat, im)}.items():
    for enc in ('cnn', 'tcn'):
        print(f"   {name}, Model(encoder='{enc}'):")
        run(lambda: nmi.mi(a, b, model=nmi.Model(encoder=enc), training=nmi.Training(max_epochs=1), seed=1, device='cpu', **Q), keep=['4-D', 'image', 'flatten'])

print("S12. the count of networks that dimensionality() announces")
x8 = rng.normal(size=(300, 8)).astype('float32')
r, texts = run(lambda: nmi.dimensionality(x8, embedding_dims=[1, 2], reference_dim=4, n_restarts=1, warn_networks_above=2, training=nmi.Training(max_epochs=1), seed=1, device='cpu', **Q), show=False)
print("  ", [w[:120] for w in texts if 'This call trains' in w], "| rows of result.repeats:", len(r.repeats), "| splits:", sorted(set(r.repeats.channel_split_id)))

print("S13-S14. settings that the call does not read")
r, texts = run(lambda: nmi.dimensionality(x8, temporal_lag=50, embedding_dims=[1], reference_dim=4, n_restarts=1, n_channel_splits=1, training=nmi.Training(max_epochs=1), seed=1, device='cpu', **Q), show=False)
print("   dimensionality(x, temporal_lag=50): warnings that name temporal_lag:", sum('temporal_lag' in w for w in texts))
r, texts = run(lambda: nmi.coding_precision(x8, x8, corruption_levels=[0.5], corruption_method='rounding', n_noise_draws=7, training=nmi.Training(max_epochs=1), seed=1, device='cpu', **Q), show=False)
print("   coding_precision(corruption_method='rounding', n_noise_draws=7): warnings that name n_noise_draws:", sum('n_noise_draws' in w for w in texts))
