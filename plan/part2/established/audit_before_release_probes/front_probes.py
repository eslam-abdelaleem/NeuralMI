"""Probes of the audit before the release for the findings on the public functions and the settings (a scratch
script, run from the root of the repository). Each part prints what the library returns."""
import warnings, logging
import numpy as np, torch
import neural_mi as nmi

QUIET = dict(show_progress=False, verbose=False, seed=0)
FAST = nmi.Training(max_epochs=3)

def run(f, show=True, keep=None):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try:
            r = f()
        except Exception as e:
            r = None
            print('   STOPS:', type(e).__name__, ' '.join(str(e).split())[:360])
    if show:
        for x in rec:
            text = ' '.join(str(x.message).split())
            if keep is None or any(k in text for k in keep):
                print('   WARNS:', text[:360])
    return r

def est(out):
    return None if out is None else [round(float(v), 4) for v in out.dataframe['estimate_mean']]

rng = np.random.default_rng(0)
n = 3000
z = rng.poisson(5, (n, 2))
xi, yi = z + rng.poisson(1, (n, 2)), z + rng.poisson(1, (n, 2))

print("F0. counts as integers, with and without Preprocessing(channel_transform='std'), Gaussian estimator")
for label, a, b in (('numpy int64', xi, yi), ('torch int64', torch.tensor(xi), torch.tensor(yi)), ('torch float32', torch.tensor(xi).float(), torch.tensor(yi).float())):
    plain = run(lambda: nmi.mi(a, b, estimator=nmi.Estimator('gaussian'), **QUIET), show=False)
    std = run(lambda: nmi.mi(a, b, estimator=nmi.Estimator('gaussian'), preprocessing=nmi.Preprocessing(channel_transform='std'), **QUIET), show=False)
    print(f"   {label}: without {est(plain)}, with 'std' {est(std)}")

x = rng.standard_normal((600, 4)); y = x + 0.5 * rng.standard_normal((600, 4))
print("F1. Model(n_heads=2) beside sweep_grid={'encoder': ['transformer']}")
run(lambda: nmi.mi(x[:, :, None].repeat(8, 2), y[:, :, None].repeat(8, 2), model=nmi.Model(n_heads=2, embedding_dim=4, hidden_dim=8), training=FAST,
                   sweep_grid={'encoder': ['transformer']}, **QUIET), keep=['no effect'])
print("   Model(embedding_dim=8) beside sweep_grid={'estimator': ['ksg']}:")
run(lambda: nmi.mi(x, y, model=nmi.Model(embedding_dim=8), sweep_grid={'estimator': ['ksg']}, **QUIET), keep=['no effect'])

print("F2. grids over a setting that the call does not read")
print("   Split(split_method='random') with sweep_grid={'n_test_blocks': [3, 5]}:")
print("  ", est(run(lambda: nmi.mi(x, y, split=nmi.Split(split_method='random'), training=FAST, sweep_grid={'n_test_blocks': [3, 5]}, **QUIET), keep=['no effect', 'same'])))
print("   for comparison, Training(max_epochs=3) with sweep_grid={'n_layers': [1, 2]} and Estimator('ksg'):")
print("  ", est(run(lambda: nmi.mi(x, y, estimator=nmi.Estimator('ksg'), sweep_grid={'n_layers': [1, 2]}, **QUIET), keep=['no effect'])))
print("   sweep_grid={'estimator': ['ksg'], 'embedding_dim': [8, 16]}:")
print("  ", est(run(lambda: nmi.mi(x, y, sweep_grid={'estimator': ['ksg'], 'embedding_dim': [8, 16]}, **QUIET), keep=['no effect'])))
print("   estimator=Estimator('ksg') with sweep_grid={'estimator': ['infonce'], 'embedding_dim': [8, 16]}:")
print("  ", est(run(lambda: nmi.mi(x, y, estimator=nmi.Estimator('ksg'), training=FAST, sweep_grid={'estimator': ['infonce'], 'embedding_dim': [8, 16]}, **QUIET), keep=['no effect'])))

print("F4. complex data")
xc = x + 100j * rng.standard_normal(x.shape)
a = run(lambda: nmi.mi(x, y, estimator=nmi.Estimator('gaussian'), **QUIET), show=False)
b = run(lambda: nmi.mi(xc, y, estimator=nmi.Estimator('gaussian'), **QUIET))
print(f"   real x: {est(a)} | x with an imaginary part of 100 times noise: {est(b)}")

print("F5. the checks of the third signal")
sx = [np.sort(rng.uniform(0, 50, 200)) for _ in range(2)]
sneg = [np.concatenate([[-5.0], t]) for t in sx]
print("   negative spike time in x:")
run(lambda: nmi.conditional_mi(nmi.Spikes(sneg), nmi.Spikes(sx), given=nmi.Spikes(sx), window_size=1.0, training=FAST, **QUIET), show=False)
print("   negative spike time in given:")
out = run(lambda: nmi.conditional_mi(nmi.Spikes(sx), nmi.Spikes(sx), given=nmi.Spikes(sneg), window_size=1.0, training=FAST, **QUIET), show=False)
print("   runs:", out is not None)
print("   a 1-D array as x:")
run(lambda: nmi.conditional_mi(x[:, 0], y, given=x, training=FAST, **QUIET), show=False)
print("   a 1-D array as given:")
run(lambda: nmi.conditional_mi(x, y, given=x[:, 0], training=FAST, **QUIET), show=False)

print("F6. a bool array")
xb = x > 0
print("   as rows:", est(run(lambda: nmi.mi(xb, y, estimator=nmi.Estimator('gaussian'), **QUIET), show=False)))
print("   with window_size=1:")
run(lambda: nmi.mi(xb, y, window_size=1, estimator=nmi.Estimator('gaussian'), **QUIET), show=False)

print("F7. set_verbosity with a bool")
from neural_mi.messages import logger
before = logger.level
for v in (True, False, 'info'):
    run(lambda: nmi.set_verbosity(v), show=False); print(f"   set_verbosity({v!r}) -> level {logger.level}")
logger.setLevel(before)

print("F9. stride in a grid, then as a list")
run(lambda: nmi.transfer_entropy(source=x, target=y, history_window=2, estimator=nmi.Estimator('gaussian'), sweep_grid={'stride': [1, 2]}, **QUIET), show=False)
run(lambda: nmi.transfer_entropy(source=x, target=y, history_window=2, estimator=nmi.Estimator('gaussian'), stride=[1, 2], **QUIET), show=False)

print("F10. custom_quantity with an array in place of a mapping")
run(lambda: nmi.custom_quantity(x, {'A': [('x', 0)], 'B': [('x', 1)]}, estimator=nmi.Estimator('gaussian'), **QUIET), show=False)

print("F11. device='cpu' with an estimator that trains no network")
run(lambda: nmi.mi(x, y, estimator=nmi.Estimator('ksg'), device='cpu', show_progress=False, verbose=False, seed=0), keep=['device', 'no effect'])
print("   (no line above means no warning that names device)")

print("F12. a message of Preprocessing in a call with source and target")
from neural_mi.transforms import PCA
run(lambda: nmi.transfer_entropy(source=x, target=y, history_window=2, estimator=nmi.Estimator('gaussian'),
                                 preprocessing=nmi.Preprocessing(channel_transform=PCA(1)), **QUIET), keep=['PCA', 'Preprocessing'])

print("F3. a lag in seconds for a function over time")
run(lambda: nmi.transfer_entropy(source=nmi.Continuous(x, sample_rate=100), target=nmi.Continuous(y, sample_rate=100), history_window=2,
                                 lag=0.05, estimator=nmi.Estimator('gaussian'), **QUIET), show=False)
