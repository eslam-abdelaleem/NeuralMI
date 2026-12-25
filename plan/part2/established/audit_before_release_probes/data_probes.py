"""Probes of the audit before the release for the findings of the data layer (a scratch script, run from the root
of the repository). Each part prints what the library returns."""
import warnings, logging
import numpy as np, torch
import neural_mi as nmi
from neural_mi.data import create_dataset

def run(f, show=True):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try:
            r = f()
        except Exception as e:
            r = None
            print('   STOPS:', type(e).__name__, ' '.join(str(e).split())[:330])
    if show:
        for x in rec:
            print('   WARNS:', ' '.join(str(x.message).split())[:330])
    return r

rng = np.random.default_rng(0)
count = lambda a: int((np.asarray(a) != 0).sum())

print("D0. unsorted spike times: the rows of a cut of the plan against the same rows of the whole plan")
s = [np.sort(rng.uniform(0, 100, 500)) for _ in range(3)]
u = [rng.permutation(t) for t in s]
y = [np.sort(rng.uniform(0, 100, 500)) for _ in range(3)]
for label, x in (('sorted', s), ('unsorted', u)):
    r = create_dataset(nmi.Spikes(x), nmi.Spikes(y), window_size=1.0)
    p = r.plan
    full = p.rows()['windows']['x'][20:60]
    cut = p.cut(np.arange(20, 60)).rows()['windows']['x']
    print(f"   {label}: rows 20 to 59 of the whole plan hold {count(full)} spikes, the cut of these rows holds {count(cut)}")
print("   through a public call: nmi.mi with the rigorous correction on sorted and on unsorted spike times")
for label, x in (('sorted', s), ('unsorted', u)):
    out = run(lambda: nmi.mi(nmi.Spikes(x), nmi.Spikes(x), window_size=1.0, estimator=nmi.Estimator('ksg'),
                             rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), show_progress=False, verbose=False, seed=0), show=False)
    if out is not None:
        print(f"   {label}: estimate {float(out.dataframe['estimate_mean'].iloc[0]):.4f} bits")
print("   without the correction:")
for label, x in (('sorted', s), ('unsorted', u)):
    out = run(lambda: nmi.mi(nmi.Spikes(x), nmi.Spikes(x), window_size=1.0, estimator=nmi.Estimator('ksg'),
                             show_progress=False, verbose=False, seed=0), show=False)
    if out is not None:
        print(f"   {label}: estimate {float(out.dataframe['estimate_mean'].iloc[0]):.4f} bits")

print("D1. a continuous signal as a torch tensor of 64 bits, cut by sample number")
a = torch.tensor(rng.standard_normal((1000, 2)))
for d in (a, a.numpy(), a.float(), torch.arange(2000).reshape(1000, 2)):
    r = run(lambda: create_dataset(nmi.Continuous(d), nmi.Continuous(d), window_size=10))
    print(f"   {type(d).__name__} {d.dtype} -> rows of {r.x_data.dtype}")
run(lambda: print("   nmi.mi on the float64 tensor runs:", nmi.mi(a, a.clone(), window_size=4, training=nmi.Training(max_epochs=1),
                                                             show_progress=False, verbose=False).estimate), show=False)
run(lambda: print("   nmi.mi on the same values as a numpy array runs:", nmi.mi(a.numpy(), a.numpy().copy(), window_size=4,
                  training=nmi.Training(max_epochs=1), show_progress=False, verbose=False).estimate), show=False)

print("D2. nmi.Spikes(duration=10): a window that starts before 10 s and ends after it")
sp = nmi.Spikes([np.array([0.5, 4.5, 10.5, 11.5])], duration=10, drop_empty_windows=False)
r = run(lambda: create_dataset(sp, sp, window_size=3.0, step_size=1.0))
print("   starts of the windows:", np.round(r.window_times, 3).tolist())
print("   the last two rows:", r.x_data[-2:].tolist())

print("D3. one spike every second with a window of 1 s")
r = run(lambda: create_dataset(nmi.Spikes([np.arange(0.5, 100, 1.0)]), nmi.Spikes([np.arange(0.5, 100, 1.0)]), window_size=1.0))
print("   shape of the rows:", tuple(r.x_data.shape), "| most spikes in one row:", int((r.x_data != 0).sum(dim=-1).max()))
run(lambda: create_dataset(nmi.Spikes([np.arange(0.5, 100, 1.0)], max_spikes_per_window=1), nmi.Spikes([np.arange(0.5, 100, 1.0)]), window_size=1.0))

print("D4. corrupt() on continuous values, one of which is 0")
from neural_mi.data.corruption import corrupt
print("  ", corrupt(torch.tensor([0., 1., 2., 0., 3.]), 1.0, 'noise', generator=torch.Generator().manual_seed(0)).tolist())

print("D5. settings of a record that the call does not read")
x = rng.standard_normal((1000, 1)); lab = rng.integers(0, 3, 1000)
print("   nmi.Continuous(x, gap_factor=3) without time stamps:")
run(lambda: create_dataset(nmi.Continuous(x, gap_factor=3), nmi.Continuous(x), window_size=10))
print("   nmi.Continuous(x, warn_period_deviation_above=0.01) without time stamps:")
run(lambda: create_dataset(nmi.Continuous(x, warn_period_deviation_above=0.01), nmi.Continuous(x), window_size=10))
print("   nmi.Categorical(labels, warn_encoding_width_above=1) with the default encoding:")
run(lambda: create_dataset(nmi.Categorical(lab, warn_encoding_width_above=1), nmi.Continuous(x), window_size=10))

print("D6. time stamps as a column given as a list of lists")
run(lambda: create_dataset(nmi.Continuous(x, timestamps=[[i] for i in range(1000)]), nmi.Continuous(x), window_size=10))
print("   the same as an array of shape (1000, 1):")
r = run(lambda: create_dataset(nmi.Continuous(x, timestamps=np.arange(1000.0)[:, None]), nmi.Continuous(x), window_size=10))
print("   rows:", None if r is None else tuple(r.x_data.shape))

print("D7. a continuous signal of 3 channels as a list of lists, with pairwise=True")
x3 = rng.standard_normal((400, 3))
for label, d in (('array', x3), ('list of lists', x3.tolist())):
    out = run(lambda: nmi.mi(nmi.Continuous(d), pairwise=True, window_size=4, estimator=nmi.Estimator('gaussian'),
                             show_progress=False, verbose=False), show=False)
    print(f"   {label}:", None if out is None else f"{len(out.dataframe)} pairs")

print("D8. the message of a window that is longer than a categorical signal")
run(lambda: create_dataset(nmi.Categorical(lab[:5], sample_rate=10), nmi.Spikes([np.arange(0, 100, 0.1)]), window_size=1.0))

print("D28. create_dataset(x, x, step_size=2) on plain arrays without a window")
run(lambda: create_dataset(x, x, step_size=2))

print("D31. build_offset_arrays with a NaN")
from neural_mi.data import build_offset_arrays
import inspect
print("   signature:", str(inspect.signature(build_offset_arrays))[:200])
