"""R11: what each signal of a call does with a faulty input, for the first, the second and the third signal."""
import warnings
import numpy as np, torch
import neural_mi as nmi

warnings.simplefilter('ignore')
rng = np.random.default_rng(0)
N = 400
good = rng.normal(size=(N, 2))
rows3 = rng.normal(size=(N, 2, 4))
trains = [np.sort(rng.uniform(0, 40, 300)) for _ in range(2)]
G = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
K = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)

def show(label, call):
    try:
        r = call()
        print(f"{label:<58}: runs, estimate {r.estimate:.4f}")
    except Exception as e:
        print(f"{label:<58}: {type(e).__name__} {str(e)[:170]}")

def place(function, name, value, base):
    """The call of `function` with `value` in the place `name` and `base` in the two other places."""
    signals = {'x': base, 'y': base, 'given': base, 'w': base, 'source': base, 'target': base}
    signals[name] = value
    if function == 'conditional_mi':
        return lambda **kw: nmi.conditional_mi(signals['x'], signals['y'], given=signals['given'], **kw)
    if function == 'interaction_information':
        return lambda **kw: nmi.interaction_information(signals['x'], signals['y'], signals['w'], **kw)
    if function == 'transfer_entropy':
        return lambda **kw: nmi.conditional_transfer_entropy(source=signals['source'], target=signals['target'], given=signals['given'], **kw)

FAULTS = {
    # rows of the call as given (no window)
    'rows: a 1-D array': (good[:, 0], good, {}),
    'rows: a 1-D tensor': (torch.tensor(good[:, 0]), good, {}),
    'rows: an array of text': (np.array([['a', 'b']] * N), good, {}),
    'rows: an empty array': (np.zeros((0, 2)), good, {}),
    'rows: a bool array': (good > 0, good, {}),
    'rows: a dict': ({'a': 1}, good, {}),
    'rows: 3-D rows of another length': (rows3[:300], rows3, {}),
    # records with a window
    'Continuous: a 1-D array (window 4)': (nmi.Continuous(good[:, 0]), nmi.Continuous(good), {'window_size': 4}),
    'Continuous: an array of 4 axes': (nmi.Continuous(rng.normal(size=(N, 2, 2, 2))), nmi.Continuous(good), {'window_size': 4}),
    'Continuous: text': (nmi.Continuous(np.array([['a', 'b']] * N)), nmi.Continuous(good), {'window_size': 4}),
    'Continuous: a bool array': (nmi.Continuous(good > 0), nmi.Continuous(good), {'window_size': 4}),
    'Continuous: a list of text': (nmi.Continuous([['a', 'b']] * N), nmi.Continuous(good), {'window_size': 4}),
    'Spikes: a spike time below 0': (nmi.Spikes([np.r_[-1.0, trains[0]], trains[1]]), nmi.Spikes(trains), {'window_size': 1.0}),
    'Spikes: trains that are not sorted': (nmi.Spikes([trains[0][::-1].copy(), trains[1]]), nmi.Spikes(trains), {'window_size': 1.0}),
    'Spikes: a list of lists': (nmi.Spikes([list(trains[0]), list(trains[1])]), nmi.Spikes(trains), {'window_size': 1.0}),
    'Spikes: a 2-D array': (nmi.Spikes(np.stack([trains[0], trains[1]])), nmi.Spikes(trains), {'window_size': 1.0}),
    'Spikes: an empty list': (nmi.Spikes([]), nmi.Spikes(trains), {'window_size': 1.0}),
    'Categorical: text labels': (nmi.Categorical(np.array([['a', 'b']] * N)), nmi.Categorical(rng.integers(0, 3, size=(N, 2))), {'window_size': 4}),
    'Categorical: a 1-D array': (nmi.Categorical(rng.integers(0, 3, size=N)), nmi.Categorical(rng.integers(0, 3, size=(N, 2))), {'window_size': 4}),
}
PLACES = {'conditional_mi': ('x', 'y', 'given'), 'interaction_information': ('x', 'y', 'w'),
          'transfer_entropy': ('source', 'target', 'given')}
for function, names in PLACES.items():
    for fault, (value, base, window) in FAULTS.items():
        if function == 'transfer_entropy' and not window:
            continue  # a function over time reads a signal, so it takes no rows built already
        for name in names:
            kw = dict(K if 'Categorical' in fault or 'Spikes' in fault else G)
            if function == 'transfer_entropy':
                kw.update(window)
                if 'window_size' in kw:
                    w = kw.pop('window_size')
                    kw.update(history_window=w)
            else:
                kw.update(window)
            show(f"{function[:11]} {name:<6} {fault}", lambda: place(function, name, value, base)(**kw))

# Binned spikes, which a function over time reads at their bin.
BINNED = {
    'Spikes(bin_size): a spike time below 0': (nmi.Spikes([np.r_[-1.0, trains[0]], trains[1]], bin_size=0.5), nmi.Spikes(trains, bin_size=0.5)),
    'Spikes(bin_size): trains that are not sorted': (nmi.Spikes([trains[0][::-1].copy(), trains[1]], bin_size=0.5), nmi.Spikes(trains, bin_size=0.5)),
    'Spikes(bin_size): a list of lists': (nmi.Spikes([list(trains[0]), list(trains[1])], bin_size=0.5), nmi.Spikes(trains, bin_size=0.5)),
}
for function, names in PLACES.items():
    for fault, (value, base) in BINNED.items():
        for name in names:
            kw = dict(K)
            kw.update({'history_window': 1.0} if function == 'transfer_entropy' else {'window_size': 1.0})
            show(f"{function[:11]} {name:<6} {fault}", lambda: place(function, name, value, base)(**kw))
