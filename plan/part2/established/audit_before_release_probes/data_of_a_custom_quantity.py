"""R18: what custom_quantity does with each form of its first argument."""
import warnings
import numpy as np, torch
import neural_mi as nmi

warnings.simplefilter('ignore')
rng = np.random.default_rng(0)
x = rng.normal(size=(400, 2)); y = x + rng.normal(size=(400, 2)); z = rng.normal(size=(400, 2))
spec = {'A': [('x', -1)], 'B': [('y', 0)]}
spec3 = {'A': [('x', -1)], 'B': [('y', 0)], 'C': [('z', -1)]}
G = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)

def show(label, call):
    try:
        print(f"{label:<44}: runs, estimate {call().estimate:.4f}")
    except Exception as e:
        print(f"{label:<44}: {type(e).__name__} {str(e)[:210]}")

FORMS = {
    'a dict': {'x': x, 'y': y}, 'an array (400, 4)': np.hstack([x, y]), 'an array (400, 2)': x,
    'an array of one axis': x[:, 0], 'a tensor': torch.tensor(x), 'a list of two arrays': [x, y],
    'a tuple of two arrays': (x, y), 'a record': nmi.Continuous(x), 'None': None, 'a string': 'xy',
    'a list of pairs': [('x', x), ('y', y)], 'an empty dict': {}, 'a dict of records': {'x': nmi.Continuous(x), 'y': nmi.Continuous(y)},
    'an OrderedDict': __import__('collections').OrderedDict(x=x, y=y), 'a number': 3,
    'a dict with a key that is no text': {0: x, 'y': y},
}
for name, data in FORMS.items():
    show(f"custom_quantity | {name}", lambda: nmi.custom_quantity(data, spec, **G))
show("custom_quantity | data= keyword", lambda: nmi.custom_quantity(data={'x': x, 'y': y}, spec=spec, **G))
show("custom_quantity | no data", lambda: nmi.custom_quantity(spec=spec, **G))
# The streams of a custom quantity pass the checks of one stream (R11).
show("custom | third stream of text", lambda: nmi.custom_quantity({'x': x, 'y': y, 'z': np.array([['a', 'b']] * 400)}, spec3, **G))
show("custom | second stream of text", lambda: nmi.custom_quantity({'x': x, 'y': np.array([['a', 'b']] * 400)}, spec, **G))
show("custom | first stream of text", lambda: nmi.custom_quantity({'x': np.array([['a', 'b']] * 400), 'y': y}, spec, **G))
show("custom | third stream of one axis", lambda: nmi.custom_quantity({'x': x, 'y': y, 'z': z[:, 0]}, spec3, **G))
show("custom | streams a, b, c: c of text", lambda: nmi.custom_quantity({'a': x, 'b': y, 'c': np.array([['a', 'b']] * 400)}, {'A': [('a', -1)], 'B': [('b', 0)], 'C': [('c', -1)]}, **G))
show("custom | streams a, b: b of text", lambda: nmi.custom_quantity({'a': x, 'b': np.array([['a', 'b']] * 400)}, {'A': [('a', -1)], 'B': [('b', 0)]}, **G))
show("custom | streams a, b, c: good", lambda: nmi.custom_quantity({'a': x, 'b': y, 'c': z}, {'A': [('a', -1)], 'B': [('b', 0)], 'C': [('c', -1)]}, **G))
show("custom | streams a, b: b bool", lambda: nmi.custom_quantity({'a': x, 'b': y > 0}, {'A': [('a', -1)], 'B': [('b', 0)]}, **G))
show("custom | b a record of bool", lambda: nmi.custom_quantity({'a': nmi.Continuous(x), 'b': nmi.Continuous(y > 0)}, {'A': [('a', -1)], 'B': [('b', 0)]}, **G))
show("custom | b spikes below 0", lambda: nmi.custom_quantity({'a': nmi.Spikes([np.sort(rng.uniform(0, 40, 200))], bin_size=0.5), 'b': nmi.Spikes([np.r_[-1.0, np.sort(rng.uniform(0, 40, 200))]], bin_size=0.5)}, {'A': [('a', -1)], 'B': [('b', 0)]}, **G))
show("custom | a spikes below 0", lambda: nmi.custom_quantity({'a': nmi.Spikes([np.r_[-1.0, np.sort(rng.uniform(0, 40, 200))]], bin_size=0.5), 'b': nmi.Spikes([np.sort(rng.uniform(0, 40, 200))], bin_size=0.5)}, {'A': [('a', -1)], 'B': [('b', 0)]}, **G))
