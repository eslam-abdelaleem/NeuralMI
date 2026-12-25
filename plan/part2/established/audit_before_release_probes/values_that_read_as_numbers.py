"""R15: which types of values a call reads as numbers, as rows built already and as a record under a window,
in the first place of a call and in the third."""
import warnings
import numpy as np, torch
import neural_mi as nmi

rng = np.random.default_rng(0)
N = 400
base = rng.normal(size=(N, 2))
base[:, 1] += base[:, 0]
other = base + rng.normal(size=(N, 2))
G = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
K = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)

def show(label, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            r = call()
            said = sorted({str(w.message)[:70] for w in caught if 'mapped' in str(w.message) or 'label' in str(w.message).lower()})
            print(f"{label:<52}: runs, estimate {r.estimate:.4f}" + (f" | warns: {said[0]}" if said else ''))
        except Exception as e:
            print(f"{label:<52}: {type(e).__name__} {str(e)[:150]}")

obj = base.astype(object)
with_none = base.astype(object).copy(); with_none[3, 0] = None
ints = (base * 3).astype(int)
VALUES = {
    'array bool': base > 0, 'tensor bool': torch.tensor(base > 0), 'list bool': (base > 0).tolist(),
    'array object of floats': obj, 'array object with None': with_none,
    'array object of text': np.array([['a', 'b']] * N, dtype=object), 'array text': np.array([['a', 'b']] * N),
    'array float16': base.astype(np.float16), 'array uint8': np.abs(ints).astype(np.uint8),
    'array complex': base.astype(complex), 'tensor complex': torch.tensor(base.astype(complex)),
    'tensor uint8': torch.tensor(np.abs(ints).astype(np.uint8)), 'tensor int16': torch.tensor(ints.astype(np.int16)),
    'tensor float16': torch.tensor(base.astype(np.float16)), 'array float64': base, 'array int64': ints,
}
for name, value in VALUES.items():
    is_list = isinstance(value, list)
    y_rows = torch.tensor(other) if torch.is_tensor(value) else other
    show(f"rows x        | {name}", lambda: nmi.mi(value, y_rows, **G))
    show(f"rows given    | {name}", lambda: nmi.conditional_mi(base, other, given=value, **G))
    show(f"Continuous x  | {name}", lambda: nmi.mi(nmi.Continuous(value), nmi.Continuous(other), window_size=2, **G))
    show(f"Continuous gv | {name}", lambda: nmi.conditional_mi(nmi.Continuous(base), nmi.Continuous(other), given=nmi.Continuous(value), window_size=2, **G))
    show(f"Categorical x | {name}", lambda: nmi.mi(nmi.Categorical(value), nmi.Continuous(other), window_size=2, **K))
    show(f"Categorical gv| {name}", lambda: nmi.conditional_mi(nmi.Continuous(base), nmi.Continuous(other), given=nmi.Categorical(value), window_size=2, **K))
    show(f"dataset       | {name}", lambda: type('R', (), {'estimate': float(len(nmi.data.create_dataset(nmi.Continuous(value), nmi.Continuous(other), window_size=2)))})())
