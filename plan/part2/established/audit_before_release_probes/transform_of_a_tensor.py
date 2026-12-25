"""R10: the values that Preprocessing gives back, for each form and type of a continuous stream."""
import warnings
import numpy as np, torch
import neural_mi as nmi
from neural_mi.transforms import apply_preprocessing

warnings.simplefilter('ignore')
rng = np.random.default_rng(0)
counts = rng.poisson(4.0, size=(3000, 2))
counts[:, 1] += counts[:, 0]
other = counts[:, :1] + rng.poisson(2.0, size=(3000, 1))
G = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)

def show(label, call):
    try:
        print(f"{label:<44}: {call()}")
    except Exception as e:
        print(f"{label:<44}: {type(e).__name__} {str(e)[:120]}")

forms = {'array int64': counts, 'array int32': counts.astype(np.int32), 'array float64': counts.astype(float),
         'array float32': counts.astype(np.float32), 'tensor int64': torch.tensor(counts),
         'tensor int32': torch.tensor(counts, dtype=torch.int32), 'tensor float64': torch.tensor(counts, dtype=torch.float64),
         'tensor float32': torch.tensor(counts, dtype=torch.float32), 'tensor bool': torch.tensor(counts > 4),
         'array bool': counts > 4, 'rows array int64': np.stack([counts[:2996].reshape(749, 4, 2)[:, :, 0], counts[:2996].reshape(749, 4, 2)[:, :, 1]], axis=1),
         'rows tensor int64': torch.tensor(np.stack([counts[:2996].reshape(749, 4, 2)[:, :, 0], counts[:2996].reshape(749, 4, 2)[:, :, 1]], axis=1))}
for transform in ('std', 'zca', 'pca', 'copula'):
    for name, data in forms.items():
        def call(data=data):
            out = apply_preprocessing({'x': data}, {'x': None}, nmi.Preprocessing(channel_transform=transform), quantity='mi', rate=False)['x']
            values = out.numpy() if torch.is_tensor(out) else np.asarray(out)
            return f"{type(out).__name__:<8} {str(out.dtype):<14} mean {float(values.astype(float).mean()):+.4f} std {float(values.astype(float).std()):.4f} distinct {len(np.unique(values))}"
        show(f"{transform} {name}", call)
for name in ('array int64', 'tensor int64', 'tensor int32', 'tensor float64', 'array float64'):
    data = forms[name]
    y = torch.tensor(other) if torch.is_tensor(data) else other
    show(f"mi {name}, no transform", lambda: round(nmi.mi(data, y, **G).estimate, 4))
    for transform in ('std', 'copula'):
        show(f"mi {name}, {transform}", lambda: round(nmi.mi(data, y, preprocessing=nmi.Preprocessing(channel_transform=transform), **G).estimate, 4))
    show(f"mi {name}, ar (time)", lambda: round(nmi.mi(data, y, preprocessing=nmi.Preprocessing(time_transform='ar'), **G).estimate, 4))
