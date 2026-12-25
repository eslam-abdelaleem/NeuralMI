"""Where the warning "unclosed file" of a rigorous call with workers comes from (a scratch script of the audit, run
from the root of the repository). It prints the whole text of each ResourceWarning and the line that raised it."""
import gc
import warnings

import numpy as np

import neural_mi as nmi


def main():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5000, 1))
    y = 0.5 * x + np.sqrt(0.75) * rng.normal(size=(5000, 1))
    for label, kw in (("n_workers=4", dict(n_workers=4)), ("no n_workers", dict())):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            nmi.mi(x, y, rigorous=True, training=nmi.Training(max_epochs=5), seed=0, show_progress=False, device='cpu', **kw)
            gc.collect()
        res = [w for w in rec if issubclass(w.category, ResourceWarning)]
        print(f"{label}: {len(res)} ResourceWarning of {len(rec)} warnings", flush=True)
        for w in res[:3]:
            print("   text:", str(w.message)[:400]); print("   raised at:", w.filename, w.lineno, flush=True)


if __name__ == '__main__':
    main()
