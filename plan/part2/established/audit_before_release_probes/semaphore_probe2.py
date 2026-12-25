"""Whether the line "leaked semaphore objects" at the end of a script with workers comes from how the pool of the
library ends (a scratch script of the audit, run from the root of the repository). The argument 'as_is' runs the
library as it is. The argument 'closed' replaces the pool, in this process only, by one that ends with close() and
join() in place of terminate(). No file of the library changes."""
import sys
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi import parallel
from neural_mi.analysis import runner


class _Closed:
    def __init__(self, pool): self.pool = pool
    def __enter__(self): return self.pool
    def __exit__(self, *exc):
        self.pool.close(); self.pool.join()
        return False


if __name__ == '__main__':
    if sys.argv[1] == 'closed':
        make = parallel.worker_pool
        runner.worker_pool = lambda n: _Closed(make(n))
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 1)); y = 0.5 * x + rng.normal(size=(2000, 1))
    warnings.simplefilter('ignore')
    r = nmi.mi(x, y, rigorous=True, n_workers=4, training=nmi.Training(max_epochs=3), seed=0, show_progress=False, device='cpu')
    print(sys.argv[1], 'estimate', r.estimate, flush=True)
