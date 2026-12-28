"""The numbers and the time of a call at 1, 2 and 4 workers on a wide dataset (point 8, R108).

The call trains 4 networks on 2000 samples of 5000 channels. A worker gets an equal share of the CPU threads of the
machine, and the last digits of a sum of floats depend on the number of the threads. With `OMP_NUM_THREADS` every
process has the number of threads that it names, so the call returns the same numbers at any `n_workers`.

Run it from the root of the repository, on a machine that does nothing else:
    python plan/part2/established/audit_before_release_probes/the_threads_of_a_worker.py

OUTPUT of 27 Dec 2026 on a machine of 12 cores
The share of a worker (the default)
   n_workers=1: 8.295168, 8.275237, 8.340394, 8.002383 bits in 8 s
   n_workers=2: 8.295168, 8.275237, 8.340394, 8.002383 bits in 9 s
   n_workers=4: 8.292247, 8.275237, 8.340389, 8.002386 bits in 9 s
OMP_NUM_THREADS=6
   n_workers=1: 8.295168, 8.275237, 8.340394, 8.002383 bits in 8 s
   n_workers=2: 8.295168, 8.275237, 8.340394, 8.002383 bits in 10 s
   n_workers=4: 8.295168, 8.275237, 8.340394, 8.002383 bits in 9 s
OMP_NUM_THREADS=1
   n_workers=1: 8.295174, 8.047977, 8.340388, 8.002388 bits in 8 s
   n_workers=2: 8.295174, 8.047977, 8.340388, 8.002388 bits in 9 s
   n_workers=4: 8.295174, 8.047977, 8.340388, 8.002388 bits in 8 s
"""
import os
import subprocess
import sys
import time
import warnings


def one_call(n_workers):
    """Print the estimates of the 4 repeats and the seconds of the call on one line."""
    import numpy as np
    import neural_mi as nmi
    warnings.simplefilter('ignore')
    nmi.set_verbosity('error')
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(2000, 4))
    x = latent @ rng.normal(size=(4, 5000)) + 3 * rng.normal(size=(2000, 5000))
    y = latent @ rng.normal(size=(4, 5000)) + 3 * rng.normal(size=(2000, 5000))
    start = time.time()
    result = nmi.mi(x, y, split=nmi.Split(split_method='random'), training=nmi.Training(max_epochs=10), seed=7,
                    n_repeats=4, n_workers=n_workers, device='cpu', show_progress=False)
    repeats = ', '.join(f'{value:.6f}' for value in result.repeats['estimate'])
    print(f'{repeats} bits in {time.time() - start:.0f} s')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        one_call(int(sys.argv[1]))
    else:
        for threads in (None, '6', '1'):
            print('The share of a worker (the default)' if threads is None else f'OMP_NUM_THREADS={threads}')
            for n_workers in (1, 2, 4):
                environment = {key: value for key, value in os.environ.items() if key != 'OMP_NUM_THREADS'}
                if threads is not None:
                    environment['OMP_NUM_THREADS'] = threads
                run = subprocess.run([sys.executable, __file__, str(n_workers)], env=environment, capture_output=True,
                                     text=True)
                print(f'   n_workers={n_workers}: {run.stdout.strip() or run.stderr[-300:]}', flush=True)
