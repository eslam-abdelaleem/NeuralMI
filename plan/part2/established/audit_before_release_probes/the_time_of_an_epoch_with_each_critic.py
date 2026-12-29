"""How long an epoch takes with each critic, on the CPU and on the GPU of a Mac.

Run it with `python plan/part2/established/audit_before_release_probes/the_time_of_an_epoch_with_each_critic.py`
from the root of the repository. It takes about a minute. Run it while nothing else runs on the machine.

`reference/USING.md` said that the hybrid critic trains in about the time that the separable critic takes. Tutorial 05
said the same and prints 6 s for the separable critic, 17 s for the hybrid critic and 43 s for the concat critic. This
script times one call with each critic on narrow data (6 channels) and on wide data (500 channels). Every call runs the
same number of epochs. A call of one epoch before each timing leaves out what the first call of a kind costs. The CPU
runs with two threads, because the workers of a call share its cores.

The output of 29 Dec 2026 on a Mac with 12 cores, for the code of e83ac88:

    device data                                             separable              hybrid              concat
    cpu    6 channels, evaluation on 512 rows          37 ms ( 1.0 x)      85 ms ( 2.3 x)     114 ms ( 3.1 x)
    cpu    6 channels, default evaluation              43 ms ( 1.0 x)     134 ms ( 3.1 x)     237 ms ( 5.5 x)
    cpu    500 channels, default evaluation            69 ms ( 1.0 x)     160 ms ( 2.3 x)     265 ms ( 3.8 x)
    mps    6 channels, evaluation on 512 rows         140 ms ( 1.0 x)     176 ms ( 1.3 x)     108 ms ( 0.8 x)
    mps    6 channels, default evaluation             151 ms ( 1.0 x)     192 ms ( 1.3 x)     157 ms ( 1.0 x)
    mps    500 channels, default evaluation           140 ms ( 1.0 x)     182 ms ( 1.3 x)     159 ms ( 1.1 x)
"""
import time
import warnings

import torch

import neural_mi as nmi

EPOCHS = 8
CRITICS = ('separable', 'hybrid', 'concat')


def seconds_per_epoch(x, y, device, critic, **evaluation):
    def call(epochs):
        nmi.mi(x, y, model=nmi.Model(critic=critic), training=nmi.Training(max_epochs=epochs, patience=epochs),
               evaluation=nmi.Evaluation(**evaluation), split=nmi.Split(split_method='random'), seed=0, n_workers=1,
               device=device, show_progress=False)
    call(1)
    times = []
    for _ in range(2):
        start = time.perf_counter()
        call(EPOCHS)
        times.append((time.perf_counter() - start) / EPOCHS)
    return min(times)


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    torch.set_num_threads(2)
    narrow = nmi.generators.generate_correlated_gaussians(n_samples=4000, n_channels=6, mi=3.0, seed=0)[:2]
    wide = nmi.generators.generate_nonlinear_from_latent(n_samples=3000, latent_dim=5, n_channels=500, mi=2.0,
                                                         seed=0)[:2]
    cases = (('6 channels, evaluation on 512 rows', narrow, dict(max_eval_rows=512)),
             ('6 channels, default evaluation', narrow, {}),
             ('500 channels, default evaluation', wide, {}))
    devices = ['cpu'] + (['mps'] if torch.backends.mps.is_available() else [])
    print(f"{'device':<7}{'data':<38}" + ''.join(f'{c:>20}' for c in CRITICS))
    for device in devices:
        for name, (x, y), evaluation in cases:
            taken = [seconds_per_epoch(x, y, device, critic, **evaluation) for critic in CRITICS]
            print(f'{device:<7}{name:<38}'
                  + ''.join(f'{1000 * t:>8.0f} ms ({t / taken[0]:>4.1f} x)' for t in taken), flush=True)
