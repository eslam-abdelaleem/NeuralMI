"""Three checks of 10 Dec 2026 that no earlier audit had run (6_audit_fixes.md, "What the audit covers").

Part 1 runs a function over time on records in ten situations of their clocks. Y is X two samples later, so
`transfer_entropy(source=x, target=y)` is near 0 for `history_window=1` and high for 2 and 3, and the other
direction is near 0. The ten situations give the same four numbers.

Part 2 compares two workers with one, the same seed twice, another seed, and the GPU of the machine with the CPU.

Part 3 runs a script without the `__main__` guard that passes `n_workers=2` (step F-34). The script is written to
a temporary folder and stopped after 40 seconds. Since F-34 on 14 Dec 2026 the line shows the exit code and the
error that the script ends with.

Run it with `python plan/part2/established/mechanics_checks.py 2>/dev/null`. It takes about two minutes. The lines
below are its output of 10 Dec 2026 on commit f2a49a2 (Apple M3 Pro).

Part 1 | transfer_entropy(source=x, target=y) for history_window 1, 2 and 3, and the other direction for 3
plain arrays | 0.00 | 1.50 | 1.25 | 0.00
records with a sample_rate | 0.00 | 1.50 | 1.25 | 0.00
records with the same time stamps | 0.00 | 1.50 | 1.25 | 0.00
the target starts 3 samples later | 0.00 | 1.50 | 1.25 | 0.00
the source starts 3 samples later | 0.00 | 1.50 | 1.25 | 0.00
the target is 0.3 periods late | 0.00 | 1.50 | 1.25 | 0.00
one pause of 30 s in both | 0.00 | 1.50 | 1.25 | 0.00
the same time stamps with a jitter of 5 % | 0.00 | 1.50 | 1.25 | 0.00
time stamps that start at 1.7e9 | 0.00 | 1.50 | 1.25 | 0.00
the target misses 50 samples | 0.00 | 1.50 | 1.24 | 0.01
Part 2 | two workers, the seed and the device. Three repeats of a network with 3 epochs
mi(x, y) | two workers give the numbers of one: True | the same seed gives the same numbers: True | another seed gives other numbers: True
mi(x, y, window_size=5) | two workers give the numbers of one: True | the same seed gives the same numbers: True | another seed gives other numbers: True
transfer_entropy(source=x, target=y, history_window=2) | two workers give the numbers of one: True | the same seed gives the same numbers: True | another seed gives other numbers: True
conditional_mi(x, y, given=w) | two workers give the numbers of one: True | the same seed gives the same numbers: True | another seed gives other numbers: True
mi(x, y) with 40 epochs | device='cpu' gives 0.894 and device='mps' gives 0.894
Part 3 | a script without the `__main__` guard that calls nmi.mi(x, y, n_repeats=2, n_workers=2)
the script has not returned after 40 s | its workers print the error of Python about the bootstrapping phase: True | a message of neural_mi names the guard: False
"""
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch

import neural_mi as nmi

QUIET = dict(seed=0, show_progress=False, device='cpu')
KSG = dict(estimator=nmi.Estimator('ksg'))


def transfer(source, target, history):
    try:
        r = nmi.transfer_entropy(source=source, target=target, history_window=history, **KSG, **QUIET)
        return f"{r.dataframe['estimate_mean'][0]:.2f}"
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc)[:60]}"


def part_1():
    rate, n, delay = 100.0, 3000, 2
    period = 1 / rate
    rng = np.random.default_rng(0)
    base = rng.normal(size=(n + delay, 1))
    x, y = base[delay:], base[:n] + 0.3 * rng.normal(size=(n, 1))          # Y is X two samples later
    t = np.arange(n) / rate
    t_pause = np.where(np.arange(n) >= n // 2, t + 30.0, t)
    t_jitter = t + rng.normal(0, 0.05 * period, n)
    gone = np.arange(1000, 1050)
    cases = {
        'plain arrays': (x, y),
        'records with a sample_rate': (nmi.Continuous(x, sample_rate=rate), nmi.Continuous(y, sample_rate=rate)),
        'records with the same time stamps': (nmi.Continuous(x, timestamps=t), nmi.Continuous(y, timestamps=t)),
        'the target starts 3 samples later': (nmi.Continuous(x, timestamps=t), nmi.Continuous(y[3:], timestamps=t[3:])),
        'the source starts 3 samples later': (nmi.Continuous(x[3:], timestamps=t[3:]), nmi.Continuous(y, timestamps=t)),
        'the target is 0.3 periods late': (nmi.Continuous(x, timestamps=t), nmi.Continuous(y, timestamps=t + 0.3 * period)),
        'one pause of 30 s in both': (nmi.Continuous(x, timestamps=t_pause), nmi.Continuous(y, timestamps=t_pause)),
        'the same time stamps with a jitter of 5 %': (nmi.Continuous(x, timestamps=t_jitter), nmi.Continuous(y, timestamps=t_jitter)),
        'time stamps that start at 1.7e9': (nmi.Continuous(x, timestamps=t + 1.7e9), nmi.Continuous(y, timestamps=t + 1.7e9)),
        'the target misses 50 samples': (nmi.Continuous(x, timestamps=t), nmi.Continuous(np.delete(y, gone, 0), timestamps=np.delete(t, gone))),
    }
    print("Part 1 | transfer_entropy(source=x, target=y) for history_window 1, 2 and 3, and the other direction for 3")
    for name, (source, target) in cases.items():
        print(f"{name} | {transfer(source, target, 1)} | {transfer(source, target, 2)} | {transfer(source, target, 3)} | {transfer(target, source, 3)}")


def estimates(fn, **kw):
    start = time.time()
    r = fn(**kw)
    return [round(float(v), 6) for v in r.repeats['estimate']], round(time.time() - start, 1)


def part_2():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.normal(size=(n, 2))
    y = x + rng.normal(size=(n, 2))
    w = x[:, :1] + rng.normal(size=(n, 1))
    tiny = dict(training=nmi.Training(max_epochs=3), model=nmi.Model(embedding_dim=2, hidden_dim=8), show_progress=False, device='cpu')
    print("Part 2 | two workers, the seed and the device. Three repeats of a network with 3 epochs")
    for name, fn, signals in (('mi(x, y)', nmi.mi, dict(x=x, y=y)), ('mi(x, y, window_size=5)', nmi.mi, dict(x=x, y=y, window_size=5)),
                              ('transfer_entropy(source=x, target=y, history_window=2)', nmi.transfer_entropy, dict(source=x, target=y, history_window=2)),
                              ('conditional_mi(x, y, given=w)', nmi.conditional_mi, dict(x=x, y=y, given=w))):
        one, _ = estimates(fn, **signals, n_repeats=3, n_workers=1, seed=0, **tiny)
        again, _ = estimates(fn, **signals, n_repeats=3, n_workers=1, seed=0, **tiny)
        other, _ = estimates(fn, **signals, n_repeats=3, n_workers=1, seed=1, **tiny)
        two, _ = estimates(fn, **signals, n_repeats=3, n_workers=2, seed=0, **tiny)
        print(f"{name} | two workers give the numbers of one: {one == two} | the same seed gives the same numbers: {one == again} | "
              f"another seed gives other numbers: {one != other}")
    if torch.backends.mps.is_available():
        cpu, _ = estimates(nmi.mi, x=x, y=y, seed=0, device='cpu', training=nmi.Training(max_epochs=40), show_progress=False)
        gpu, _ = estimates(nmi.mi, x=x, y=y, seed=0, device='mps', training=nmi.Training(max_epochs=40), show_progress=False)
        print(f"mi(x, y) with 40 epochs | device='cpu' gives {cpu[0]:.3f} and device='mps' gives {gpu[0]:.3f}")
    else:
        print("mi(x, y) on a GPU | this machine has no mps device")


NO_GUARD = '''import numpy as np
import neural_mi as nmi
rng = np.random.default_rng(0)
x = rng.normal(size=(300, 2)); y = x + rng.normal(size=(300, 2))
r = nmi.mi(x, y, n_repeats=2, n_workers=2, seed=0, show_progress=False, device='cpu',
           training=nmi.Training(max_epochs=2), model=nmi.Model(embedding_dim=2, hidden_dim=8))
print('estimates', [round(float(v), 5) for v in r.repeats['estimate']])
'''


def part_3():
    print("Part 3 | a script without the `__main__` guard that calls nmi.mi(x, y, n_repeats=2, n_workers=2)")
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / 'no_guard.py'
        script.write_text(NO_GUARD)
        start = time.time()
        try:
            done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=40)
            said = [line for line in done.stderr.splitlines() if line.startswith(('RuntimeError', 'ValueError', 'TypeError'))]
            print(f"the script ends after {time.time() - start:.0f} s with exit code {done.returncode} | {done.stdout.strip()[:120]} | "
                  f"{said[-1][:260] if said else 'no error'}")
        except subprocess.TimeoutExpired as exc:
            err = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or '')
            said = 'bootstrapping phase' in err
            print(f"the script has not returned after 40 s | its workers print the error of Python about the bootstrapping phase: {said} | "
                  f"a message of neural_mi names the guard: {'__main__' in err and 'neural_mi' in err.split('__main__')[0][-300:]}")


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    part_1()
    part_2()
    part_3()
