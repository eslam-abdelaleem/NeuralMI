"""What do a count of components, a failed restart, the workers of a call and a ladder with too many chunks give?

The script follows the entries R104, R106, R107, R109, R110 and R178 of plan/part2/7_audit_before_release.md.

- Part 1 passes PCA(n_components=...) to calls on signals of three channels, with a count above, at and below the
  channels. It prints the estimate and every warning about PCA (R104).
- Part 2 calls dimensionality() with a fit that trains nothing, so that one of three restarts has no value. It puts
  the three values in several orders. It prints whether the call warns that the restarts differ and which restart gives
  the embeddings at the reported dimension (R106).
- Part 3 runs calls with and without a third signal. No call reached the branch of the engine that the step removes
  (R107).
- Part 4 reads the script for the guard of a call with workers and counts the files that stay open (R109).
- Part 5 runs scripts with workers in processes of their own. It prints what each script prints and whether Python
  reports a leaked semaphore when the script ends (R110). In the last two scripts each worker opens a progress bar and
  sleeps for 600 s. One task raises, or the script interrupts itself.
- Part 6 runs ladders whose chunks have few rows or none, on rows as given and on windows (R178).

Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/the_workers_the_restarts_and_the_chunks.py

A copy of the script in the root of a worktree of an earlier commit prints the lines of that commit.

OUTPUT_BEFORE (commit 2d17edb)

PART 1. PCA with more components than channels (R104)
  n_components=None                                          returns 1.423196
  n_components=10                                            returns 1.423196
  n_components=3                                             returns 1.423196
  n_components=2                                             returns 0.508394
      warns PCA keeps 2 of the 3 components of x, those of largest variance. The information need not lie in them: a signal shared under larger private ones is cu
      warns PCA keeps 2 of the 3 components of y, those of largest variance. The information need not lie in them: a signal shared under larger private ones is cu
  n_components=10, pairwise=True                             returns 0.3135 0.1083 0.0162 0.0122 0.0001 0.4132 0.1193 0.2760 0.0002
  n_components=10, lag=[0, 1]                                returns 1.4232 0.0223
PART 2. A restart that failed (R106)
  restarts up to k=3 at (nan, 0.5, 1.0)    warns that they differ: no   embeddings at k=3 from restart none
  restarts up to k=3 at (0.5, nan, 1.0)    warns that they differ: yes  embeddings at k=3 from restart 2
  restarts up to k=3 at (1.0, 0.5, nan)    warns that they differ: yes  embeddings at k=3 from restart 0
  restarts up to k=3 at (nan, 0.99, 1.0)   warns that they differ: no   embeddings at k=3 from restart none
  restarts up to k=3 at (nan, 1.0, 1.0)    warns that they differ: no   embeddings at k=3 from restart none
  restarts up to k=3 at (1.0, nan, 1.0)    warns that they differ: no   embeddings at k=3 from restart 0
PART 3. Calls with and without a third signal (R107)
  mi                                                         returns 1.1209
  conditional_mi                                             returns 1.1278
  interaction_information                                    returns 0.0069
  custom_quantity with C                                     returns 1.1075
  custom_quantity without C                                  returns 0.0031
PART 4. The script that the guard reads (R109)
  files that stay open: 1
PART 5. The end of a script with workers (R110)
  one call, n_workers=1      exit 0  0.009757                 leaked semaphores: no
  one call, n_workers=2      exit 0  0.009757                 leaked semaphores: yes
  one call, n_workers=4      exit 0  0.009757                 leaked semaphores: yes
  two calls, n_workers=2     exit 0  0.009757 0.009869        leaked semaphores: yes
  a task raises              exit 0  caught KeyError          leaked semaphores: yes
  the script is interrupted  exit 0  caught KeyboardInterrupt leaked semaphores: yes
PART 6. Chunks with few rows or none (R178)
  gaussian, rows, 40 rows, n_chunks=[1, 2]                   returns 0.6837
  gaussian, rows, 40 rows, n_chunks=[1, 2, 41]               ValueError: The Gaussian estimator needs more rows than the dimensions of a row. The call gives 1 rows of 4 dimensions, so
  gaussian, windows, 19 rows, n_chunks=[1, 2]                returns 0.0000
  gaussian, windows, 19 rows, n_chunks=[1, 2, 19]            ValueError: The Gaussian estimator needs more rows than the dimensions of a row. The call gives 1 rows of 8 dimensions, so
  gaussian, windows, 19 rows, n_chunks=[1, 2, 20]            IndexError: index 0 is out of bounds for axis 0 with size 0
  gaussian, windows, 3 rows, n_chunks=[1, 2, 4]              IndexError: index 0 is out of bounds for axis 0 with size 0
  ksg, rows, 40 rows, n_chunks=[1, 2]                        returns 1.1736
  ksg, rows, 40 rows, n_chunks=[1, 2, 41]                    ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 0 rows away
  ksg, windows, 19 rows, n_chunks=[1, 2]                     returns 0.8595
  ksg, windows, 19 rows, n_chunks=[1, 2, 19]                 ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 0 rows away
  ksg, windows, 19 rows, n_chunks=[1, 2, 20]                 IndexError: index 0 is out of bounds for axis 0 with size 0
  ksg, windows, 3 rows, n_chunks=[1, 2, 4]                   IndexError: index 0 is out of bounds for axis 0 with size 0
  infonce, rows, 40 rows, n_chunks=[1, 2]                    returns None
  infonce, rows, 40 rows, n_chunks=[1, 2, 41]                ValueError: Split(train_fraction=0.9) of 1 row is less than one row, so no row is left to train on. More data leaves train
  infonce, windows, 19 rows, n_chunks=[1, 2]                 returns None
  infonce, windows, 19 rows, n_chunks=[1, 2, 19]             ValueError: Split(train_fraction=0.9) of 1 row is less than one row, so no row is left to train on. More data leaves train
  infonce, windows, 19 rows, n_chunks=[1, 2, 20]             IndexError: index 0 is out of bounds for axis 0 with size 0
  infonce, windows, 3 rows, n_chunks=[1, 2, 4]               IndexError: index 0 is out of bounds for axis 0 with size 0

OUTPUT_AFTER

PART 1. PCA with more components than channels (R104)
  n_components=None                                          returns 1.423196
  n_components=10                                            returns 1.423196
      warns PCA(n_components=10) exceeds the 3 channels of `x`, so PCA keeps every component. A signal has as many components as channels.
      warns PCA(n_components=10) exceeds the 3 channels of `y`, so PCA keeps every component. A signal has as many components as channels.
  n_components=3                                             returns 1.423196
  n_components=2                                             returns 0.508394
      warns PCA keeps 2 of the 3 components of x, those of largest variance. The information need not lie in them: a signal shared under larger private ones is cu
      warns PCA keeps 2 of the 3 components of y, those of largest variance. The information need not lie in them: a signal shared under larger private ones is cu
  n_components=10, pairwise=True                             returns 0.3135 0.1083 0.0162 0.0122 0.0001 0.4132 0.1193 0.2760 0.0002
      warns PCA(n_components=10) exceeds the 3 channels of `x`, so PCA keeps every component. A signal has as many components as channels.
      warns PCA(n_components=10) exceeds the 3 channels of `y`, so PCA keeps every component. A signal has as many components as channels.
  n_components=10, lag=[0, 1]                                returns 1.4232 0.0223
      warns PCA(n_components=10) exceeds the 3 channels of `x`, so PCA keeps every component. A signal has as many components as channels.
      warns PCA(n_components=10) exceeds the 3 channels of `y`, so PCA keeps every component. A signal has as many components as channels.
      warns 'PCA(n_components=10) exceeds the 3 channels of `x`, so PCA keeps every component' was raised 2 times in this call and shown once.
      warns 'PCA(n_components=10) exceeds the 3 channels of `y`, so PCA keeps every component' was raised 2 times in this call and shown once.
PART 2. A restart that failed (R106)
  restarts up to k=3 at (nan, 0.5, 1.0)    warns that they differ: yes  embeddings at k=3 from restart 2
  restarts up to k=3 at (0.5, nan, 1.0)    warns that they differ: yes  embeddings at k=3 from restart 2
  restarts up to k=3 at (1.0, 0.5, nan)    warns that they differ: yes  embeddings at k=3 from restart 0
  restarts up to k=3 at (nan, 0.99, 1.0)   warns that they differ: no   embeddings at k=3 from restart 2
  restarts up to k=3 at (nan, 1.0, 1.0)    warns that they differ: no   embeddings at k=3 from restart 1
  restarts up to k=3 at (1.0, nan, 1.0)    warns that they differ: no   embeddings at k=3 from restart 0
PART 3. Calls with and without a third signal (R107)
  mi                                                         returns 1.1209
  conditional_mi                                             returns 1.1278
  interaction_information                                    returns 0.0069
  custom_quantity with C                                     returns 1.1075
  custom_quantity without C                                  returns 0.0031
PART 4. The script that the guard reads (R109)
  files that stay open: 0
PART 5. The end of a script with workers (R110)
  one call, n_workers=1      exit 0  0.009757                 leaked semaphores: no
  one call, n_workers=2      exit 0  0.009757                 leaked semaphores: no
  one call, n_workers=4      exit 0  0.009757                 leaked semaphores: no
  two calls, n_workers=2     exit 0  0.009757 0.009869        leaked semaphores: no
  a task raises              exit 0  caught KeyError          leaked semaphores: no
  the script is interrupted  exit 0  caught KeyboardInterrupt leaked semaphores: no
PART 6. Chunks with few rows or none (R178)
  gaussian, rows, 40 rows, n_chunks=[1, 2]                   returns 0.6837
  gaussian, rows, 40 rows, n_chunks=[1, 2, 41]               InsufficientDataError: Rigorous(n_chunks=...) contains 41, but only 40 rows reach the estimator. Each chunk needs at least one row. U
  gaussian, windows, 19 rows, n_chunks=[1, 2]                returns 0.0000
  gaussian, windows, 19 rows, n_chunks=[1, 2, 19]            ValueError: The Gaussian estimator needs more rows than the dimensions of a row. It got 1 row of 8 dimensions, so their co
  gaussian, windows, 19 rows, n_chunks=[1, 2, 20]            InsufficientDataError: Rigorous(n_chunks=...) contains 20, but only 19 rows reach the estimator. Each chunk needs at least one row. U
  gaussian, windows, 3 rows, n_chunks=[1, 2, 4]              InsufficientDataError: Rigorous(n_chunks=...) contains 4, but only 3 rows reach the estimator. Each chunk needs at least one row. Use
  ksg, rows, 40 rows, n_chunks=[1, 2]                        returns 1.1736
  ksg, rows, 40 rows, n_chunks=[1, 2, 41]                    InsufficientDataError: Rigorous(n_chunks=...) contains 41, but only 40 rows reach the estimator. Each chunk needs at least one row. U
  ksg, windows, 19 rows, n_chunks=[1, 2]                     returns 0.8595
  ksg, windows, 19 rows, n_chunks=[1, 2, 19]                 ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 0 rows away
  ksg, windows, 19 rows, n_chunks=[1, 2, 20]                 InsufficientDataError: Rigorous(n_chunks=...) contains 20, but only 19 rows reach the estimator. Each chunk needs at least one row. U
  ksg, windows, 3 rows, n_chunks=[1, 2, 4]                   InsufficientDataError: Rigorous(n_chunks=...) contains 4, but only 3 rows reach the estimator. Each chunk needs at least one row. Use
  infonce, rows, 40 rows, n_chunks=[1, 2]                    returns None
  infonce, rows, 40 rows, n_chunks=[1, 2, 41]                InsufficientDataError: Rigorous(n_chunks=...) contains 41, but only 40 rows reach the estimator. Each chunk needs at least one row. U
  infonce, windows, 19 rows, n_chunks=[1, 2]                 returns None
  infonce, windows, 19 rows, n_chunks=[1, 2, 19]             ValueError: Split(train_fraction=0.9) of 1 row is less than one row, so no row is left to train on. More data leaves train
  infonce, windows, 19 rows, n_chunks=[1, 2, 20]             InsufficientDataError: Rigorous(n_chunks=...) contains 20, but only 19 rows reach the estimator. Each chunk needs at least one row. U
  infonce, windows, 3 rows, n_chunks=[1, 2, 4]               InsufficientDataError: Rigorous(n_chunks=...) contains 4, but only 3 rows reach the estimator. Each chunk needs at least one row. Use
"""
import gc
import math
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi import parallel
from neural_mi.analysis import dimensionality as dim

BASE = dict(seed=1, show_progress=False, device='cpu')
GAUSSIAN = nmi.Estimator('gaussian')


def run(label, call, shown=None, value=lambda r: f"{r.estimate:.4f}" if r.estimate is not None else "None"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            out = f"returns {value(call())}"
        except Exception as error:
            out = f"{type(error).__name__}: {str(error)[:110]}"
    print(f"  {label:58s} {out}")
    for message in (str(w.message) for w in caught):
        if shown and shown in message:
            print(f"      warns {message[:150]}")


def signals(n, channels, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, channels))
    return x, x + rng.standard_normal((n, channels))


def components():
    print("PART 1. PCA with more components than channels (R104)")
    x, y = signals(300, 3)
    for label, k, more in (('n_components=None', None, {}), ('n_components=10', 10, {}), ('n_components=3', 3, {}),
                           ('n_components=2', 2, {}), ('n_components=10, pairwise=True', 10, {'pairwise': True}),
                           ('n_components=10, lag=[0, 1]', 10, {'lag': [0, 1]})):
        preprocessing = nmi.Preprocessing(channel_transform=nmi.transforms.PCA(n_components=k))
        run(label, lambda: nmi.mi(x, y, preprocessing=preprocessing, estimator=GAUSSIAN, **BASE, **more), shown='PCA',
            value=lambda r: (f"{r.estimate:.6f}" if r.estimate is not None else
                             ' '.join(f"{v:.4f}" for v in r.dataframe['estimate_mean'])))


def restarts():
    print("PART 2. A restart that failed (R106)")
    x, y = signals(200, 6)
    real = dim._fit
    nan = math.nan
    for order in ((nan, 0.5, 1.0), (0.5, nan, 1.0), (1.0, 0.5, nan), (nan, 0.99, 1.0), (nan, 1.0, 1.0),
                  (1.0, nan, 1.0)):
        def fit(views, ks, n_restarts):
            out = []
            for split, _x, _y, _params in views:
                for k in ks:
                    for r in range(n_restarts):
                        mi = 4 * math.log(2) * min(k, 3) / 3 * (order[r] if k <= 3 else 1.0)
                        network = dict(channel_split_id=split, embedding_dim=k, repeat_id=r, train_mi=mi, test_mi=mi,
                                       test_eval_rows=1000, n_test_eval_blocks=1, participation_ratio_singular=3.0,
                                       participation_ratio_eig=3.0, best_epoch=5, test_mi_history=[0.0] * 20)
                        if not math.isnan(mi):
                            network['embeddings_x'] = np.full((2, 1), float(r))
                        out.append(network)
            return out
            yield

        dim._fit = fit
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.dimensionality(x, y, embedding_dims=[1, 2, 3, 4], n_restarts=3,
                                        output=nmi.Output(return_embeddings=True), **BASE)
        found = result.details[0]['embeddings_at_reported_dim'][0]
        warned = any('differ by more than' in str(w.message) for w in caught)
        print(f"  restarts up to k=3 at {str(order):18s} warns that they differ: {'yes' if warned else 'no ':3s}  "
              f"embeddings at k=3 from restart {'none' if found is None else int(found['embeddings_x'][0, 0])}")
    dim._fit = real


def third_signal():
    print("PART 3. Calls with and without a third signal (R107)")
    x, y = signals(200, 2)
    w = signals(200, 2, seed=2)[0]
    g = dict(estimator=GAUSSIAN, **BASE)
    run('mi', lambda: nmi.mi(x, y, **g))
    run('conditional_mi', lambda: nmi.conditional_mi(x, y, given=w, **g))
    run('interaction_information', lambda: nmi.interaction_information(x, y, w, **g))
    run('custom_quantity with C', lambda: nmi.custom_quantity(
        {'x': x, 'y': y, 'w': w}, {'A': [('x', 0)], 'B': [('y', 0)], 'C': [('w', -1)]}, **g))
    run('custom_quantity without C', lambda: nmi.custom_quantity(
        {'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]}, **g))


def open_files():
    print("PART 4. The script that the guard reads (R109)")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        parallel.refuse_a_script_without_the_guard(2)
        gc.collect()
    print(f"  files that stay open: {sum(issubclass(w.category, ResourceWarning) for w in caught)}")


TRAINED = """
import sys, warnings
import numpy as np
import neural_mi as nmi

if __name__ == '__main__':
    warnings.simplefilter('ignore')
    x = np.random.default_rng(0).standard_normal((500, 1))
    y = 0.5 * x + np.random.default_rng(1).standard_normal((500, 1))
    for seed in range(int(sys.argv[2])):
        result = nmi.mi(x, y, n_repeats=4, n_workers=int(sys.argv[1]), training=nmi.Training(max_epochs=3), seed=seed,
                        show_progress=False, device='cpu')
        print(f"{result.estimate:.6f}", end=' ')
"""

STOPS = """
import os, signal, sys, threading, time
from tqdm.auto import tqdm
from neural_mi.analysis.runner import run_tasks

HOW, FOLDER = sys.argv[1:]


def wait_for_every_task():
    while len([name for name in os.listdir(FOLDER) if name.startswith('task')]) < 3:
        time.sleep(0.05)


def work(number):
    for _ in tqdm(range(1), disable=True):
        pass
    open(os.path.join(FOLDER, f'task{number}'), 'w').close()
    if HOW == 'error' and number == 0:
        wait_for_every_task()
        raise KeyError('the task that raises')
    time.sleep(600)


def interrupt():
    wait_for_every_task()
    signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)


if __name__ == '__main__':
    if HOW == 'interrupt':
        # A process that a shell starts in the background ignores this signal.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        threading.Thread(target=interrupt).start()
    try:
        run_tasks([0, 1, 2], work, n_workers=3, show_progress=False)
    except (KeyError, KeyboardInterrupt) as error:
        print('caught', type(error).__name__, end=' ')
"""


def ends_of_scripts():
    print("PART 5. The end of a script with workers (R110)")
    environment = {**os.environ, 'PYTHONPATH': os.getcwd()}
    for label, source, arguments in (('one call, n_workers=1', TRAINED, ('1', '1')),
                                     ('one call, n_workers=2', TRAINED, ('2', '1')),
                                     ('one call, n_workers=4', TRAINED, ('4', '1')),
                                     ('two calls, n_workers=2', TRAINED, ('2', '2')),
                                     ('a task raises', STOPS, ('error', 'FOLDER')),
                                     ('the script is interrupted', STOPS, ('interrupt', 'FOLDER'))):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'script.py')
            arguments = [folder if a == 'FOLDER' else a for a in arguments]
            with open(path, 'w') as script:
                script.write(source)
            done = subprocess.run([sys.executable, path, *arguments], capture_output=True, text=True, timeout=300,
                                  env=environment)
            leaked = 'leaked semaphore' in done.stderr
            print(f"  {label:26s} exit {done.returncode}  {done.stdout.strip():24s} "
                  f"leaked semaphores: {'yes' if leaked else 'no'}")


def chunks():
    print("PART 6. Chunks with few rows or none (R178)")
    for estimator in ('gaussian', 'ksg', 'infonce'):
        training = nmi.Training(max_epochs=1) if estimator == 'infonce' else None
        for label, n, n_chunks, window in (('rows, 40 rows', 40, [1, 2], {}),
                                           ('rows, 40 rows', 40, [1, 2, 41], {}),
                                           ('windows, 19 rows', 40, [1, 2], {'window_size': 2}),
                                           ('windows, 19 rows', 40, [1, 2, 19], {'window_size': 2}),
                                           ('windows, 19 rows', 40, [1, 2, 20], {'window_size': 2}),
                                           ('windows, 3 rows', 8, [1, 2, 4], {'window_size': 2})):
            x, y = signals(n, 2)
            run(f"{estimator}, {label}, n_chunks={n_chunks}",
                lambda: nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=n_chunks, min_fit_points=2),
                               estimator=nmi.Estimator(estimator), training=training, **BASE, **window))


if __name__ == '__main__':
    components()
    restarts()
    third_signal()
    open_files()
    ends_of_scripts()
    chunks()
