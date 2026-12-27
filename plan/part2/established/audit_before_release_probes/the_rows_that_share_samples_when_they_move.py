"""R179: how many rows share samples with a held-out row when the training rows move, as the warnings of the two splits
count them and as the rows of the call contain them.

Each value of a signal is the number of its sample, so the rows of a call show which samples they hold. The script reads
the rows and the shifter that a call gives to its split. It moves the rows by every shift that 3000 draws give and counts
the rows before and after a held-out row in the middle that hold one of its samples at some shift. A window of spike
times holds the stretch of its window instead. The warning of the random split names the sum of the two counts. The
warning of the blocked split without a gap asks for a gap of as many rows as lie before the held-out row.

The output before the step F-101 (commit af27912, 27 Dec 2026):

plain arrays, window 1, step 5                                              | share a sample: 0 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1 | WRONG
plain arrays, window 2, step 5                                              | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
plain arrays, window 5, step 5                                              | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
plain arrays, window 6, step 5                                              | share a sample: 1 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2 | WRONG
plain arrays, window 10, step 5                                             | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
plain arrays, window 11, step 5                                             | share a sample: 2 before, 2 after | the random split names 5 | the blocked split asks for a gap of 3 | WRONG
plain arrays, window 5, step 20                                             | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
plain arrays, window 1, step 1                                              | share a sample: 0 before, 0 after | the random split names 0 | the blocked split asks for a gap of 0
plain arrays, window 5, step 1                                              | share a sample: 4 before, 4 after | the random split names 8 | the blocked split asks for a gap of 4
10 samples per s, window 0.1 s, step 0.5 s                                  | share a sample: 0 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1 | WRONG
10 samples per s, window 0.5 s, step 0.5 s                                  | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
10 samples per s, window 0.6 s, step 0.5 s                                  | share a sample: 1 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2 | WRONG
10 samples per s, window 1.0 s, step 0.5 s                                  | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
100 and 20 samples per s, window 0.05 s, step 0.5 s                         | share a sample: 0 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1 | WRONG
100 and 20 samples per s, window 0.5 s, step 0.5 s                          | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
100 and 20 samples per s, window 0.55 s, step 0.5 s                         | share a sample: 1 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2 | WRONG
time stamps with jitter, 10 per s, window 0.1 s, step 0.5 s                 | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
time stamps with jitter, 10 per s, window 0.5 s, step 0.5 s                 | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
time stamps with jitter, 10 per s, window 0.6 s, step 0.5 s                 | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
an interpolation, 10 samples per s, window 0.5 s, step 0.5 s                | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
an interpolation, 10 samples per s, window 0.5 s, step 1.0 s                | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
spike trains, window 0.2 s, step 1.0 s                                      | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
spike trains, window 1.0 s, step 1.0 s                                      | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
spike trains, window 1.0 s, step 0.5 s                                      | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
a signal at 10 samples per s and spike trains, window 0.1 s, step 0.5 s     | share a sample: 0 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1 | WRONG
a signal at 10 samples per s and spike trains, window 0.5 s, step 0.5 s     | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
transfer entropy, history 1, stride 1                                       | share a sample: 1 before, 1 after | the random split names 2 | the blocked split asks for a gap of 1
transfer entropy, history 1, stride 5                                       | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
transfer entropy, history 4, stride 5                                       | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
transfer entropy, history 5, stride 5                                       | share a sample: 1 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2 | WRONG
transfer entropy, history 9, stride 5                                       | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
9 of 31 calls name another number of rows than their rows show

The output after the step F-101:

plain arrays, window 1, step 5                                              | share a sample: 0 before, 0 after | the random split names 0 | the blocked split asks for a gap of 0
plain arrays, window 2, step 5                                              | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
plain arrays, window 5, step 5                                              | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
plain arrays, window 6, step 5                                              | share a sample: 1 before, 1 after | the random split names 2 | the blocked split asks for a gap of 1
plain arrays, window 10, step 5                                             | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
plain arrays, window 11, step 5                                             | share a sample: 2 before, 2 after | the random split names 4 | the blocked split asks for a gap of 2
plain arrays, window 5, step 20                                             | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
plain arrays, window 1, step 1                                              | share a sample: 0 before, 0 after | the random split names 0 | the blocked split asks for a gap of 0
plain arrays, window 5, step 1                                              | share a sample: 4 before, 4 after | the random split names 8 | the blocked split asks for a gap of 4
10 samples per s, window 0.1 s, step 0.5 s                                  | share a sample: 0 before, 0 after | the random split names 0 | the blocked split asks for a gap of 0
10 samples per s, window 0.5 s, step 0.5 s                                  | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
10 samples per s, window 0.6 s, step 0.5 s                                  | share a sample: 1 before, 1 after | the random split names 2 | the blocked split asks for a gap of 1
10 samples per s, window 1.0 s, step 0.5 s                                  | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
100 and 20 samples per s, window 0.05 s, step 0.5 s                         | share a sample: 0 before, 0 after | the random split names 0 | the blocked split asks for a gap of 0
100 and 20 samples per s, window 0.5 s, step 0.5 s                          | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
100 and 20 samples per s, window 0.55 s, step 0.5 s                         | share a sample: 1 before, 1 after | the random split names 2 | the blocked split asks for a gap of 1
time stamps with jitter, 10 per s, window 0.1 s, step 0.5 s                 | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
time stamps with jitter, 10 per s, window 0.5 s, step 0.5 s                 | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
time stamps with jitter, 10 per s, window 0.6 s, step 0.5 s                 | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
an interpolation, 10 samples per s, window 0.5 s, step 0.5 s                | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
an interpolation, 10 samples per s, window 0.5 s, step 1.0 s                | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
spike trains, window 0.2 s, step 1.0 s                                      | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
spike trains, window 1.0 s, step 1.0 s                                      | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
spike trains, window 1.0 s, step 0.5 s                                      | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
a signal at 10 samples per s and spike trains, window 0.1 s, step 0.5 s     | share a sample: 0 before, 0 after | the random split names 0 | the blocked split asks for a gap of 0
a signal at 10 samples per s and spike trains, window 0.5 s, step 0.5 s     | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
transfer entropy, history 1, stride 1                                       | share a sample: 1 before, 1 after | the random split names 2 | the blocked split asks for a gap of 1
transfer entropy, history 1, stride 5                                       | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
transfer entropy, history 4, stride 5                                       | share a sample: 1 before, 0 after | the random split names 1 | the blocked split asks for a gap of 1
transfer entropy, history 5, stride 5                                       | share a sample: 1 before, 1 after | the random split names 2 | the blocked split asks for a gap of 1
transfer entropy, history 9, stride 5                                       | share a sample: 2 before, 1 after | the random split names 3 | the blocked split asks for a gap of 2
0 of 31 calls name another number of rows than their rows show
"""
import re
import warnings

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.training import trainer as trainer_module
from neural_mi.training.split import block_layout

QUIET = dict(show_progress=False, seed=0, device='cpu', model=nmi.Model(embedding_dim=2, hidden_dim=4, n_layers=1),
             training=nmi.Training(max_epochs=1))
N = 3000


def numbers(n=N):
    return np.arange(n, dtype=float)[:, None]


def continuous(rate, n=N, **settings):
    return nmi.Continuous(numbers(n), sample_rate=rate, **settings)


def jittered(rate, n=N):
    stamps = np.arange(n) / rate + np.random.default_rng(1).uniform(-0.02, 0.02, n) / rate
    return nmi.Continuous(numbers(n), timestamps=stamps)


def trains(seconds=300.0):
    return nmi.Spikes([np.sort(np.random.default_rng(k).uniform(0, seconds, int(20 * seconds))) for k in (1, 2)])


def windows(x, y, window_size, step_size):
    return lambda split: nmi.mi(x, y, window_size=window_size, step_size=step_size, split=split, **QUIET)


def over_time(history_window, stride):
    return lambda split: nmi.transfer_entropy(source=numbers(), target=numbers(), history_window=history_window,
                                              stride=stride, split=split, **QUIET)


CALLS = [
    *[(f'plain arrays, window {w}, step {s}', windows(numbers(), numbers(), w, s)) for w, s in
      ((1, 5), (2, 5), (5, 5), (6, 5), (10, 5), (11, 5), (5, 20), (1, 1), (5, 1))],
    *[(f'10 samples per s, window {w} s, step {s} s', windows(continuous(10), continuous(10), w, s)) for w, s in
      ((0.1, 0.5), (0.5, 0.5), (0.6, 0.5), (1.0, 0.5))],
    *[(f'100 and 20 samples per s, window {w} s, step {s} s', windows(continuous(100, 15000), continuous(20), w, s))
      for w, s in ((0.05, 0.5), (0.5, 0.5), (0.55, 0.5))],
    *[(f'time stamps with jitter, 10 per s, window {w} s, step {s} s', windows(jittered(10), jittered(10), w, s))
      for w, s in ((0.1, 0.5), (0.5, 0.5), (0.6, 0.5))],
    *[(f'an interpolation, 10 samples per s, window {w} s, step {s} s',
       windows(continuous(10, interpolation_method='linear'), continuous(10, interpolation_method='linear'), w, s))
      for w, s in ((0.5, 0.5), (0.5, 1.0))],
    *[(f'spike trains, window {w} s, step {s} s', windows(trains(), trains(), w, s)) for w, s in
      ((0.2, 1.0), (1.0, 1.0), (1.0, 0.5))],
    *[(f'a signal at 10 samples per s and spike trains, window {w} s, step {s} s',
       windows(continuous(10), trains(), w, s)) for w, s in ((0.1, 0.5), (0.5, 0.5))],
    *[(f'transfer entropy, history {h}, stride {s}', over_time(h, s)) for h, s in ((1, 1), (1, 5), (4, 5), (5, 5), (9, 5))],
]


def rows_and_warning(call, split, pattern):
    """The rows and the shifter that the call gives to its first split of rows, and what ``pattern`` finds."""
    seen = []
    original = trainer_module.split_rows
    datasets = []
    train = trainer_module.Trainer.train

    def spy(n_rows, settings, rows=None, shifter=None, rng=np.random):
        seen.append((n_rows, settings, rows, shifter))
        return original(n_rows, settings, rows, shifter, rng)

    def keep(self, dataset, *args, **kwargs):
        datasets.append((dataset.x_data, dataset.y_data))
        return train(self, dataset, *args, **kwargs)
    trainer_module.split_rows, trainer_module.Trainer.train = spy, keep
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            call(split)
    finally:
        trainer_module.split_rows, trainer_module.Trainer.train = original, train
    text = ' '.join(' '.join(str(w.message) for w in caught).split())
    return seen[0], datasets[0], re.search(pattern, text)


def held(rows):
    """The sample numbers of each row, over every signal of the row, as sets."""
    parts = [part for side in rows for part in (side if isinstance(side, tuple) else (side,))]
    flat = [np.asarray(part.reshape(part.shape[0], -1)) for part in parts]
    return [set(np.concatenate([f[i] for f in flat]).tolist()) for i in range(len(flat[0]))]


def counted(name, seen, rows):
    """The rows before and after the held-out row in the middle that share a sample with it at some shift."""
    n_rows, settings, geometry, shifter = seen
    middle, around = n_rows // 2, 40
    near = [i for i in range(middle - around, middle + around + 1) if i != middle and 0 <= i < n_rows]
    generator = torch.Generator().manual_seed(0)
    shifts = {0} if shifter is None else {shifter.random_shift(generator) for _ in range(3000)}
    if 'spike' in name or 'interpolation' in name:
        # The stretch of a window in place of its samples: spike times and an interpolation follow any time.
        starts = np.arange(n_rows) * geometry.step
        shared = {i for shift in shifts for i in near
                  if starts[i] + shift < starts[middle] + geometry.span and starts[middle] < starts[i] + shift + geometry.span}
    else:
        own, shared = held(rows)[middle], set()
        for shift in shifts:
            moved = held(shifter.windows_at(shift)) if shifter is not None else held(rows)
            shared |= {i for i in near if own & moved[i]}
    return sum(i < middle for i in shared), sum(i > middle for i in shared)


if __name__ == '__main__':
    wrong = 0
    for name, call in CALLS:
        seen, rows, said = rows_and_warning(call, nmi.Split(split_method='random'),
                                            r'shares samples with (?:up to (\d+) rows around it|the row before it)')
        named = 0 if said is None else int(said.group(1) or 1)
        (n_rows, settings, *_), _, asked = rows_and_warning(call, nmi.Split(split_gap_fraction=0.0),
                                                            r'to at least (\S+) \(currently')
        block = block_layout(n_rows, 0.9, 5, 0.0)[2]
        gap = 0 if asked is None else round(float(asked.group(1)) * block)
        before, after = counted(name, seen, rows)
        right = named == before + after and gap == before
        wrong += not right
        print(f'{name:75s} | share a sample: {before} before, {after} after | the random split names {named} | the '
              f'blocked split asks for a gap of {gap}{"" if right else " | WRONG"}')
    print(f'{wrong} of {len(CALLS)} calls name another number of rows than their rows show')
