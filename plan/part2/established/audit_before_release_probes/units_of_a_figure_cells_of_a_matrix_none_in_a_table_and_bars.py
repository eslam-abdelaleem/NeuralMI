"""The units of a figure, the entries of a matrix of pairs, a None of a grid in the tables of a result and the bars of a
training in a worker.

The script runs calls of the points 13, 14, 30 and 31 and of the finding R255 of `7_audit_before_release.md`. It prints
what a user reads. Run it as `python units_of_a_figure_cells_of_a_matrix_none_in_a_table_and_bars.py 2>/dev/null`. It
takes about twelve seconds.

The output before the step F-104 (commit f5743e4, 27 Dec 2026):

1. The units of a figure: the bar and its label
   a result of 0.402 bits, plot(units=None): [0.402], label 'MI (None)'
   a result of 0.402 bits, plot(units='bits'): [0.402], label 'MI (bits)'
   a result of 0.402 bits, plot(units='nats'): [0.402], label 'MI (nats)'
   a result of 0.279 nats, plot(units=None): [0.279], label 'MI (None)'
   a result of 0.279 nats, plot(units='bits'): [0.279], label 'MI (bits)'
   a result of 0.279 nats, plot(units='nats'): [0.279], label 'MI (nats)'
   compare() of the same two estimates in bits and in nats, units=None: {'bits': [0.333, 0.324], 'nats': [0.231, 0.225]}, label 'MI (bits)'
   compare() of the same two estimates in bits and in nats, units='nats': {'bits': [0.333, 0.324], 'nats': [0.231, 0.225]}, label 'MI (nats)'
2. The entries of a matrix of pairs: what the heatmap writes and the range of summary()
   mi(x, y, pairwise=[(0, 0)]): 6 entries, 3 × 2, range 0.0000 to 0.1671 bits
   mi(x, pairwise=[(0, 1)]): 6 entries, 3 × 3, range 0.0000 to 0.0001 bits
   mi(x, pairwise=[(0, 1)], lag=1): 6 entries, 3 × 3, range 0.0000 to 0.0001 bits
   transfer_entropy(x, pairwise=True): 6 entries, 3 × 3, range 0.0000 to 0.0127 bits
   transfer_entropy(x, both_directions=True): 6 entries, 3 × 3, range 0.0000 to 0.0127 bits
   two directions with the half-widths 0.077 and 0.085: ['0.000 ± 0.077', '0.000 ± 0.077']
3. A None of a grid in the tables
   sweep_grid={'norm_layer': [None, 'layer']}: dataframe [nan, 'layer'], repeats [nan, 'layer'], loaded [nan, 'layer']
   sweep_grid={'scheduler': [None, 'cosine']}: dataframe [nan, 'cosine'], repeats [nan, 'cosine'], loaded [nan, 'cosine']
   sweep_grid={'hidden_dim_y': [None, 8]}: dataframe [nan, 8.0], repeats [nan, 8.0], loaded [nan, 8.0]
   sweep_grid={'n_layers': [0, 1]}: dataframe [0, 1], repeats [0, 1], loaded [0, 1]
4. The bars of three trainings: one for the list and one for the epochs of each training
   n_workers=1: ['MI', 'Training']
   n_workers=2: ['MI', 'Training']

The output after the step F-104:

1. The units of a figure: the bar and its label
   a result of 0.402 bits, plot(units=None): [0.402], label 'MI (bits)'
   a result of 0.402 bits, plot(units='bits'): [0.402], label 'MI (bits)'
   a result of 0.402 bits, plot(units='nats'): [0.279], label 'MI (nats)'
   a result of 0.279 nats, plot(units=None): [0.279], label 'MI (nats)'
   a result of 0.279 nats, plot(units='bits'): [0.402], label 'MI (bits)'
   a result of 0.279 nats, plot(units='nats'): [0.279], label 'MI (nats)'
   compare() of the same two estimates in bits and in nats, units=None: {'bits': [0.333, 0.324], 'nats': [0.333, 0.324]}, label 'MI (bits)'
   compare() of the same two estimates in bits and in nats, units='nats': {'bits': [0.231, 0.225], 'nats': [0.231, 0.225]}, label 'MI (nats)'
2. The entries of a matrix of pairs: what the heatmap writes and the range of summary()
   mi(x, y, pairwise=[(0, 0)]): 1 entry, 3 × 2, range 0.1671 to 0.1671 bits
   mi(x, pairwise=[(0, 1)]): 2 entries, 3 × 3, range 0.0001 to 0.0001 bits
   mi(x, pairwise=[(0, 1)], lag=1): 1 entry, 3 × 3, range 0.0001 to 0.0001 bits
   transfer_entropy(x, pairwise=True): 3 entries, 3 × 3, range 0.0001 to 0.0127 bits
   transfer_entropy(x, both_directions=True): 6 entries, 3 × 3, range 0.0000 to 0.0127 bits
   two directions with the half-widths 0.077 and 0.085: ['0.000 ± 0.077', '0.000 ± 0.085']
3. A None of a grid in the tables
   sweep_grid={'norm_layer': [None, 'layer']}: dataframe [None, 'layer'], repeats [None, 'layer'], loaded [None, 'layer']
   sweep_grid={'scheduler': [None, 'cosine']}: dataframe [None, 'cosine'], repeats [None, 'cosine'], loaded [None, 'cosine']
   sweep_grid={'hidden_dim_y': [None, 8]}: dataframe [None, 8], repeats [None, 8], loaded [None, 8]
   sweep_grid={'n_layers': [0, 1]}: dataframe [0, 1], repeats [0, 1], loaded [0, 1]
4. The bars of three trainings: one for the list and one for the epochs of each training
   n_workers=1: ['MI', 'Training']
   n_workers=2: ['MI']
"""
import io
import os
import subprocess
import sys
import tempfile
import warnings
from contextlib import redirect_stdout

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import neural_mi as nmi

RNG = np.random.default_rng(0)
SHARED = RNG.standard_normal((500, 3))
X = SHARED + RNG.standard_normal((500, 3))
Y = SHARED[:, :2] + RNG.standard_normal((500, 2))
GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), seed=0, show_progress=False)
NETWORK = dict(model=nmi.Model(hidden_dim=8, n_layers=1, embedding_dim=2),
               training=nmi.Training(max_epochs=2, batch_size=64), seed=0, device='cpu', show_progress=False)


def heights(ax):
    return [round(float(bar.get_height()), 3) for bar in ax.patches]


def units_of_a_figure():
    print('1. The units of a figure: the bar and its label')
    results = {units: nmi.mi(X, Y, output=nmi.Output(units=units), **GAUSSIAN) for units in ('bits', 'nats')}
    for units, result in results.items():
        for asked in (None, 'bits', 'nats'):
            ax = result.plot(units=asked, show=False)
            print(f"   a result of {result.estimate:.3f} {units}, plot(units={asked!r}): "
                  f"{heights(ax)}, label {ax.get_ylabel()!r}")
            plt.close('all')
    curves = {units: nmi.mi(X, Y, output=nmi.Output(units=units), sweep_grid={'n_neighbors': [3, 5]},
                            estimator=nmi.Estimator('ksg'), seed=0, show_progress=False) for units in ('bits', 'nats')}
    for asked in (None, 'nats'):
        settings = {} if asked is None else {'units': asked}
        ax = nmi.Results.compare([curves['bits'], curves['nats']], labels=['bits', 'nats'], show=False, **settings)
        lines = {line.get_label(): np.round(line.get_ydata(), 3).tolist() for line in ax.get_lines()
                 if len(line.get_ydata()) == 2}
        print(f"   compare() of the same two estimates in bits and in nats, units={asked!r}: {lines}, label "
              f"{ax.get_ylabel()!r}")
        plt.close('all')


def entries_of_a_matrix():
    print('2. The entries of a matrix of pairs: what the heatmap writes and the range of summary()')
    calls = {
        'mi(x, y, pairwise=[(0, 0)])': lambda: nmi.mi(X, Y, pairwise=[(0, 0)], **GAUSSIAN),
        'mi(x, pairwise=[(0, 1)])': lambda: nmi.mi(X, pairwise=[(0, 1)], **GAUSSIAN),
        'mi(x, pairwise=[(0, 1)], lag=1)': lambda: nmi.mi(X, pairwise=[(0, 1)], lag=1, **GAUSSIAN),
        'transfer_entropy(x, pairwise=True)': lambda: nmi.transfer_entropy(X, pairwise=True, history_window=1,
                                                                           **GAUSSIAN),
        'transfer_entropy(x, both_directions=True)': lambda: nmi.transfer_entropy(
            X, pairwise=True, history_window=1, both_directions=True, **GAUSSIAN),
    }
    for name, call in calls.items():
        result = call()
        figure = result.plot(show=False)
        axes = figure.axes if hasattr(figure, 'axes') and isinstance(figure.axes, list) else [figure]
        written = [text.get_text() for ax in axes for text in ax.texts]
        said = io.StringIO()
        with redirect_stdout(said):
            result.summary()
        line = next(line.split(':', 1)[1].strip() for line in said.getvalue().split('\n') if 'matrix' in line)
        print(f"   {name}: {len(written)} {'entry' if len(written) == 1 else 'entries'}, {line}")
        plt.close('all')
    noise = np.random.default_rng(3).standard_normal((200, 2))
    result = nmi.transfer_entropy(noise, pairwise=True, history_window=1, both_directions=True, seed=0,
                                  rigorous=nmi.Rigorous(n_chunks=[1, 2, 3], min_fit_points=2),
                                  estimator=nmi.Estimator('ksg'), show_progress=False)
    [fit] = result.dataframe.to_dict(orient='records')
    written = [text.get_text().replace('\n', ' ') for text in result.plot(show=False).texts]
    print(f"   two directions with the half-widths {fit['estimate_error']:.3f} and {fit['estimate_reverse_error']:.3f}: "
          f"{written}")
    plt.close('all')


def none_in_a_table():
    print('3. A None of a grid in the tables')
    grids = {'norm_layer': [None, 'layer'], 'scheduler': [None, 'cosine'], 'hidden_dim_y': [None, 8], 'n_layers': [0, 1]}
    for key, values in grids.items():
        result = nmi.mi(X, Y, sweep_grid={key: values}, **NETWORK)
        with tempfile.TemporaryDirectory() as folder:
            result.save(os.path.join(folder, 'result'))
            [name] = os.listdir(folder)
            loaded = nmi.Results.load(os.path.join(folder, name))
        print(f"   sweep_grid={{{key!r}: {values}}}: dataframe {result.dataframe[key].tolist()}, repeats "
              f"{result.repeats[key].tolist()}, loaded {loaded.dataframe[key].tolist()}")


BARS = """
import sys
import numpy as np
import neural_mi as nmi
if __name__ == '__main__':
    x = np.random.default_rng(0).standard_normal((400, 3))
    nmi.mi(x, x + 1, n_repeats=3, n_workers=int(sys.argv[1]), seed=0, device='cpu', show_progress=True,
           training=nmi.Training(max_epochs=15, batch_size=32), model=nmi.Model(hidden_dim=8, n_layers=1))
"""


def bars_of_a_worker():
    print('4. The bars of three trainings: one for the list and one for the epochs of each training')
    with tempfile.TemporaryDirectory() as folder:
        script = os.path.join(folder, 'bars.py')
        with open(script, 'w') as file:
            file.write(BARS)
        for workers in (1, 2):
            told = subprocess.run([sys.executable, script, str(workers)], capture_output=True, text=True,
                                  env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)})
            bars = {line.split(':')[0].split('|')[0].strip() for line in told.stderr.replace('\r', '\n').split('\n')
                    if '%|' in line}
            print(f"   n_workers={workers}: {sorted(bars)}")


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        units_of_a_figure()
        entries_of_a_matrix()
        none_in_a_table()
        bars_of_a_worker()
