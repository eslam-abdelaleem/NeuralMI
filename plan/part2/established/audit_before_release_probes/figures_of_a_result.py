"""What the figures of a result draw, for the entries R36 to R43 and for finding 13 of the audit before the release
(plan/part2/7_audit_before_release.md, step F-72).

Each case makes a result with a real call, draws its figure on the backend Agg and prints what the figure holds: the
numbers that the heatmap of the pairs writes in its cells, how often plt.show ran, the bands of a curve, the title, the
positions of a line, the panels of an animation, the warnings and the error of a call that stops. The estimates come
from Estimator('ksg') where no network is needed, so the script takes about half a minute.

Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/figures_of_a_result.py

OUTPUT_BEFORE (commit a483f36, before step F-72)

R36. The numbers in the cells of the heatmap of the pairs (a dot is a cell without a number)
  mi(x, y, pairwise=[(0, 0), (1, 1)])             . 0.000 0.000 | 0.000 . 0.000 | 0.000 0.000 .
  mi(x[:, :1], y[:, :1], pairwise=True)           .
  mi(x, y, pairwise=True)                         0.581 0.020 0.009 | 0.023 0.511 0.020 | 0.000 0.029 0.642
  mi(x, pairwise=True)                            . 0.011 0.028 | 0.011 . 0.000 | 0.028 0.000 .
  mi(x, pairwise=[(0, 1)])                        . 0.011 0.000 | 0.011 . 0.000 | 0.000 0.000 .
  mi(x, pairwise=[(0, 0), (0, 1)], lag=[2])       0.376 0.034 0.000 | 0.000 0.000 0.000 | 0.000 0.000 0.000
  transfer_entropy(s, pairwise=True)              0.000 0.684 0.000 | 0.000 0.000 0.000 | 0.000 0.000 0.000
  transfer_entropy(s, pairwise=True, both ways)   0.000 0.684 0.000 | 0.004 0.000 0.000 | 0.001 0.000 0.000
  transfer_entropy(noise, pairwise=True)          0.000 0.000 0.000 | 0.000 0.000 0.033 | 0.000 0.000 0.000
  mi(x, pairwise=True, rigorous)  cells with '±': 6

R37. How often compare(show=False) and compare(show=True) run plt.show
  compare([a, b], show=False) of two results over a lag: 2
  compare([a, b], show=True)  of two results over a lag: 3
  plot(show=False) of a result over a lag:               0
  plot(show=True)  of a result over a lag:               1

R38. The bands of a rigorous result over a lag, and compare() of a result with pairs
  plot():                bands with a width 1
  compare([r, r]):       bands with a width 0
  compare([p, p]) of results with pairs over lag=[0, 1]: runs, 2 warning(s)
        warning: FigureCanvasAgg is non-interactive, and thus cannot be shown
        warning: FigureCanvasAgg is non-interactive, and thus cannot be shown
        lines with [18, 18] points
  compare([d, d]) of results of dimensionality() over a grid: runs, 2 warning(s)
        warning: FigureCanvasAgg is non-interactive, and thus cannot be shown
        warning: FigureCanvasAgg is non-interactive, and thus cannot be shown
        lines with [6, 6] points

R39. The keywords title and figsize of plot()
  over a lag, plot(title='T'):                 stops: AttributeError: Line2D.set() got an unexpected keyword argument 'title'
  over a lag, plot(ax=ax, figsize=(3, 3)):     stops: AttributeError: Line2D.set() got an unexpected keyword argument 'figsize'
  over a lag, plot(figsize=(3, 3)):            runs, 0 warning(s)
        (3.0, 3.0)
  rigorous, plot(title='T'):                   runs, 0 warning(s)
        'Bias Correction via Extrapolation'
  one estimate, plot(ax=ax, figsize=(3, 3)):   runs, 0 warning(s)
        drawn

R40. plot() of a grid whose values are no numbers, of a grid that is not sorted and of a grid of mixed kinds
  {'hidden_dim': [[16], [16, 16]]}                                               stops: ValueError: setting an array element with a sequence.
  {'norm_layer': [None, 'layer']}                                                stops: TypeError: 'value' must be an instance of str or bytes, not a float
  {'hidden_dim': [16, 4, 8]}                                                     runs, 0 warning(s)
        x of the line [16.0, 4.0, 8.0], tick labels ['2', '4', '6', '8', '10', '12']
  {'activation': ['relu', 'gelu']}                                               stops: ValueError: could not convert string to float: 'relu'
  {'use_bias': [True, False]}                                                    runs, 0 warning(s)
        x of the line [1.0, 0.0], tick labels ['−1', '0', '1', '2']
  {'hidden_dim': [16, [16, 16]]}                                                 stops: ValueError: setting an array element with a sequence.
  {'hidden_dim': [[16], [16, 16]], 'embedding_dim': [2, 4]}                      runs, 0 warning(s)
        the first tick labels ['(16,)', '(16, 16)']
  {'hidden_dim': [16, [16, 16]], 'embedding_dim': [2, 4]}                        stops: TypeError: '<' not supported between instances of 'tuple' and 'int'
  {'norm_layer': [None, 'layer'], 'embedding_dim': [2, 4], 'hidden_dim': [8, 16]} runs, 0 warning(s)
        bars with the first tick labels ['norm_layer=layer, embedding_dim=2, hidden_dim=8', 'norm_layer=layer, embedding_dim=2, hidden_dim=16', 'norm_layer=layer, embedding_dim=4, hidden_dim=8']
  {'hidden_dim': [16, [16, 16]], 'embedding_dim': [2, 4], 'dropout': [0.0, 0.1]} stops: TypeError: 'values' is not ordered, please explicitly specify the categories order by passing in a categories argument.

R41 and finding 13. Keywords that a figure does not read
  one estimate, plot(colour='red', linewidth=9, kind='heatmap', nonsense=1): runs, 0 warning(s)
  one estimate, plot(kind='heatmap'): runs, 0 warning(s)
  one estimate, plot(direction_band=0.2): runs, 0 warning(s)
  pairs, plot(nonsense=1): stops: AttributeError: QuadMesh.set() got an unexpected keyword argument 'nonsense'
  pairs, plot(vmin=0.0, vmax=2.0, fmt='.1f'): runs, 0 warning(s)
  rigorous, plot(linewidth=9): runs, 0 warning(s)
  over a lag, plot(linewidth=9): runs, 0 warning(s)
  over a lag, plot(nonsense=1): stops: AttributeError: Line2D.set() got an unexpected keyword argument 'nonsense'
  compare([a, b], nonsense=1) of two estimates: runs, 0 warning(s)
  compare([a, b], nonsense=1) of two rigorous results: runs, 0 warning(s)
  plot_rigorous_fit(trainings, fit, no_such_keyword=3, linewidth=9): runs, 0 warning(s)
  plot_rigorous_fit(trainings, fit, title='T', figsize=(4, 3)): runs, 0 warning(s)
        'Bias Correction via Extrapolation'
  plot_dimensionality_curve(repeats, details, nonsense=1): runs, 0 warning(s)
  dimensionality(), plot(nonsense=1): runs, 0 warning(s)

R43. The iterations of t-SNE in plot_embeddings
  plot_embeddings(z, method='tsne', max_iter=300): stops: AttributeError: PathCollection.set() got an unexpected keyword argument 'max_iter'
  plot_embeddings(z, method='tsne', n_iter=300): stops: TypeError: TSNE.__init__() got an unexpected keyword argument 'n_iter'
  plot_embeddings(z, method='tsne', perplexity=10): runs, 0 warning(s)

R42. animate() and the labels of plot_embeddings()
  The result holds the embeddings of 512 of its 600 rows.
  animate(panels=['mi', 'spectrm', 'spectral_metrics', 'spectrum']): runs, 0 warning(s)
        panels ['Training History'], x labels ['Epoch']
  animate(panels=['mi', 'spectral_metrics', 'spectrum']): runs, 0 warning(s)
        panels ['Training History'], x labels ['Epoch']
  animate(n_components=4): stops: TypeError: Axes.scatter() got multiple values for argument 's'
  animate(n_components=1): stops: IndexError: index 1 is out of bounds for axis 1 with size 1
  animate(n_components=3) with Model(embedding_dim=2): stops: IndexError: index 2 is out of bounds for axis 1 with size 2
  animate(embedding_labels=<512 labels>): runs, 0 warning(s)
        panels ['Training History', 'Embeddings X'], x labels ['Epoch', 'PCA-1']
  animate(embedding_labels=<600 labels>): stops: ValueError: 'c' argument has 600 elements, which is inconsistent with 'x' and 'y' with size 512.
  animate(embedding_labels=<700 labels>): stops: ValueError: 'c' argument has 700 elements, which is inconsistent with 'x' and 'y' with size 512.
  animate(embedding_labels=<300 labels>): stops: ValueError: 'c' argument has 300 elements, which is inconsistent with 'x' and 'y' with size 512.
  animate(reduction='pca') with Model(embedding_dim=2): runs, 0 warning(s)
        panels ['Training History', 'Embeddings X'], x labels ['Epoch', 'PCA-1']
  animate(reduction='pac') with Model(embedding_dim=2): runs, 0 warning(s)
        panels ['Training History', 'Embeddings X'], x labels ['Epoch', 'PAC-1']
  animate(reduction='pac') with the default embedding_dim: stops: ValueError: reduction='pac' is not recognised. Choose 'pca', 'umap' or 'none'.
  animate(panels=['mi'], reduction='pac'): runs, 0 warning(s)
        panels ['Training History'], x labels ['Epoch']
  plot_embeddings(<2 columns>): x label runs, 0 warning(s)
        'NONE-1'
  this machine has ffmpeg: False
  animate(output_path='training.gif'): runs, 0 warning(s) | files written: ['training.gif']
  animate(output_path='training.mp4'): stops: FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg' | files written: []
  animate(output_path='training'): stops: ValueError: unknown file extension:  | files written: []

OUTPUT_AFTER (step F-72)

R36. The numbers in the cells of the heatmap of the pairs (a dot is a cell without a number)
  mi(x, y, pairwise=[(0, 0), (1, 1)])             0.581 0.000 0.000 | 0.000 0.511 0.000 | 0.000 0.000 0.000
  mi(x[:, :1], y[:, :1], pairwise=True)           0.581
  mi(x, y, pairwise=True)                         0.581 0.020 0.009 | 0.023 0.511 0.020 | 0.000 0.029 0.642
  mi(x, pairwise=True)                            . 0.011 0.028 | 0.011 . 0.000 | 0.028 0.000 .
  mi(x, pairwise=[(0, 1)])                        . 0.011 0.000 | 0.011 . 0.000 | 0.000 0.000 .
  mi(x, pairwise=[(0, 0), (0, 1)], lag=[2])       0.376 0.034 0.000 | 0.000 . 0.000 | 0.000 0.000 .
  transfer_entropy(s, pairwise=True)              . 0.684 0.000 | 0.000 . 0.000 | 0.000 0.000 .
  transfer_entropy(s, pairwise=True, both ways)   . 0.684 0.000 | 0.004 . 0.000 | 0.001 0.000 .
  transfer_entropy(noise, pairwise=True)          . 0.000 0.000 | 0.000 . 0.033 | 0.000 0.000 .
  mi(x, pairwise=True, rigorous)  cells with '±': 6

R37. How often compare(show=False) and compare(show=True) run plt.show
  compare([a, b], show=False) of two results over a lag: 0
  compare([a, b], show=True)  of two results over a lag: 1
  plot(show=False) of a result over a lag:               0
  plot(show=True)  of a result over a lag:               1

R38. The bands of a rigorous result over a lag, and compare() of a result with pairs
  plot():                bands with a width 1
  compare([r, r]):       bands with a width 2
  compare([p, p]) of results with pairs over lag=[0, 1]: stops: ValueError: Result 'Result 0' (index 0) has a figure for each configuration and no curve over lag. compare() overlays curves. Call result.plot() on each result.
  compare([d, d]) of results of dimensionality() over a grid: stops: ValueError: Result 'Result 0' (index 0) has a figure for each configuration and no curve over hidden_dim. compare() overlays curves. Call result.plot() on each result.

R39. The keywords title and figsize of plot()
  over a lag, plot(title='T'):                 runs, 0 warning(s)
        'T'
  over a lag, plot(ax=ax, figsize=(3, 3)):     runs, 1 warning(s)
        warning: plot() does not read figsize=(3, 3), because it draws into the axes that `ax` gives. The figure of these axes keeps its size.
        drawn
  over a lag, plot(figsize=(3, 3)):            runs, 0 warning(s)
        (3.0, 3.0)
  rigorous, plot(title='T'):                   runs, 0 warning(s)
        'T'
  one estimate, plot(ax=ax, figsize=(3, 3)):   runs, 1 warning(s)
        warning: plot() does not read figsize=(3, 3), because it draws into the axes that `ax` gives. The figure of these axes keeps its size.
        drawn

R40. plot() of a grid whose values are no numbers, of a grid that is not sorted and of a grid of mixed kinds
  {'hidden_dim': [[16], [16, 16]]}                                               runs, 0 warning(s)
        x of the line [0.0, 1.0], tick labels ['(16,)', '(16, 16)']
  {'norm_layer': [None, 'layer']}                                                runs, 0 warning(s)
        x of the line [0.0, 1.0], tick labels ['layer', 'nan']
  {'hidden_dim': [16, 4, 8]}                                                     runs, 0 warning(s)
        x of the line [4.0, 8.0, 16.0], tick labels ['2', '4', '6', '8', '10', '12']
  {'activation': ['relu', 'gelu']}                                               runs, 0 warning(s)
        x of the line [0.0, 1.0], tick labels ['gelu', 'relu']
  {'use_bias': [True, False]}                                                    runs, 0 warning(s)
        x of the line [0.0, 1.0], tick labels ['False', 'True']
  {'hidden_dim': [16, [16, 16]]}                                                 runs, 0 warning(s)
        x of the line [0.0, 1.0], tick labels ['16', '(16, 16)']
  {'hidden_dim': [[16], [16, 16]], 'embedding_dim': [2, 4]}                      runs, 0 warning(s)
        the first tick labels ['(16,)', '(16, 16)']
  {'hidden_dim': [16, [16, 16]], 'embedding_dim': [2, 4]}                        runs, 0 warning(s)
        the first tick labels ['16', '(16, 16)']
  {'norm_layer': [None, 'layer'], 'embedding_dim': [2, 4], 'hidden_dim': [8, 16]} runs, 0 warning(s)
        bars with the first tick labels ['norm_layer=layer, embedding_dim=2, hidden_dim=8', 'norm_layer=layer, embedding_dim=2, hidden_dim=16', 'norm_layer=layer, embedding_dim=4, hidden_dim=8']
  {'hidden_dim': [16, [16, 16]], 'embedding_dim': [2, 4], 'dropout': [0.0, 0.1]} runs, 0 warning(s)
        bars with the first tick labels ['hidden_dim=16, embedding_dim=2, dropout=0.0', 'hidden_dim=16, embedding_dim=2, dropout=0.1', 'hidden_dim=16, embedding_dim=4, dropout=0.0']

R41 and finding 13. Keywords that a figure does not read
  one estimate, plot(colour='red', linewidth=9, kind='heatmap', nonsense=1): stops: TypeError: plot() of a training curve takes no `colour`. No other part of the library has it. plot() of a training curve reads `ax`, `config_id`, `show`, `units`, `figsize` and `title`.
        warning: plot() does not read kind='heatmap' for the figure of one configuration. It chooses the figure of a result of several configurations over its swept keys.
  one estimate, plot(kind='heatmap'): runs, 1 warning(s)
        warning: plot() does not read kind='heatmap' for the figure of one configuration. It chooses the figure of a result of several configurations over its swept keys.
  one estimate, plot(direction_band=0.2): runs, 1 warning(s)
        warning: plot() does not read direction_band=0.2 for this figure. Only the figure of a transfer entropy estimated in both directions reads it.
  pairs, plot(nonsense=1): stops: AttributeError: QuadMesh.set() got an unexpected keyword argument 'nonsense'
  pairs, plot(vmin=0.0, vmax=2.0, fmt='.1f'): runs, 0 warning(s)
  rigorous, plot(linewidth=9): stops: TypeError: plot() of an extrapolation takes no `linewidth`. No other part of the library has it. plot() of an extrapolation reads `ax`, `config_id`, `show`, `units`, `figsize` and `title`.
  over a lag, plot(linewidth=9): runs, 0 warning(s)
  over a lag, plot(nonsense=1): stops: AttributeError: Line2D.set() got an unexpected keyword argument 'nonsense'
  compare([a, b], nonsense=1) of two estimates: stops: TypeError: compare() of training curves takes no `nonsense`. No other part of the library has it. compare() of training curves reads `labels`, `ax`, `show`, `units` and `figsize`.
  compare([a, b], nonsense=1) of two rigorous results: stops: TypeError: compare() of extrapolations takes no `nonsense`. No other part of the library has it. compare() of extrapolations reads `labels`, `ax`, `show`, `units`, `figsize` and `title`.
  plot_rigorous_fit(trainings, fit, no_such_keyword=3, linewidth=9): stops: TypeError: plot_rigorous_fit() takes no `no_such_keyword`. No other part of the library has it. plot_rigorous_fit() reads `trainings`, `fit`, `ax`, `units`, `show`, `label`, `color`, `figsize` and `title`.
  plot_rigorous_fit(trainings, fit, title='T', figsize=(4, 3)): runs, 0 warning(s)
        'T'
  plot_dimensionality_curve(repeats, details, nonsense=1): stops: TypeError: plot_dimensionality_curve() takes no `nonsense`. No other part of the library has it. plot_dimensionality_curve() reads `repeats`, `details`, `ax`, `show`, `units`, `figsize` and `title`.
  dimensionality(), plot(nonsense=1): stops: TypeError: plot() of the curve of dimensionality() takes no `nonsense`. No other part of the library has it. plot() of the curve of dimensionality() reads `ax`, `config_id`, `show`, `units`, `figsize` and `title`.

R43. The iterations of t-SNE in plot_embeddings
  plot_embeddings(z, method='tsne', max_iter=300): runs, 0 warning(s)
  plot_embeddings(z, method='tsne', n_iter=300): stops: TypeError: plot_embeddings(method='tsne') takes no `n_iter`, because the t-SNE of the installed scikit-learn has none. It takes the number of iterations as `max_iter`.
  plot_embeddings(z, method='tsne', perplexity=10): runs, 0 warning(s)

R42. animate() and the labels of plot_embeddings()
  The result holds the embeddings of 512 of its 600 rows.
  animate(panels=['mi', 'spectrm', 'spectral_metrics', 'spectrum']): stops: ValueError: animate(panels=...) must be a list of the panels 'mi', 'spectral_metrics', 'spectrum' and 'embeddings'. It is ['mi', 'spectrm', 'spectral_metrics', 'spectrum']. Did you mean 'spectrum'?
  animate(panels=['mi', 'spectral_metrics', 'spectrum']): runs, 2 warning(s)
        warning: panels includes 'spectral_metrics' but this repeat holds no 'embedding_spectrum_history'. Pass Output(track_embedding_spectrum=True) to record the spectrum of the embeddings per epoch. Removing the 'spectral_metrics' panel.
        warning: panels includes 'spectrum' but this repeat holds no 'embedding_spectrum_history'. Pass Output(track_embedding_spectrum=True) to record the spectrum of the embeddings per epoch. Removing the 'spectrum' panel.
        panels ['Training History'], x labels ['Epoch']
  animate(n_components=4): stops: ValueError: animate(n_components=...) must be 2 or 3. It is 4.
  animate(n_components=1): stops: ValueError: animate(n_components=...) must be 2 or 3. It is 1.
  animate(n_components=3) with Model(embedding_dim=2): stops: ValueError: animate(n_components=3) draws 3 dimensions of the embeddings, but the embeddings of this network have only 2.
  animate(embedding_labels=<512 labels>): runs, 0 warning(s)
        panels ['Training History', 'Embeddings X'], x labels ['Epoch', 'PCA-1']
  animate(embedding_labels=<600 labels>): runs, 0 warning(s)
        panels ['Training History', 'Embeddings X'], x labels ['Epoch', 'PCA-1']
  animate(embedding_labels=<700 labels>): runs, 0 warning(s)
        panels ['Training History', 'Embeddings X'], x labels ['Epoch', 'PCA-1']
  animate(embedding_labels=<300 labels>): stops: ValueError: animate(embedding_labels=...) holds 300 labels. The animation draws the first 512 rows of the data, so it needs a label for each of them.
  animate(reduction='pca') with Model(embedding_dim=2): runs, 0 warning(s)
        panels ['Training History', 'Embeddings X'], x labels ['Epoch', 'Dim 1']
  animate(reduction='pac') with Model(embedding_dim=2): stops: ValueError: reduction='pac' is not recognised. Choose 'pca', 'umap' or 'none'.
  animate(reduction='pac') with the default embedding_dim: stops: ValueError: reduction='pac' is not recognised. Choose 'pca', 'umap' or 'none'.
  animate(panels=['mi'], reduction='pac'): stops: ValueError: reduction='pac' is not recognised. Choose 'pca', 'umap' or 'none'.
  plot_embeddings(<2 columns>): x label runs, 0 warning(s)
        'Dim 1'
  this machine has ffmpeg: False
  animate(output_path='training.gif'): runs, 0 warning(s) | files written: ['training.gif']
  animate(output_path='training.mp4'): runs, 1 warning(s)
        warning: FFMpeg was not found and the animation is written with PillowWriter as a GIF, to 'training.gif'. Install ffmpeg to export MP4. | files written: ['training.gif']
  animate(output_path='training'): stops: ValueError: animate(output_path=...) must end in the extension of its format, as 'training.gif' and 'training.mp4' do. It is 'training'. | files written: []
"""
import os
import tempfile
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.animation
import matplotlib.pyplot as plt
import numpy as np

import neural_mi as nmi
from neural_mi.results import Results

nmi.set_verbosity('critical')
rng = np.random.default_rng(0)
N = 600
z = np.zeros((N, 3))
for t in range(1, N):
    z[t] = 0.8 * z[t - 1] + rng.standard_normal(3)
x = z + 0.5 * rng.standard_normal((N, 3))
y = np.roll(z, 1, axis=0) + 0.5 * rng.standard_normal((N, 3))
KSG = dict(estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)
FAST = dict(training=nmi.Training(max_epochs=4, batch_size=64), seed=0, n_workers=1, show_progress=False)
RIGOROUS = nmi.Rigorous(n_chunks=[1, 2, 3])


def quiet(call):
    """The value of ``call`` and the texts of the warnings that it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        value = call()
    return value, [str(w.message) for w in caught]


def outcome(call):
    """What ``call`` returns, or the error with which it stops, with the warnings that it gave. Matplotlib warns
    about an animation that is dropped before it is drawn. That warning belongs to this script and is left out."""
    value, error = None, None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            value = call()
        except Exception as raised:
            error = raised
    plt.close('all')
    said = [str(w.message) for w in caught if 'Animation was deleted' not in str(w.message)]
    head = (f"stops: {type(error).__name__}: {str(error)[:300]}" if error is not None else
            f"runs, {len(said)} warning(s)")
    return head + ''.join(f"\n        warning: {text[:300]}" for text in said) + (
        f"\n        {value}" if isinstance(value, str) else '')


def cells(result, **kwargs):
    """The number that the heatmap of the pairs writes in each cell, row by row. A dot is a cell without a number."""
    ax, _ = quiet(lambda: result.plot(show=False, **kwargs))
    matrix = np.asarray(result.details[result.config_ids[0] if 'config_id' not in kwargs else kwargs['config_id']]
                        ['estimate_matrix'])
    written = {(int(text.get_position()[1]), int(text.get_position()[0])): text.get_text().split('\n')[0]
               for text in ax.texts}
    plt.close('all')
    return ' | '.join(' '.join(written.get((row, col), '.') for col in range(matrix.shape[1]))
                      for row in range(matrix.shape[0]))


def shows(call):
    """How often ``call`` runs plt.show."""
    count, show = [0], plt.show
    plt.show = lambda *a, **k: count.__setitem__(0, count[0] + 1)
    try:
        quiet(call)
    finally:
        plt.show = show
        plt.close('all')
    return count[0]


def bands(ax):
    """The number of bands of ``ax`` with a width, a band being the area that fill_between draws."""
    wide = 0
    for collection in ax.collections:
        for path in collection.get_paths():
            heights = path.vertices[:, 1]
            if len(heights) > 4 and np.isfinite(heights).any() and np.nanmax(heights) > np.nanmin(heights):
                wide += 1
    return wide


print("R36. The numbers in the cells of the heatmap of the pairs (a dot is a cell without a number)")
both = quiet(lambda: nmi.mi(x, y, pairwise=[(0, 0), (1, 1)], **KSG))[0]
print("  mi(x, y, pairwise=[(0, 0), (1, 1)])            ", cells(both))
print("  mi(x[:, :1], y[:, :1], pairwise=True)          ", cells(quiet(lambda: nmi.mi(x[:, :1], y[:, :1], pairwise=True, **KSG))[0]))
print("  mi(x, y, pairwise=True)                        ", cells(quiet(lambda: nmi.mi(x, y, pairwise=True, **KSG))[0]))
print("  mi(x, pairwise=True)                           ", cells(quiet(lambda: nmi.mi(x, pairwise=True, **KSG))[0]))
print("  mi(x, pairwise=[(0, 1)])                       ", cells(quiet(lambda: nmi.mi(x, pairwise=[(0, 1)], **KSG))[0]))
lagged = quiet(lambda: nmi.mi(x, pairwise=[(0, 0), (0, 1)], lag=[2], **KSG))[0]
print("  mi(x, pairwise=[(0, 0), (0, 1)], lag=[2])      ", cells(lagged))
# In the series s the second channel follows the first one by one sample, so the first channel transfers to it.
s = np.column_stack([x[:, 0], y[:, 0], x[:, 1]])
one_way = quiet(lambda: nmi.transfer_entropy(s, history_window=2, pairwise=True, **KSG))[0]
print("  transfer_entropy(s, pairwise=True)             ", cells(one_way))
two_ways = quiet(lambda: nmi.transfer_entropy(s, history_window=2, pairwise=True, both_directions=True, **KSG))[0]
print("  transfer_entropy(s, pairwise=True, both ways)  ", cells(two_ways))
silent = quiet(lambda: nmi.transfer_entropy(rng.standard_normal((N, 3)), history_window=2, pairwise=True, **KSG))[0]
print("  transfer_entropy(noise, pairwise=True)         ", cells(silent))
fitted = quiet(lambda: nmi.mi(x, pairwise=True, rigorous=RIGOROUS, **KSG))[0]
ax, _ = quiet(lambda: fitted.plot(show=False))
print("  mi(x, pairwise=True, rigorous)  cells with '±':", sum('±' in text.get_text() for text in ax.texts))
plt.close('all')

print("\nR37. How often compare(show=False) and compare(show=True) run plt.show")
over_lag = quiet(lambda: nmi.mi(x, y, lag=[0, 1, 2], **KSG))[0]
print("  compare([a, b], show=False) of two results over a lag:", shows(lambda: Results.compare([over_lag, over_lag], show=False)))
print("  compare([a, b], show=True)  of two results over a lag:", shows(lambda: Results.compare([over_lag, over_lag], show=True)))
print("  plot(show=False) of a result over a lag:              ", shows(lambda: over_lag.plot(show=False)))
print("  plot(show=True)  of a result over a lag:              ", shows(lambda: over_lag.plot(show=True)))

print("\nR38. The bands of a rigorous result over a lag, and compare() of a result with pairs")
fit_over_lag = quiet(lambda: nmi.mi(x, y, lag=[0, 1, 2], rigorous=RIGOROUS, **KSG))[0]
ax, _ = quiet(lambda: fit_over_lag.plot(show=False))
print("  plot():                bands with a width", bands(ax))
plt.close('all')
ax, _ = quiet(lambda: Results.compare([fit_over_lag, fit_over_lag], show=False))
print("  compare([r, r]):       bands with a width", bands(ax))
plt.close('all')
pairs_over_lag = quiet(lambda: nmi.mi(x, y, pairwise=True, lag=[0, 1], **KSG))[0]
print("  compare([p, p]) of results with pairs over lag=[0, 1]:", outcome(
    lambda: f"lines with {[len(line.get_xdata()) for line in Results.compare([pairs_over_lag, pairs_over_lag], show=False).lines]} points"))
sizes = quiet(lambda: nmi.dimensionality(np.hstack([x, y]), embedding_dims=[1, 2], reference_dim=4, n_restarts=1,
                                         n_channel_splits=1, sweep_grid={'hidden_dim': [8, 16]}, **FAST))[0]
print("  compare([d, d]) of results of dimensionality() over a grid:", outcome(
    lambda: f"lines with {[len(line.get_xdata()) for line in Results.compare([sizes, sizes], show=False).lines]} points"))

print("\nR39. The keywords title and figsize of plot()")
print("  over a lag, plot(title='T'):                ", outcome(lambda: repr(over_lag.plot(show=False, title='T').get_title())))
_, axes = plt.subplots()
print("  over a lag, plot(ax=ax, figsize=(3, 3)):    ", outcome(lambda: over_lag.plot(ax=axes, show=False, figsize=(3, 3)) and 'drawn'))
print("  over a lag, plot(figsize=(3, 3)):           ", outcome(
    lambda: str(tuple(float(v) for v in over_lag.plot(show=False, figsize=(3, 3)).figure.get_size_inches()))))
one_fit = quiet(lambda: nmi.mi(x, y, rigorous=RIGOROUS, **KSG))[0]
print("  rigorous, plot(title='T'):                  ", outcome(lambda: repr(one_fit.plot(show=False, title='T').get_title())))
_, axes = plt.subplots()
print("  one estimate, plot(ax=ax, figsize=(3, 3)):  ", outcome(
    lambda: quiet(lambda: nmi.mi(x, y, **KSG))[0].plot(ax=axes, show=False, figsize=(3, 3)) and 'drawn'))

print("\nR40. plot() of a grid whose values are no numbers, of a grid that is not sorted and of a grid of mixed kinds")
for grid in ({'hidden_dim': [[16], [16, 16]]}, {'norm_layer': [None, 'layer']}, {'hidden_dim': [16, 4, 8]},
             {'activation': ['relu', 'gelu']}, {'use_bias': [True, False]}, {'hidden_dim': [16, [16, 16]]},
             {'hidden_dim': [[16], [16, 16]], 'embedding_dim': [2, 4]},
             {'hidden_dim': [16, [16, 16]], 'embedding_dim': [2, 4]},
             {'norm_layer': [None, 'layer'], 'embedding_dim': [2, 4], 'hidden_dim': [8, 16]},
             {'hidden_dim': [16, [16, 16]], 'embedding_dim': [2, 4], 'dropout': [0.0, 0.1]}):
    result = quiet(lambda: nmi.mi(x, y, sweep_grid=grid, **FAST))[0]

    def drawn():
        ax = result.plot(show=False)
        ax.figure.canvas.draw()
        if ax.lines:
            if ax.patches:
                return f"bars with the first tick labels {[t.get_text() for t in ax.get_xticklabels()][:3]}"
            return (f"x of the line {[float(v) for v in ax.lines[0].get_xdata()]}, "
                    f"tick labels {[t.get_text() for t in ax.get_xticklabels()][:6]}")
        return f"the first tick labels {[t.get_text() for t in ax.get_xticklabels()][:3]}"
    print(f"  {str(grid):78}", outcome(drawn))

print("\nR41 and finding 13. Keywords that a figure does not read")
one = quiet(lambda: nmi.mi(x, y, **FAST))[0]
print("  one estimate, plot(colour='red', linewidth=9, kind='heatmap', nonsense=1):", outcome(
    lambda: one.plot(show=False, colour='red', linewidth=9, kind='heatmap', nonsense=1) and None))
print("  one estimate, plot(kind='heatmap'):", outcome(lambda: one.plot(show=False, kind='heatmap') and None))
print("  one estimate, plot(direction_band=0.2):", outcome(lambda: one.plot(show=False, direction_band=0.2) and None))
print("  pairs, plot(nonsense=1):", outcome(lambda: both.plot(show=False, nonsense=1) and None))
print("  pairs, plot(vmin=0.0, vmax=2.0, fmt='.1f'):", outcome(lambda: both.plot(show=False, vmin=0.0, vmax=2.0, fmt='.1f') and None))
print("  rigorous, plot(linewidth=9):", outcome(lambda: one_fit.plot(show=False, linewidth=9) and None))
print("  over a lag, plot(linewidth=9):", outcome(lambda: over_lag.plot(show=False, linewidth=9) and None))
print("  over a lag, plot(nonsense=1):", outcome(lambda: over_lag.plot(show=False, nonsense=1) and None))
print("  compare([a, b], nonsense=1) of two estimates:", outcome(lambda: Results.compare([one, one], show=False, nonsense=1) and None))
print("  compare([a, b], nonsense=1) of two rigorous results:", outcome(
    lambda: Results.compare([one_fit, one_fit], show=False, nonsense=1) and None))
trainings, fit = one_fit.details[0]['trainings'], dict(one_fit.repeats.iloc[0])
print("  plot_rigorous_fit(trainings, fit, no_such_keyword=3, linewidth=9):", outcome(
    lambda: nmi.visualize.plot_rigorous_fit(trainings, fit, show=False, no_such_keyword=3, linewidth=9) and None))
print("  plot_rigorous_fit(trainings, fit, title='T', figsize=(4, 3)):", outcome(
    lambda: repr(nmi.visualize.plot_rigorous_fit(trainings, fit, show=False, title='T', figsize=(4, 3)).get_title())))
curve = quiet(lambda: nmi.dimensionality(np.hstack([x, y]), embedding_dims=[1, 2], reference_dim=4, n_restarts=1,
                                         n_channel_splits=1, **FAST))[0]
print("  plot_dimensionality_curve(repeats, details, nonsense=1):", outcome(
    lambda: nmi.visualize.plot_dimensionality_curve(curve.repeats, curve.details[0], show=False, nonsense=1) and None))
print("  dimensionality(), plot(nonsense=1):", outcome(lambda: curve.plot(show=False, nonsense=1) and None))

print("\nR43. The iterations of t-SNE in plot_embeddings")
points = rng.standard_normal((120, 6))
for name in ('max_iter', 'n_iter'):
    print(f"  plot_embeddings(z, method='tsne', {name}=300):", outcome(
        lambda: nmi.visualize.plot_embeddings(points, reduction_method='tsne', show=False, **{name: 300}) and None))
print("  plot_embeddings(z, method='tsne', perplexity=10):", outcome(
    lambda: nmi.visualize.plot_embeddings(points, reduction_method='tsne', show=False, perplexity=10) and None))


print("\nR42. animate() and the labels of plot_embeddings()")
RECORD = dict(training=nmi.Training(max_epochs=3, batch_size=64), seed=0, n_workers=1, show_progress=False)
tracked = quiet(lambda: nmi.mi(x, y, output=nmi.Output(track_embeddings=True), **RECORD))[0]
two_dims = quiet(lambda: nmi.mi(x, y, model=nmi.Model(embedding_dim=2), output=nmi.Output(track_embeddings=True),
                                **RECORD))[0]


def panels_of(animation):
    """The titles of the panels of an animation and the label of the first axis of each."""
    return (f"panels {[ax.get_title() for ax in animation._fig.axes if ax.get_title()]}, "
            f"x labels {[ax.get_xlabel() for ax in animation._fig.axes if ax.get_title()]}")


print(f"  The result holds the embeddings of {tracked.get('embedding_track_n')} of its {N} rows.")
for chosen in (['mi', 'spectrm', 'spectral_metrics', 'spectrum'], ['mi', 'spectral_metrics', 'spectrum']):
    print(f"  animate(panels={chosen}):", outcome(lambda: panels_of(tracked.animate(show=False, panels=chosen))))
for count in (4, 1):
    print(f"  animate(n_components={count}):", outcome(lambda: panels_of(tracked.animate(show=False, n_components=count))))
print("  animate(n_components=3) with Model(embedding_dim=2):", outcome(
    lambda: panels_of(two_dims.animate(show=False, n_components=3))))
for count in (512, N, 700, 300):
    print(f"  animate(embedding_labels=<{count} labels>):", outcome(
        lambda: panels_of(tracked.animate(show=False, embedding_labels=np.arange(count) % 3))))
for reduction in ('pca', 'pac'):
    print(f"  animate(reduction={reduction!r}) with Model(embedding_dim=2):", outcome(
        lambda: panels_of(two_dims.animate(show=False, reduction_method=reduction))))
print("  animate(reduction='pac') with the default embedding_dim:", outcome(
    lambda: panels_of(tracked.animate(show=False, reduction_method='pac'))))
print("  animate(panels=['mi'], reduction='pac'):", outcome(
    lambda: panels_of(tracked.animate(show=False, panels=['mi'], reduction_method='pac'))))
print("  plot_embeddings(<2 columns>): x label", outcome(
    lambda: repr(nmi.visualize.plot_embeddings(points[:, :2], show=False).get_xlabel())))
print("  this machine has ffmpeg:", matplotlib.animation.writers.is_available('ffmpeg'))
folder = tempfile.mkdtemp()
for name in ('training.gif', 'training.mp4', 'training'):
    said = outcome(lambda: tracked.animate(show=False, panels=['mi'], output_path=os.path.join(folder, name)) and None)
    print(f"  animate(output_path='{name}'):", said.replace(folder + os.sep, ''), "| files written:", sorted(os.listdir(folder)))
    for written in os.listdir(folder):
        os.remove(os.path.join(folder, written))
os.rmdir(folder)
