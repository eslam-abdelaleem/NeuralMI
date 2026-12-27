"""What do the figures, the summary and ``best`` of a result show and refuse?

The script follows the entries R133, R134, R135, R136, R138 and R180 to R182 of
plan/part2/7_audit_before_release.md. The signals of every part are 200 rows of two channels, y = x + noise, and a
third signal of noise. A line of a call that stops ends with the number of figures that are open after it.

- Part 1 prints the lines of summary() of coding_precision() for one configuration and for a grid, in bits and in
  nats. In its first three calls the MI never falls below the threshold (R182).
- Part 2 calls plot() with each kind on grids of one, two and three keys, on grids of two keys of which one has a
  single value and on grids that write a value twice (R134, R136). Then it calls plot() without a kind on lags, on
  rigorous results and on the levels of a corruption, and it calls compare() (R136, R181).
- Part 3 passes values that exist and values that do not exist to kind, method and reduction (R135).
- Part 4 reads best of results that have a held-out MI and of results that have none (R138).
- Part 5 prints the texts that the figures and the summary write for a missing value of a swept key. The last lines
  give the public plots a column of objects with None and one with NaN (R133).
- Part 6 counts the figures that are open after a call that stops (R180).

Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/the_figures_and_the_summary.py

A copy of the script in a worktree of an earlier commit prints the lines of that commit. The output was recorded
with pandas 3.0.5.

OUTPUT_BEFORE (commit dab26d3)
PART 1. summary() of coding_precision() (R182)
  one configuration: Baseline MI : 0.003825 bits / Threshold MI: 0.003442 bits
  a grid: Baseline MI : 0.0006879 bits  (configuration 0) / Threshold MI: 0.0006191 bits  (configuration 0) / Baseline MI : 0.001502 bits  (configuration 1) / Threshold MI: 0.001352 bits  (configuration 1)
  nats, a grid: Baseline MI : 0.0004768 nats  (configuration 0) / Threshold MI: 0.0004292 nats  (configuration 0) / Baseline MI : 0.001041 nats  (configuration 1) / Threshold MI: 0.0009368 nats  (configuration 1)
  a level is found: Baseline MI : 0.6449 bits / Coding precision τ: 8 / Threshold MI: 0.5804 bits
PART 2. plot() and compare() over swept keys (R134, R136, R181)
  one key, kind=None: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  one key, kind=line: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  one key, kind=heatmap: ValueError: kind='heatmap' needs exactly 2 swept keys, found 1: ['hidden_dim']. Use kind='bar' for 3 or more. [open figures: 1]
  one key, kind=bar: 'MI vs. Hidden Dim', 2 lines, 2 bars, 1 collections, x ticks ['hidden_dim=4', 'hidden_dim=8']
  two keys, kind=None: 'MI vs. Hidden Dim × Embedding Dim', 0 lines, 0 bars, 1 collections, x ticks ['4', '8']
  two keys, kind=line: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  two keys, kind=heatmap: 'MI vs. Hidden Dim × Embedding Dim', 0 lines, 0 bars, 1 collections, x ticks ['4', '8']
  two keys, kind=bar: 'MI vs. Hidden Dim, Embedding Dim', 2 lines, 4 bars, 1 collections, x ticks ['hidden_dim=4, embedding_dim=2', 'hidden_dim=4, embedding_dim=4', 'hidden_dim=8, embedding_dim=2', 'hidden_dim=8, embedding_dim=4']
  two keys, the second with one value, kind=None: 'MI vs. Hidden Dim × Embedding Dim', 0 lines, 0 bars, 1 collections, x ticks ['4', '8']
  two keys, the second with one value, kind=line: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  two keys, the second with one value, kind=heatmap: 'MI vs. Hidden Dim × Embedding Dim', 0 lines, 0 bars, 1 collections, x ticks ['4', '8']
  two keys, the second with one value, kind=bar: 'MI vs. Hidden Dim, Embedding Dim', 2 lines, 2 bars, 1 collections, x ticks ['hidden_dim=4, embedding_dim=2', 'hidden_dim=8, embedding_dim=2']
  two keys, the first with one value, kind=None: 'MI vs. Embedding Dim × Hidden Dim', 0 lines, 0 bars, 1 collections, x ticks ['2']
  two keys, the first with one value, kind=line: 'MI vs. Embedding Dim', 1 lines, 0 bars, 1 collections, x ticks 11
  two keys, the first with one value, kind=heatmap: 'MI vs. Embedding Dim × Hidden Dim', 0 lines, 0 bars, 1 collections, x ticks ['2']
  two keys, the first with one value, kind=bar: 'MI vs. Embedding Dim, Hidden Dim', 2 lines, 2 bars, 1 collections, x ticks ['embedding_dim=2, hidden_dim=4', 'embedding_dim=2, hidden_dim=8']
  three keys, kind=None: 'MI vs. Hidden Dim, Embedding Dim, N Layers', 2 lines, 8 bars, 1 collections, x ticks ['hidden_dim=4, embedding_dim=2, n_layers=1', 'hidden_dim=4, embedding_dim=2, n_layers=2', 'hidden_dim=4, embedding_dim=4, n_layers=1', 'hidden_dim=4, embedding_dim=4, n_layers=2', 'hidden_dim=8, embedding_dim=2, n_layers=1', 'hidden_dim=8, embedding_dim=2, n_layers=2', 'hidden_dim=8, embedding_dim=4, n_layers=1', 'hidden_dim=8, embedding_dim=4, n_layers=2']
  three keys, kind=line: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  three keys, kind=heatmap: ValueError: kind='heatmap' needs exactly 2 swept keys, found 3: ['hidden_dim', 'embedding_dim', 'n_layers']. Use kind='bar' for 3 or more. [open figures: 1]
  three keys, kind=bar: 'MI vs. Hidden Dim, Embedding Dim, N Layers', 2 lines, 8 bars, 1 collections, x ticks ['hidden_dim=4, embedding_dim=2, n_layers=1', 'hidden_dim=4, embedding_dim=2, n_layers=2', 'hidden_dim=4, embedding_dim=4, n_layers=1', 'hidden_dim=4, embedding_dim=4, n_layers=2', 'hidden_dim=8, embedding_dim=2, n_layers=1', 'hidden_dim=8, embedding_dim=2, n_layers=2', 'hidden_dim=8, embedding_dim=4, n_layers=1', 'hidden_dim=8, embedding_dim=4, n_layers=2']
  one key, a value twice, kind=None: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  one key, a value twice, kind=line: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  one key, a value twice, kind=heatmap: ValueError: kind='heatmap' needs exactly 2 swept keys, found 1: ['hidden_dim']. Use kind='bar' for 3 or more. [open figures: 1]
  one key, a value twice, kind=bar: 'MI vs. Hidden Dim', 2 lines, 3 bars, 1 collections, x ticks ['hidden_dim=4', 'hidden_dim=4', 'hidden_dim=8']
  two keys, a value twice, kind=None: ValueError: Index contains duplicate entries, cannot reshape [open figures: 1]
  two keys, a value twice, kind=line: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  two keys, a value twice, kind=heatmap: ValueError: Index contains duplicate entries, cannot reshape [open figures: 1]
  two keys, a value twice, kind=bar: 'MI vs. Hidden Dim, Embedding Dim', 2 lines, 6 bars, 1 collections, x ticks ['hidden_dim=4, embedding_dim=2', 'hidden_dim=4, embedding_dim=2', 'hidden_dim=4, embedding_dim=4', 'hidden_dim=4, embedding_dim=4', 'hidden_dim=8, embedding_dim=2', 'hidden_dim=8, embedding_dim=4']
  plot_sweep_heatmap of the value twice: ValueError: Index contains duplicate entries, cannot reshape [open figures: 0]
  lags, kind=None: 'MI vs. Lag', 1 lines, 0 bars, 1 collections, x ticks ['−1', '0', '1', '2']
  lags, rigorous, kind=None: 'MI vs. Lag', 1 lines, 0 bars, 1 collections, x ticks ['−1', '0', '1', '2']
  rigorous grid of one key, kind=None: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks 9
  rigorous, one configuration, kind=None: 'Bias Correction via Extrapolation', 5 lines, 0 bars, 2 collections, x ticks ['1', '2']
  corruption levels, kind=None: 'MI against timing corruption', 2 lines, 0 bars, 0 collections, x ticks 11
  compare, one key twice: ([[4.0, 8.0], [4.0, 8.0]], 'Hidden Dim')
  compare, two keys twice: ValueError: Result 'Result 0' (index 0) is indexed by ['hidden_dim', 'embedding_dim']. compare() overlays results over exactly one swept key. Call result.plot() on each result. [open figures: 1]
  compare, one value of the second key: ValueError: Result 'Result 0' (index 0) is indexed by ['hidden_dim', 'embedding_dim']. compare() overlays results over exactly one swept key. Call result.plot() on each result. [open figures: 1]
  compare, two different keys: ([[4.0, 8.0], [2.0, 4.0]], 'Embedding Dim')
PART 3. A choice of a figure that does not exist (R135)
  plot(kind='pie'): ValueError: Unknown kind='pie'. Expected 'line', 'heatmap' or 'bar'. [open figures: 1]
  plot(kind='Line'): ValueError: Unknown kind='Line'. Expected 'line', 'heatmap' or 'bar'. [open figures: 1]
  plot(kind=3): ValueError: Unknown kind='3'. Expected 'line', 'heatmap' or 'bar'. [open figures: 1]
  plot_embeddings(method='pac'): ValueError: method='pac' is not recognised. Choose from 'auto', 'none', 'pca', 'tsne', 'umap'. [open figures: 0]
  plot_embeddings(method='PCA'): ValueError: method='PCA' is not recognised. Choose from 'auto', 'none', 'pca', 'tsne', 'umap'. [open figures: 0]
  plot_embeddings(method=None): ValueError: method='None' is not recognised. Choose from 'auto', 'none', 'pca', 'tsne', 'umap'. [open figures: 0]
  plot_embeddings(method='auto'): 1
  plot_embeddings(method='none'): 1
  plot_embeddings(method='pca'): 1
  animate(reduction='pac'): ValueError: reduction='pac' is not recognised. Choose 'pca', 'umap' or 'none'. [open figures: 0]
  animate(reduction=None): ValueError: reduction='None' is not recognised. Choose 'pca', 'umap' or 'none'. [open figures: 0]
  animate(reduction='pca'): FuncAnimation
  animate(reduction='none'): FuncAnimation
PART 4. result.best (R138)
  mi, ksg: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. The gamma ladder reports a fit. [open figures: 0]
  mi, network, rigorous: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. The gamma ladder reports a fit. [open figures: 0]
  mi, ksg, rigorous: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. The gamma ladder reports a fit. [open figures: 0]
  mi, every training fails: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. The gamma ladder reports a fit. [open figures: 0]
  conditional_mi, network: ValueError: best ranks the configurations by their held-out MI. A difference quantity has a held-out MI for each of its terms and none of its own. Compare the sum of the held-out values of its terms in details[config_id]['trainings'], one row per term. [open figures: 0]
  conditional_mi, ksg: ValueError: best ranks the configurations by their held-out MI. A difference quantity has a held-out MI for each of its terms and none of its own. Compare the sum of the held-out values of its terms in details[config_id]['trainings'], one row per term. [open figures: 0]
  conditional_mi, network, rigorous: ValueError: best ranks the configurations by their held-out MI. A difference quantity has a held-out MI for each of its terms and none of its own. Compare the sum of the held-out values of its terms in details[config_id]['trainings'], one row per term. [open figures: 0]
  transfer_entropy, ksg: ValueError: best ranks the configurations by their held-out MI. A difference quantity has a held-out MI for each of its terms and none of its own. Compare the sum of the held-out values of its terms in details[config_id]['trainings'], one row per term. [open figures: 0]
  interaction_information, network: ValueError: best ranks the configurations by their held-out MI. A difference quantity has a held-out MI for each of its terms and none of its own. Compare the sum of the held-out values of its terms in details[config_id]['trainings'], one row per term. [open figures: 0]
  pairs, ksg: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. The gamma ladder reports a fit. [open figures: 0]
  mi, network: 1 rows
  dimensionality: 3 rows
  coding_precision: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. The gamma ladder reports a fit. [open figures: 0]
PART 5. A missing value of a swept key (R133)
  norm_layer, kind=line: ['layer', 'nan']
  norm_layer, kind=bar: ['norm_layer=layer', 'norm_layer=nan']
  norm_layer and hidden_dim, heatmap: ['layer', 'nan']
  norm_layer, summary: Best by held-out MI : norm_layer=layer (0.3301 bits held out) / Within Evaluation(band_within_se=1e+09) standard errors of it: / norm_layer=nan (0.0031 bits held out)
  objects with None, curve: ['layer', 'None']
  objects with None, heatmap: ['layer', 'None']
  objects with None, bar: ['norm_layer=layer', 'norm_layer=None']
  objects with NaN, curve: ['layer', 'nan']
  objects with NaN, heatmap: ['layer', 'nan']
  objects with NaN, bar: ['norm_layer=layer', 'norm_layer=nan']
PART 6. The figures that are open after a call that stops (R180)
  config_id=9: ValueError: config_id=9 is not in this result. It holds [0, 1]. [open figures: 1]
  a keyword that the training curve does not read: TypeError: plot() of a training curve takes no `linewidth`. No other part of the library has it. plot() of a training curve reads `ax`, `config_id`, `show`, `units`, `figsize` and `title`. [open figures: 1]
  a keyword that matplotlib does not take: AttributeError: Line2D.set() got an unexpected keyword argument 'nonsense' [open figures: 1]
  the same keyword for the matrix of the pairs: AttributeError: QuadMesh.set() got an unexpected keyword argument 'nonsense' [open figures: 1]
  compare with pairs: ValueError: Result 'Result 0' (index 0) is indexed by no swept key. compare() overlays results over exactly one swept key. Call result.plot() on each result. [open figures: 1]
  animate(panels=9): TypeError: 'int' object is not iterable [open figures: 0]

OUTPUT_AFTER
PART 1. summary() of coding_precision() (R182)
  one configuration: Baseline MI : 0.003825 bits / Coding precision τ: (none) / Threshold MI: 0.003442 bits
  a grid: Baseline MI : 0.0006879 bits  (configuration 0) / Coding precision τ: (none)  (configuration 0) / Threshold MI: 0.0006191 bits  (configuration 0) / Baseline MI : 0.001502 bits  (configuration 1) / Coding precision τ: (none)  (configuration 1) / Threshold MI: 0.001352 bits  (configuration 1)
  nats, a grid: Baseline MI : 0.0004768 nats  (configuration 0) / Coding precision τ: (none)  (configuration 0) / Threshold MI: 0.0004292 nats  (configuration 0) / Baseline MI : 0.001041 nats  (configuration 1) / Coding precision τ: (none)  (configuration 1) / Threshold MI: 0.0009368 nats  (configuration 1)
  a level is found: Baseline MI : 0.6449 bits / Coding precision τ: 8 / Threshold MI: 0.5804 bits
PART 2. plot() and compare() over swept keys (R134, R136, R181)
  one key, kind=None: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  one key, kind=line: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  one key, kind=heatmap: ValueError: kind='heatmap' needs exactly 2 swept keys, found 1: ['hidden_dim']. Use kind='bar' for 3 or more. [open figures: 0]
  one key, kind=bar: 'MI vs. Hidden Dim', 2 lines, 2 bars, 1 collections, x ticks ['hidden_dim=4', 'hidden_dim=8']
  two keys, kind=None: 'MI vs. Hidden Dim × Embedding Dim', 0 lines, 0 bars, 1 collections, x ticks ['4', '8']
  two keys, kind=line: ValueError: kind='line' needs exactly 1 swept key with several values, found 2: ['hidden_dim', 'embedding_dim']. Use kind='heatmap' or kind='bar'. [open figures: 0]
  two keys, kind=heatmap: 'MI vs. Hidden Dim × Embedding Dim', 0 lines, 0 bars, 1 collections, x ticks ['4', '8']
  two keys, kind=bar: 'MI vs. Hidden Dim, Embedding Dim', 2 lines, 4 bars, 1 collections, x ticks ['hidden_dim=4, embedding_dim=2', 'hidden_dim=4, embedding_dim=4', 'hidden_dim=8, embedding_dim=2', 'hidden_dim=8, embedding_dim=4']
  two keys, the second with one value, kind=None: 'MI vs. Hidden Dim × Embedding Dim', 0 lines, 0 bars, 1 collections, x ticks ['4', '8']
  two keys, the second with one value, kind=line: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  two keys, the second with one value, kind=heatmap: 'MI vs. Hidden Dim × Embedding Dim', 0 lines, 0 bars, 1 collections, x ticks ['4', '8']
  two keys, the second with one value, kind=bar: 'MI vs. Hidden Dim, Embedding Dim', 2 lines, 2 bars, 1 collections, x ticks ['hidden_dim=4, embedding_dim=2', 'hidden_dim=8, embedding_dim=2']
  two keys, the first with one value, kind=None: 'MI vs. Embedding Dim × Hidden Dim', 0 lines, 0 bars, 1 collections, x ticks ['2']
  two keys, the first with one value, kind=line: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  two keys, the first with one value, kind=heatmap: 'MI vs. Embedding Dim × Hidden Dim', 0 lines, 0 bars, 1 collections, x ticks ['2']
  two keys, the first with one value, kind=bar: 'MI vs. Embedding Dim, Hidden Dim', 2 lines, 2 bars, 1 collections, x ticks ['embedding_dim=2, hidden_dim=4', 'embedding_dim=2, hidden_dim=8']
  three keys, kind=None: 'MI vs. Hidden Dim, Embedding Dim, N Layers', 2 lines, 8 bars, 1 collections, x ticks ['hidden_dim=4, embedding_dim=2, n_layers=1', 'hidden_dim=4, embedding_dim=2, n_layers=2', 'hidden_dim=4, embedding_dim=4, n_layers=1', 'hidden_dim=4, embedding_dim=4, n_layers=2', 'hidden_dim=8, embedding_dim=2, n_layers=1', 'hidden_dim=8, embedding_dim=2, n_layers=2', 'hidden_dim=8, embedding_dim=4, n_layers=1', 'hidden_dim=8, embedding_dim=4, n_layers=2']
  three keys, kind=line: ValueError: kind='line' needs exactly 1 swept key with several values, found 3: ['hidden_dim', 'embedding_dim', 'n_layers']. Use kind='bar'. [open figures: 0]
  three keys, kind=heatmap: ValueError: kind='heatmap' needs exactly 2 swept keys, found 3: ['hidden_dim', 'embedding_dim', 'n_layers']. Use kind='bar' for 3 or more. [open figures: 0]
  three keys, kind=bar: 'MI vs. Hidden Dim, Embedding Dim, N Layers', 2 lines, 8 bars, 1 collections, x ticks ['hidden_dim=4, embedding_dim=2, n_layers=1', 'hidden_dim=4, embedding_dim=2, n_layers=2', 'hidden_dim=4, embedding_dim=4, n_layers=1', 'hidden_dim=4, embedding_dim=4, n_layers=2', 'hidden_dim=8, embedding_dim=2, n_layers=1', 'hidden_dim=8, embedding_dim=2, n_layers=2', 'hidden_dim=8, embedding_dim=4, n_layers=1', 'hidden_dim=8, embedding_dim=4, n_layers=2']
  one key, a value twice, kind=None: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  one key, a value twice, kind=line: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks ['3', '4', '5', '6', '7', '8', '9']
  one key, a value twice, kind=heatmap: ValueError: kind='heatmap' needs exactly 2 swept keys, found 1: ['hidden_dim']. Use kind='bar' for 3 or more. [open figures: 0]
  one key, a value twice, kind=bar: 'MI vs. Hidden Dim', 2 lines, 3 bars, 1 collections, x ticks ['hidden_dim=4', 'hidden_dim=4', 'hidden_dim=8']
  two keys, a value twice, kind=None: ValueError: A heatmap has one cell for each pair of values of hidden_dim and embedding_dim, but 2 rows have hidden_dim=4 and embedding_dim=2. plot(kind='bar') and plot_sweep_bar() draw every row. [open figures: 0]
  two keys, a value twice, kind=line: ValueError: kind='line' needs exactly 1 swept key with several values, found 2: ['hidden_dim', 'embedding_dim']. Use kind='heatmap' or kind='bar'. [open figures: 0]
  two keys, a value twice, kind=heatmap: ValueError: A heatmap has one cell for each pair of values of hidden_dim and embedding_dim, but 2 rows have hidden_dim=4 and embedding_dim=2. plot(kind='bar') and plot_sweep_bar() draw every row. [open figures: 0]
  two keys, a value twice, kind=bar: 'MI vs. Hidden Dim, Embedding Dim', 2 lines, 6 bars, 1 collections, x ticks ['hidden_dim=4, embedding_dim=2', 'hidden_dim=4, embedding_dim=2', 'hidden_dim=4, embedding_dim=4', 'hidden_dim=4, embedding_dim=4', 'hidden_dim=8, embedding_dim=2', 'hidden_dim=8, embedding_dim=4']
  plot_sweep_heatmap of the value twice: ValueError: A heatmap has one cell for each pair of values of hidden_dim and embedding_dim, but 2 rows have hidden_dim=4 and embedding_dim=2. plot(kind='bar') and plot_sweep_bar() draw every row. [open figures: 0]
  lags, kind=None: 'MI vs. Lag', 1 lines, 0 bars, 1 collections, x ticks ['−1', '0', '1', '2']
  lags, rigorous, kind=None: 'MI vs. Lag', 1 lines, 0 bars, 1 collections, x ticks ['−1', '0', '1', '2']
  rigorous grid of one key, kind=None: 'MI vs. Hidden Dim', 1 lines, 0 bars, 1 collections, x ticks 9
  rigorous, one configuration, kind=None: 'Bias Correction via Extrapolation', 5 lines, 0 bars, 2 collections, x ticks ['1', '2']
  corruption levels, kind=None: 'MI against timing corruption', 2 lines, 0 bars, 0 collections, x ticks 11
  compare, one key twice: ([[4.0, 8.0], [4.0, 8.0]], 'Hidden Dim')
  compare, two keys twice: ValueError: Result 'Result 0' (index 0) is indexed by ['hidden_dim', 'embedding_dim']. compare() overlays results over exactly one swept key. Call result.plot() on each result. [open figures: 0]
  compare, one value of the second key: ([[4.0, 8.0], [4.0, 8.0]], 'Hidden Dim')
  compare, two different keys: ValueError: compare() overlays curves over the same swept key. The key of result 'Result 0' (index 0) is hidden_dim. The key of result 'Result 1' (index 1) is embedding_dim. Call result.plot() on each result. [open figures: 0]
PART 3. A choice of a figure that does not exist (R135)
  plot(kind='pie'): ValueError: plot(kind=...) must be one of 'line', 'heatmap' or 'bar'. It is 'pie'. [open figures: 0]
  plot(kind='Line'): ValueError: plot(kind=...) must be one of 'line', 'heatmap' or 'bar'. It is 'Line'. Did you mean 'line'? [open figures: 0]
  plot(kind=3): TypeError: plot(kind=...) must be one of 'line', 'heatmap' or 'bar'. It is 3. [open figures: 0]
  plot_embeddings(method='pac'): ValueError: plot_embeddings(method=...) must be one of 'auto', 'none', 'pca', 'tsne' or 'umap'. It is 'pac'. [open figures: 0]
  plot_embeddings(method='PCA'): ValueError: plot_embeddings(method=...) must be one of 'auto', 'none', 'pca', 'tsne' or 'umap'. It is 'PCA'. Did you mean 'pca'? [open figures: 0]
  plot_embeddings(method=None): TypeError: plot_embeddings(method=...) must be one of 'auto', 'none', 'pca', 'tsne' or 'umap'. It is None. [open figures: 0]
  plot_embeddings(method='auto'): 1
  plot_embeddings(method='none'): 1
  plot_embeddings(method='pca'): 1
  animate(reduction='pac'): ValueError: animate(reduction=...) must be one of 'pca', 'umap' or 'none'. It is 'pac'. [open figures: 0]
  animate(reduction=None): TypeError: animate(reduction=...) must be one of 'pca', 'umap' or 'none'. It is None. [open figures: 0]
  animate(reduction='pca'): FuncAnimation
  animate(reduction='none'): FuncAnimation
PART 4. result.best (R138)
  mi, ksg: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. [open figures: 0]
  mi, network, rigorous: ValueError: best ranks the configurations by their held-out MI. This result has none. The gamma ladder reports a fit. [open figures: 0]
  mi, ksg, rigorous: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. The gamma ladder reports a fit. [open figures: 0]
  mi, every training fails: ValueError: best ranks the configurations by their held-out MI. This result has none. No network of this result gave a held-out MI. [open figures: 0]
  conditional_mi, network: ValueError: best ranks the configurations by their held-out MI. A difference quantity has a held-out MI for each of its terms and none of its own. Compare the sum of the held-out values of its terms in details[config_id]['trainings'], one row per term. [open figures: 0]
  conditional_mi, ksg: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. [open figures: 0]
  conditional_mi, network, rigorous: ValueError: best ranks the configurations by their held-out MI. This result has none. The gamma ladder reports a fit. [open figures: 0]
  transfer_entropy, ksg: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. [open figures: 0]
  interaction_information, network: ValueError: best ranks the configurations by their held-out MI. A difference quantity has a held-out MI for each of its terms and none of its own. Compare the sum of the held-out values of its terms in details[config_id]['trainings'], one row per term. [open figures: 0]
  pairs, ksg: ValueError: best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. [open figures: 0]
  mi, network: 1 rows
  dimensionality: 3 rows
  coding_precision: ValueError: best ranks the configurations by their held-out MI. This result has none. coding_precision() measures how the MI of a trained network falls as its inputs are corrupted. It records no held-out MI. [open figures: 0]
PART 5. A missing value of a swept key (R133)
  norm_layer, kind=line: ['layer', 'None']
  norm_layer, kind=bar: ['norm_layer=layer', 'norm_layer=None']
  norm_layer and hidden_dim, heatmap: ['layer', 'None']
  norm_layer, summary: Best by held-out MI : norm_layer=layer (0.3301 bits held out) / Within Evaluation(band_within_se=1e+09) standard errors of it: / norm_layer=None (0.0031 bits held out)
  objects with None, curve: ['layer', 'None']
  objects with None, heatmap: ['layer', 'None']
  objects with None, bar: ['norm_layer=layer', 'norm_layer=None']
  objects with NaN, curve: ['layer', 'None']
  objects with NaN, heatmap: ['layer', 'None']
  objects with NaN, bar: ['norm_layer=layer', 'norm_layer=None']
PART 6. The figures that are open after a call that stops (R180)
  config_id=9: ValueError: config_id=9 is not in this result. It holds [0, 1]. [open figures: 0]
  a keyword that the training curve does not read: TypeError: plot() of a training curve takes no `linewidth`. No other part of the library has it. plot() of a training curve reads `ax`, `config_id`, `show`, `units`, `figsize` and `title`. [open figures: 0]
  a keyword that matplotlib does not take: AttributeError: Line2D.set() got an unexpected keyword argument 'nonsense' [open figures: 0]
  the same keyword for the matrix of the pairs: AttributeError: QuadMesh.set() got an unexpected keyword argument 'nonsense' [open figures: 0]
  compare with pairs: ValueError: Result 'Result 0' (index 0) is indexed by no swept key. compare() overlays results over exactly one swept key. Call result.plot() on each result. [open figures: 0]
  animate(panels=9): TypeError: 'int' object is not iterable [open figures: 0]
"""
import contextlib
import io
import logging
import os
import sys
import warnings

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import neural_mi as nmi
from neural_mi.visualize import plot_embeddings, plot_sweep_bar, plot_sweep_curve, plot_sweep_heatmap

warnings.filterwarnings('ignore')
logging.getLogger('neural_mi').setLevel(logging.CRITICAL)

rng = np.random.default_rng(0)
X = rng.standard_normal((200, 2))
Y = X + rng.standard_normal((200, 2))
W = rng.standard_normal((200, 2))
NET = dict(training=nmi.Training(max_epochs=2), seed=0, show_progress=False)
KSG = dict(estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)
RIG = dict(rigorous=nmi.Rigorous(n_chunks=[1, 2]))


def line(name, call):
    try:
        out = call()
    except Exception as error:
        out = f"{type(error).__name__}: {error} [open figures: {len(plt.get_fignums())}]"
    print(f"  {name}: {out}")
    plt.close('all')


def drawn(result, **kwargs):
    ax = result.plot(show=False, **kwargs)
    ticks = [t.get_text() for t in ax.get_xticklabels()]
    title = ax.get_title().replace('\n', ' ')
    return (f"'{title}', {len(ax.lines)} lines, {len(ax.patches)} bars, {len(ax.collections)} collections, "
            f"x ticks {ticks if len(ticks) <= 8 else len(ticks)}")


def ticks(ax):
    return [t.get_text() for t in ax.get_xticklabels()]


def curves(ax):
    return [[float(x) for x in curve.get_xdata()] for curve in ax.lines], ax.get_xlabel()


def summary(result):
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        result.summary()
    return ' / '.join(row.strip() for row in text.getvalue().splitlines()
                      if row.strip() and not row.startswith('─') and 'rows' not in row and 'NeuralMI' not in row)


def grid(keys):
    return nmi.mi(X, Y, sweep_grid=keys, **NET)


print("PART 1. summary() of coding_precision() (R182)")
for name, more in (('one configuration', {}), ('a grid', {'sweep_grid': {'hidden_dim': [4, 8]}}),
                   ('nats, a grid', {'sweep_grid': {'hidden_dim': [4, 8]}, 'output': nmi.Output(units='nats')})):
    line(name, lambda: summary(nmi.coding_precision(X, Y, corruption_levels=[0.5, 8.0], **more, **NET)))
line('a level is found', lambda: summary(nmi.coding_precision(
    X, Y, corruption_levels=[0.5, 8.0], training=nmi.Training(max_epochs=30), seed=0, show_progress=False)))

print("PART 2. plot() and compare() over swept keys (R134, R136, R181)")
results = {
    'one key': grid({'hidden_dim': [4, 8]}),
    'two keys': grid({'hidden_dim': [4, 8], 'embedding_dim': [2, 4]}),
    'two keys, the second with one value': grid({'hidden_dim': [4, 8], 'embedding_dim': [2]}),
    'two keys, the first with one value': grid({'embedding_dim': [2], 'hidden_dim': [4, 8]}),
    'three keys': grid({'hidden_dim': [4, 8], 'embedding_dim': [2, 4], 'n_layers': [1, 2]}),
    'one key, a value twice': grid({'hidden_dim': [4, 8, 4]}),
    'two keys, a value twice': grid({'hidden_dim': [4, 8, 4], 'embedding_dim': [2, 4]}),
}
for name, result in results.items():
    for kind in (None, 'line', 'heatmap', 'bar'):
        line(f"{name}, kind={kind}", lambda: drawn(result, **({} if kind is None else {'kind': kind})))
line("plot_sweep_heatmap of the value twice",
     lambda: ticks(plot_sweep_heatmap(results['two keys, a value twice'].dataframe, 'hidden_dim', 'embedding_dim',
                                      show=False)))
for name, call in (('lags', lambda: nmi.mi(X, Y, lag=[0, 1], **KSG)),
                   ('lags, rigorous', lambda: nmi.mi(X, Y, lag=[0, 1], **RIG, **KSG)),
                   ('rigorous grid of one key', lambda: nmi.mi(X, Y, sweep_grid={'hidden_dim': [4, 8]}, **RIG, **NET)),
                   ('rigorous, one configuration', lambda: nmi.mi(X, Y, **RIG, **KSG))):
    line(f"{name}, kind=None", lambda: drawn(call()))
line("corruption levels, kind=None", lambda: drawn(nmi.coding_precision(X, Y, corruption_levels=[0.5, 8.0], **NET)))

for name, pair in (('one key twice', ('one key', 'one key')), ('two keys twice', ('two keys', 'two keys')),
                   ('one value of the second key', ('two keys, the second with one value',) * 2),
                   ('two different keys', ('one key', 'embedding_dim'))):
    results.setdefault('embedding_dim', grid({'embedding_dim': [2, 4]}))
    line(f"compare, {name}", lambda: curves(nmi.Results.compare([results[key] for key in pair], show=False)))

print("PART 3. A choice of a figure that does not exist (R135)")
one = nmi.mi(X, Y, **NET)
for kind in ('pie', 'Line', 3):
    line(f"plot(kind={kind!r})", lambda: drawn(results['one key'], kind=kind))
for method in ('pac', 'PCA', None):
    line(f"plot_embeddings(method={method!r})", lambda: len(plot_embeddings(X, reduction_method=method, show=False).collections))
for method in ('auto', 'none', 'pca'):
    line(f"plot_embeddings(method={method!r})", lambda: len(plot_embeddings(X, reduction_method=method, show=False).collections))
for reduction in ('pac', None, 'pca', 'none'):
    line(f"animate(reduction={reduction!r})", lambda: type(one.animate(reduction_method=reduction, show=False)).__name__)

print("PART 4. result.best (R138)")


def best(call):
    return f"{len(call().best)} rows"


for name, call in (
        ('mi, ksg', lambda: nmi.mi(X, Y, **KSG)),
        ('mi, network, rigorous', lambda: nmi.mi(X, Y, **RIG, **NET)),
        ('mi, ksg, rigorous', lambda: nmi.mi(X, Y, **RIG, **KSG)),
        ('mi, every training fails',
         lambda: nmi.mi(X, Y, training=nmi.Training(max_epochs=2, learning_rate=1e30), seed=0, show_progress=False)),
        ('conditional_mi, network', lambda: nmi.conditional_mi(X, Y, given=W, **NET)),
        ('conditional_mi, ksg', lambda: nmi.conditional_mi(X, Y, given=W, **KSG)),
        ('conditional_mi, network, rigorous', lambda: nmi.conditional_mi(X, Y, given=W, **RIG, **NET)),
        ('transfer_entropy, ksg', lambda: nmi.transfer_entropy(source=X, target=Y, history_window=1, **KSG)),
        ('interaction_information, network', lambda: nmi.interaction_information(X, Y, W, **NET)),
        ('pairs, ksg', lambda: nmi.mi(X, pairwise=True, **KSG)),
        ('mi, network', lambda: one),
        ('dimensionality', lambda: nmi.dimensionality(X, embedding_dims=[1, 2], reference_dim=4, **NET)),
        ('coding_precision', lambda: nmi.coding_precision(X, Y, corruption_levels=[0.5, 8.0], **NET))):
    line(name, lambda: best(call))

print("PART 5. A missing value of a swept key (R133)")
with_none = grid({'norm_layer': [None, 'layer']})
for kind in ('line', 'bar'):
    line(f"norm_layer, kind={kind}", lambda: ticks(with_none.plot(kind=kind, show=False)))
both = grid({'norm_layer': [None, 'layer'], 'hidden_dim': [4, 8]})
line("norm_layer and hidden_dim, heatmap", lambda: ticks(both.plot(show=False)))
with_none.settings['band_within_se'] = 1e9
line("norm_layer, summary", lambda: summary(with_none))
for name, column in (('objects with None', pd.Series([None, 'layer'], dtype=object)),
                     ('objects with NaN', pd.Series([np.nan, 'layer'], dtype=object))):
    frame = pd.DataFrame({'norm_layer': column, 'hidden_dim': [4, 4], 'estimate_mean': [0.1, 0.2],
                          'estimate_std': [0.0, 0.0]})
    line(f"{name}, curve", lambda: ticks(plot_sweep_curve(frame, 'norm_layer', show=False)))
    line(f"{name}, heatmap", lambda: ticks(plot_sweep_heatmap(frame, 'norm_layer', 'hidden_dim', show=False)))
    line(f"{name}, bar", lambda: ticks(plot_sweep_bar(frame, ['norm_layer'], show=False)))

print("PART 6. The figures that are open after a call that stops (R180)")
pairs = nmi.mi(X, pairwise=True, **KSG)
for name, call in (('config_id=9', lambda: results['one key'].plot(config_id=9, show=False)),
                   ('a keyword that the training curve does not read', lambda: one.plot(show=False, linewidth=2)),
                   ('a keyword that matplotlib does not take', lambda: results['one key'].plot(show=False, nonsense=1)),
                   ('the same keyword for the matrix of the pairs', lambda: pairs.plot(show=False, nonsense=1)),
                   ('compare with pairs', lambda: nmi.Results.compare([pairs, pairs], show=False)),
                   ('animate(panels=9)', lambda: one.animate(panels=9, show=False))):
    line(name, call)
