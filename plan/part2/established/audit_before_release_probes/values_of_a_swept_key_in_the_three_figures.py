"""What the three figures over the swept keys draw for each kind of value of a key, for the entry R40 of the audit
before the release (plan/part2/7_audit_before_release.md, step F-72).

A result over several configurations is drawn as a line for one key, as a heatmap for two keys and as bars for more
(`plot_sweep_curve`, `plot_sweep_heatmap` and `plot_sweep_bar` of neural_mi/visualize/plot.py). The script gives each
figure a table with one row for each configuration, in the order in which a grid writes the rows. The estimate of a
row is 0.1 times its number in that order, so a drawn estimate says which row it is. The script prints the order in
which each figure draws the values of the key, or the error with which the figure stops.

Run it with `python plan/part2/established/audit_before_release_probes/values_of_a_swept_key_in_the_three_figures.py`.

Output on the code before the step (commit a483f36):

integers: [16, 4, 8]
  line    x [16.0, 4.0, 8.0] under ['2', '4', '6', '8', '10', '12'], estimates [0.1, 0.2, 0.3]
  heatmap columns ['4', '8', '16'], first row ['0.300', '0.500', '0.100']
  bars    ['4', '4', '8', '8', '16', '16']
floats: [0.5, 0.1, 0.25]
  line    x [0.5, 0.1, 0.25] under ['0.05', '0.10', '0.15', '0.20', '0.25', '0.30'], estimates [0.1, 0.2, 0.3]
  heatmap columns ['0.1', '0.25', '0.5'], first row ['0.300', '0.500', '0.100']
  bars    ['0.1', '0.1', '0.25', '0.25', '0.5', '0.5']
whole floats: [2.0, 1.0, 3.0]
  line    x [2.0, 1.0, 3.0] under ['0', '1', '2', '3', '4'], estimates [0.1, 0.2, 0.3]
  heatmap columns ['1.0', '2.0', '3.0'], first row ['0.300', '0.100', '0.500']
  bars    ['1.0', '1.0', '2.0', '2.0', '3.0', '3.0']
True and False: [True, False]
  line    x [1.0, 0.0] under ['−1', '0', '1', '2'], estimates [0.1, 0.2]
  heatmap columns ['False', 'True'], first row ['0.300', '0.100']
  bars    ['False', 'False', 'True', 'True']
names: ['relu', 'gelu', 'tanh']
  line    stops: ValueError: could not convert string to float: 'relu'
  heatmap columns ['gelu', 'relu', 'tanh'], first row ['0.300', '0.100', '0.500']
  bars    ['gelu', 'gelu', 'relu', 'relu', 'tanh', 'tanh']
a name and no value: [None, 'layer']
  line    stops: TypeError: 'value' must be an instance of str or bytes, not a float
  heatmap columns ['layer', 'nan'], first row ['0.300', '0.100']
  bars    ['layer', 'layer', 'nan', 'nan']
a number and no value: [nan, 0.1]
  line    x [nan, 0.1] under ['0.094', '0.096', '0.098', '0.100', '0.102', '0.104'], estimates [0.1, 0.2]
  heatmap columns ['0.1', 'nan'], first row ['0.300', '0.100']
  bars    ['0.1', '0.1', 'nan', 'nan']
lists of widths (tuples): [(16, 16), (16,)]
  line    stops: ValueError: setting an array element with a sequence.
  heatmap columns ['(16,)', '(16, 16)'], first row ['0.300', '0.100']
  bars    ['(16,)', '(16,)', '(16, 16)', '(16, 16)']
a width and lists of widths: [16, (16, 16), (8,)]
  line    stops: ValueError: setting an array element with a sequence.
  heatmap stops: TypeError: '<' not supported between instances of 'tuple' and 'int'
  bars    stops: TypeError: 'values' is not ordered, please explicitly specify the categories order by passing in a ca
lists of widths (lists): [[16, 16], [16]]
  line    stops: ValueError: setting an array element with a sequence.
  heatmap stops: TypeError: unhashable type: 'list'
  bars    stops: TypeError: unhashable type: 'list'
a value written twice: [4, 8, 4]
  line    x [4.0, 8.0, 4.0] under ['3', '4', '5', '6', '7', '8'], estimates [0.1, 0.2, 0.3]
  heatmap stops: ValueError: Index contains duplicate entries, cannot reshape
  bars    ['4', '4', '4', '4', '8', '8']

Output on the code after the step:

integers: [16, 4, 8]
  line    x [4.0, 8.0, 16.0] under ['2', '4', '6', '8', '10', '12'], estimates [0.2, 0.3, 0.1]
  heatmap columns ['4', '8', '16'], first row ['0.300', '0.500', '0.100']
  bars    ['4', '4', '8', '8', '16', '16']
floats: [0.5, 0.1, 0.25]
  line    x [0.1, 0.25, 0.5] under ['0.05', '0.10', '0.15', '0.20', '0.25', '0.30'], estimates [0.2, 0.3, 0.1]
  heatmap columns ['0.1', '0.25', '0.5'], first row ['0.300', '0.500', '0.100']
  bars    ['0.1', '0.1', '0.25', '0.25', '0.5', '0.5']
whole floats: [2.0, 1.0, 3.0]
  line    x [1.0, 2.0, 3.0] under ['0', '1', '2', '3', '4'], estimates [0.2, 0.1, 0.3]
  heatmap columns ['1.0', '2.0', '3.0'], first row ['0.300', '0.100', '0.500']
  bars    ['1.0', '1.0', '2.0', '2.0', '3.0', '3.0']
True and False: [True, False]
  line    x [0.0, 1.0] under ['False', 'True'], estimates [0.2, 0.1]
  heatmap columns ['False', 'True'], first row ['0.300', '0.100']
  bars    ['False', 'False', 'True', 'True']
names: ['relu', 'gelu', 'tanh']
  line    x [0.0, 1.0, 2.0] under ['gelu', 'relu', 'tanh'], estimates [0.2, 0.1, 0.3]
  heatmap columns ['gelu', 'relu', 'tanh'], first row ['0.300', '0.100', '0.500']
  bars    ['gelu', 'gelu', 'relu', 'relu', 'tanh', 'tanh']
a name and no value: [None, 'layer']
  line    x [0.0, 1.0] under ['layer', 'nan'], estimates [0.2, 0.1]
  heatmap columns ['layer', 'nan'], first row ['0.300', '0.100']
  bars    ['layer', 'layer', 'nan', 'nan']
a number and no value: [nan, 0.1]
  line    x [0.0, 1.0] under ['0.1', 'nan'], estimates [0.2, 0.1]
  heatmap columns ['0.1', 'nan'], first row ['0.300', '0.100']
  bars    ['0.1', '0.1', 'nan', 'nan']
lists of widths (tuples): [(16, 16), (16,)]
  line    x [0.0, 1.0] under ['(16,)', '(16, 16)'], estimates [0.2, 0.1]
  heatmap columns ['(16,)', '(16, 16)'], first row ['0.300', '0.100']
  bars    ['(16,)', '(16,)', '(16, 16)', '(16, 16)']
a width and lists of widths: [16, (16, 16), (8,)]
  line    x [0.0, 1.0, 2.0] under ['16', '(16, 16)', '(8,)'], estimates [0.1, 0.2, 0.3]
  heatmap columns ['16', '(16, 16)', '(8,)'], first row ['0.100', '0.300', '0.500']
  bars    ['16', '16', '(16, 16)', '(16, 16)', '(8,)', '(8,)']
lists of widths (lists): [[16, 16], [16]]
  line    x [0.0, 1.0] under ['[16]', '[16, 16]'], estimates [0.2, 0.1]
  heatmap columns ['[16]', '[16, 16]'], first row ['0.300', '0.100']
  bars    ['[16]', '[16]', '[16, 16]', '[16, 16]']
a value written twice: [4, 8, 4]
  line    x [4.0, 4.0, 8.0] under ['3', '4', '5', '6', '7', '8'], estimates [0.1, 0.3, 0.2]
  heatmap stops: ValueError: Index contains duplicate entries, cannot reshape
  bars    ['4', '4', '4', '4', '8', '8']
"""
import itertools
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from neural_mi.visualize.plot import plot_sweep_bar, plot_sweep_curve, plot_sweep_heatmap

# The values of one swept key, as a grid writes them.
KINDS = {
    'integers': [16, 4, 8],
    'floats': [0.5, 0.1, 0.25],
    'whole floats': [2.0, 1.0, 3.0],
    'True and False': [True, False],
    'names': ['relu', 'gelu', 'tanh'],
    'a name and no value': [None, 'layer'],
    'a number and no value': [float('nan'), 0.1],
    'lists of widths (tuples)': [(16, 16), (16,)],
    'a width and lists of widths': [16, (16, 16), (8,)],
    'lists of widths (lists)': [[16, 16], [16]],
    'a value written twice': [4, 8, 4],
}


def frame_over(*keys):
    """One row for each combination of the values of the keys, in the order of a grid."""
    rows = list(itertools.product(*keys))
    frame = pd.DataFrame({f'key{i}': pd.Series([row[i] for row in rows],
                                               dtype=object if any(isinstance(v, list) for v in keys[i]) else None)
                          for i in range(len(keys))})
    frame['estimate_mean'] = [round(0.1 * (i + 1), 1) for i in range(len(rows))]
    frame['estimate_std'] = 0.01
    return frame


def drawn(call, read):
    """What ``read`` gives for the axes that ``call`` returns, or the error with which the call stops."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            ax = call()
            ax.figure.canvas.draw()
            text = read(ax)
        except Exception as error:
            text = f"stops: {type(error).__name__}: {str(error)[:90]}"
    plt.close('all')
    return text


def labels(axis):
    """The texts of the ticks of an axis."""
    return [tick.get_text() for tick in axis.get_ticklabels()]


def of_line(ax):
    """The positions of the points of the line, the texts under the axis and the estimates in the drawn order."""
    line = ax.lines[0]
    return (f"x {[round(float(x), 2) for x in line.get_xdata()]} under {labels(ax.xaxis)[:6]}, "
            f"estimates {[round(float(y), 1) for y in line.get_ydata()]}")


def of_heatmap(ax):
    """The texts of the columns and the numbers that the first row of the heatmap writes."""
    cells = sorted((round(text.get_position()[1], 1), round(text.get_position()[0], 1), text.get_text())
                   for text in ax.texts)
    return f"columns {labels(ax.xaxis)}, first row {[text for row, _, text in cells if row == cells[0][0]]}"


def of_bars(ax):
    """The value of the first key under each bar. A bar is labelled with the values of its keys."""
    return f"{[label.split(', key1=')[0].split('=', 1)[1] for label in labels(ax.xaxis)]}"


for kind, values in KINDS.items():
    print(f"{kind}: {values}")
    one, two = frame_over(values), frame_over(values, [2, 4])
    print("  line   ", drawn(lambda: plot_sweep_curve(one, 'key0', show=False), of_line))
    print("  heatmap", drawn(lambda: plot_sweep_heatmap(two, 'key0', 'key1', show=False), of_heatmap))
    print("  bars   ", drawn(lambda: plot_sweep_bar(two, ['key0', 'key1'], show=False), of_bars))
