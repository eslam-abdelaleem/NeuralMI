# neural_mi/visualize/plot.py
"""Provides plotting functions for visualising analysis results.

This module contains functions to generate plots for different analyses,
such as the estimates over a grid and the fits of the rigorous correction. These are typically
called via the `.plot()` method of the `Results` object.
"""
import contextlib
import importlib.util
import inspect
from numbers import Real
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.ticker import MaxNLocator
from typing import Optional, Dict, Any, List, Sequence, Tuple
from neural_mi.defaults import default_of
from neural_mi.messages import logger as _logger, user_stacklevel
from neural_mi.places import Place, check_value, listed_as, name_error, near_name, read_as

# The reductions that plot_embeddings(reduction_method=...) takes, and the numbers of dimensions that it and
# animate() draw.
_REDUCTION_METHOD = {'type': str, 'choices': ('auto', 'none', 'pca', 'tsne', 'umap')}
_N_COMPONENTS = {'type': int, 'choices': (2, 3)}


def _heatmap(ax, values, *, xticklabels, yticklabels, annot=True, fmt='.3f', cmap='viridis', mask=None,
             cbar_label=None, cbar=True, errors=None, **kwargs):
    """Draw a table of values as coloured cells, the first row at the top, and return the mesh.

    Each value is written in its cell with ``fmt``, in a dark or a light colour as the cell is light or dark. A
    finite entry of ``errors`` is written under its value as ``± error``. A cell whose value is NaN or whose
    entry of ``mask`` is True stays empty. Other keyword arguments go to
    :meth:`matplotlib.axes.Axes.pcolormesh`, as ``vmin`` and ``vmax`` do.
    """
    data = np.asarray(values, dtype=float)
    hidden = np.isnan(data) if mask is None else np.asarray(mask, dtype=bool) | np.isnan(data)
    n_rows, n_cols = data.shape
    mesh = ax.pcolormesh(np.arange(n_cols + 1), np.arange(n_rows + 1), np.ma.masked_array(data, mask=hidden),
                         cmap=cmap, **kwargs)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks(np.arange(n_cols) + 0.5, labels=xticklabels)
    ax.set_yticks(np.arange(n_rows) + 0.5, labels=yticklabels)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if cbar:
        ax.figure.colorbar(mesh, ax=ax, label=cbar_label)
    if annot:
        # The relative luminance of a cell's colour chooses the colour of its text.
        rgb = mesh.cmap(mesh.norm(data))[..., :3]
        rgb = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        luminance = rgb @ np.array([0.2126, 0.7152, 0.0722])
        for row in range(n_rows):
            for col in range(n_cols):
                if not hidden[row, col]:
                    text = format(data[row, col], fmt)
                    if errors is not None and np.isfinite(errors[row, col]):
                        text += f"\n± {format(errors[row, col], fmt)}"
                    ax.text(col + 0.5, row + 0.5, text, ha='center', va='center',
                            color='.15' if luminance[row, col] > 0.408 else 'w')
    return mesh


def _despine(ax):
    """Hide the top and the right spines of ``ax``."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _colours(n):
    """``n`` colours of the current colour cycle of matplotlib, repeating the cycle when ``n`` exceeds it."""
    cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    return [cycle[i % len(cycle)] for i in range(n)]


def value_text(value: Any) -> str:
    """The text of a value of a swept key in a figure and in the summary of a result. A missing value reads 'None', as
    a grid writes it. The tables of a result contain None. A table that a caller made can contain NaN in its place,
    because pandas writes NaN for a None among numbers or among texts."""
    return 'None' if pd.api.types.is_scalar(value) and pd.isna(value) else str(value)


def _same_value(own: Any, value: Any) -> bool:
    """Whether two values of a swept key are one value: two equal numbers, or two values with one text. A table of a
    result contains a list of the grid as a tuple, so a list and a tuple of the same values are one value."""
    if isinstance(own, Real) and isinstance(value, Real):
        return bool(own == value)
    own, value = (tuple(each) if isinstance(each, list) else each for each in (own, value))
    return value_text(own) == value_text(value)


def reported_dimension(reading: Optional[float], plateau_fraction: Optional[float] = None) -> str:
    """The reported dimension of ``dimensionality()`` in the log, in the summary and in the title of its figure: "at
    most 3 embedding dimensions", or "no reported dimension" for a result whose splits all have none. With
    ``plateau_fraction`` it also gives the share of the MI, as in "at most 1 embedding dimension carries 95% of the
    MI"."""
    if reading is None:
        return "no reported dimension"
    text = f"at most {reading} embedding dimension" + ("" if reading == 1 else "s")
    if plateau_fraction is None:
        return text
    return f"{text} {'carries' if reading == 1 else 'carry'} {plateau_fraction:.0%} of the MI"


# The reductions of embeddings by their names in plot_embeddings(reduction_method=...) and in
# animate(reduction_method=...). Each entry gives the name in a message, the package, the module and the class. The
# extra `viz` installs both packages.
_REDUCTIONS = {'pca': ('PCA', 'scikit-learn', 'sklearn.decomposition', 'PCA'),
               'tsne': ('t-SNE', 'scikit-learn', 'sklearn.manifold', 'TSNE'),
               'umap': ('UMAP', 'umap-learn', 'umap', 'UMAP')}


def reduction_class(reduction_method: str) -> type:
    """The class that reduces embeddings by ``reduction_method``. A call without the package of the class stops with the
    line that installs the extra."""
    name, package, module, cls = _REDUCTIONS[reduction_method]
    try:
        return getattr(importlib.import_module(module), cls)
    except ImportError:
        raise ImportError(f'{name} requires {package}. Install it with: pip install "neural_mi[viz]"')


def _drawn_order(column: pd.Series) -> Tuple[np.ndarray, List[Any]]:
    """The order in which a figure over the swept keys draws the values of one key: the place of the value of each
    row, and the distinct values by place. Values that can be compared rise, as numbers and names do. A missing value
    comes last. Values of kinds that cannot be compared, such as a width beside a list of widths, keep the order of
    the rows."""
    try:
        codes, distinct = pd.factorize(column)
    except TypeError:
        # A value that cannot be hashed, as a list, is told apart by its text.
        codes, texts = pd.factorize(column.map(repr))
        distinct = pd.Series([column[codes == code].iloc[0] for code in range(len(texts))], dtype=object)
    rank = np.arange(len(distinct))
    try:
        rising = pd.Series(distinct, dtype=object if column.dtype == object else None).sort_values(kind='stable')
        rank[rising.index.to_numpy()] = np.arange(len(distinct))
    except TypeError:
        pass
    values: List[Any] = [None] * len(distinct)
    for value, place in zip(distinct, rank):
        values[place] = value
    missing = codes < 0
    if missing.any():
        values.append(column[missing].iloc[0])
    places = np.full(len(column), len(distinct))
    places[~missing] = rank[codes[~missing]]
    return places, values


def n_values(column: pd.Series) -> int:
    """The number of distinct values of a swept key, a missing value among them."""
    return len(_drawn_order(column)[1])


def curve_axes(columns: Sequence[pd.Series]) -> List[Tuple[np.ndarray, Optional[List[Any]]]]:
    """The x-axis that curves over one swept setting share, from the column of the setting of each curve. It gives for
    each curve the position of each of its rows and the values of the ticks.

    Numbers are their own positions and have no such ticks (None). Other values, such as names, lists and True and
    False, have no place on an axis of numbers. They stand at equal distances, each under its own text, in the order
    in which the heatmap and the bars draw the values of a key (:func:`_drawn_order`). A value that one column has
    twice takes two positions."""
    joined = pd.concat(columns, ignore_index=True)
    if all(isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and value == value for value in joined):
        return [(column.to_numpy(dtype=float), None) for column in columns]
    places, values = _drawn_order(joined)
    curve = np.repeat(np.arange(len(columns)), [len(column) for column in columns])
    slots = list(zip(places, pd.Series(places).groupby([curve, places]).cumcount()))
    axis = sorted(set(slots))
    positions = np.array([axis.index(slot) for slot in slots])
    ticks = [values[place] for place, _ in axis]
    return [(positions[curve == at], ticks) for at in range(len(columns))]


def label_colours(labels: Any) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    """The keywords of ``ax.scatter`` that colour points by ``labels``, and the classes of the labels. Labels that are
    floats are continuous values on the colour map viridis and have no classes (None). Other labels, such as integers
    and texts, are classes, and each class has a colour of the palette tab10."""
    labels = np.asarray(labels)
    if np.issubdtype(labels.dtype, np.floating):
        return {'c': labels, 'cmap': 'viridis'}, None
    classes, places = np.unique(labels, return_inverse=True)
    palette = plt.colormaps.get_cmap('tab10').resampled(len(classes))
    return {'c': places, 'cmap': palette, 'vmin': -0.5, 'vmax': len(classes) - 0.5}, classes


def class_legend(ax: plt.Axes, points: Any, classes: np.ndarray, markersize: float, **kwargs) -> None:
    """Draw the legend of the classes of :func:`label_colours`. Each marker has the colour that ``points``, the drawn
    scatter, gives its class, so it is also the colour under a ``cmap`` of the caller."""
    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=points.cmap(points.norm(at)),
                          markersize=markersize, label=str(value)) for at, value in enumerate(classes)]
    ax.legend(handles=handles, loc='best', **kwargs)


def arguments_of(function) -> Tuple[str, ...]:
    """The names of the arguments in the signature of ``function``, without its ``**kwargs``."""
    return tuple(name for name, parameter in inspect.signature(function).parameters.items()
                 if parameter.kind is not inspect.Parameter.VAR_KEYWORD)


def refuse_other_keywords(kwargs: Dict[str, Any], call: str, reads: Sequence[str]) -> None:
    """Stop at a keyword of ``kwargs`` that a figure does not read, with the message of a name that a place does not
    have (:func:`neural_mi.places.name_error`). ``call`` names the call in the message, as ``'plot_rigorous_fit()'``
    does. ``reads`` lists every keyword that the call reads. A function that gives its other keywords to matplotlib
    does not call this, because matplotlib stops at a keyword that it does not know."""
    for keyword in kwargs:
        if keyword not in reads:
            raise name_error(Place(f"{call} takes no `{{name}}`.", tuple(reads),
                                   f"{call} reads {listed_as([f'`{name}`' for name in reads])}.", shares_names=True),
                             keyword)


def read_figsize(ax: Optional[plt.Axes], kwargs: Dict[str, Any], call: str) -> Optional[Tuple[float, float]]:
    """Take ``figsize`` out of ``kwargs`` and return it for the new figure of a call without ``ax``, or None when
    the call gave none. A call with ``ax`` draws into axes that exist and makes no figure, so it does not read
    ``figsize``. The function then warns and returns None. ``call`` names the call in the warning."""
    figsize = kwargs.pop('figsize', None)
    if figsize is not None and ax is not None:
        warnings.warn(f"{call} does not read figsize={tuple(figsize)!r}, because it draws into the axes that "
                      f"`ax` gives. The figure of these axes keeps its size.",
                      UserWarning, stacklevel=user_stacklevel())
        return None
    return figsize


def fit_layout(figure: plt.Figure) -> None:
    """Give the texts of a figure that the library made the room that they need. A style of matplotlib can give every
    figure a layout of its own, as ``figure.constrained_layout.use`` does. Such a figure keeps that layout."""
    if figure.get_layout_engine() is None:
        figure.tight_layout()


@contextlib.contextmanager
def closed_on_error():
    """Close the figures that the code inside this context opened when that code stops with an error. A call that
    stops then leaves no empty figure open. A figure that was open before stays open."""
    open_before = set(plt.get_fignums())
    try:
        yield
    except Exception:
        for number in set(plt.get_fignums()) - open_before:
            plt.close(number)
        raise


def _read_columns(call: str, dataframe: pd.DataFrame, columns: Sequence[str]) -> None:
    """Stop when ``dataframe`` lacks a column of ``columns``, which ``call`` reads."""
    for column in columns:
        if column not in dataframe.columns:
            near = near_name(column, [str(c) for c in dataframe.columns])
            raise ValueError(f"{call} reads the column `{column}`, and the dataframe has none."
                             + (f" Did you mean `{near}`?" if near else
                                f" Its columns are {', '.join(map(str, dataframe.columns))}."))


def set_publication_style():
    """Applies a professional, publication-ready style to matplotlib plots.
    
    This function updates matplotlib's rcParams to create plots with a
    serif font (Times New Roman), appropriate font sizes for labels and
    titles, and a clean layout suitable for academic papers or reports.
    """
    plt.rcParams.update({
        "font.family": "serif", "font.serif": "Times New Roman", "mathtext.fontset": "cm",
        'figure.dpi': 100, 'font.size': 16, 'axes.titlesize': 18, 'axes.labelsize': 16,
        'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 14
    })

@closed_on_error()
def plot_sweep_curve(dataframe: pd.DataFrame, setting_col: str, mean_col: str = 'estimate_mean',
                     std_col: str = 'estimate_std', true_value: Optional[float] = None,
                     estimated_values: Optional[Any] = None, ax: Optional[plt.Axes] = None,
                     units: str = default_of('units'), show: bool = True, **kwargs):
    """Plots the results of a sweep over one setting.

    This function creates a curve of the mean MI estimate against the values
    of the swept setting, with a shaded band of ``std_col`` around it. It can
    also draw a known value and estimated values of the swept setting as
    vertical lines.

    Parameters
    ----------
    dataframe : pd.DataFrame
        A DataFrame containing the summarised results of the sweep. Must
        contain the columns ``setting_col``, ``mean_col`` and ``std_col``.
    setting_col : str
        The name of the column in `dataframe` that contains the values of the
        swept setting.
    mean_col : str, optional
        The name of the column for the mean MI estimate. Defaults to 'estimate_mean'.
    std_col : str, optional
        The name of the column for the half-width of the band. Defaults to
        'estimate_std', the standard deviation over the repeats. The legend
        names the interval of the fit when the column is
        'estimate_prediction_error' or 'estimate_error'.
    true_value : float, optional
        A known value of the swept setting, drawn as a vertical dashed line.
        Defaults to None.
    estimated_values : float or dict, optional
        An estimated value of the swept setting, drawn as a vertical dotted
        line, or a dict of such values by their names, each drawn as a dotted
        line of its own. Defaults to None.
    ax : plt.Axes, optional
        A matplotlib Axes object to plot on. If None, a new figure and axes
        are created. Defaults to None.
    units : str, optional
        The units of the MI estimate (e.g., 'bits' or 'nats') for axis labels.
        Defaults to 'bits'.
    show : bool, optional
        Whether to call ``plt.show()`` at the end.  Set to ``False`` when
        embedding this plot in a larger figure.  Defaults to ``True``.
    **kwargs : dict
        ``figsize`` is the size of the new figure. Other keyword arguments
        are passed to `ax.plot`.

    Returns
    -------
    plt.Axes
        The axes containing the plot.
    """
    # Results.plot() and compare() name the values of their result in _quantity (figures.quantity_name). compare()
    # also gives the positions of the points in _axis. curve_axes forms them from the values of all its curves.
    quantity = kwargs.pop('_quantity', 'MI')
    shared = kwargs.pop('_axis', None)
    _read_columns('plot_sweep_curve()', dataframe, (setting_col, mean_col, std_col))
    figsize = read_figsize(ax, kwargs, 'plot_sweep_curve()')
    created_fig = ax is None
    if created_fig:
        _, ax = plt.subplots(1, 1, figsize=figsize or (8, 6))

    positions, ticks = shared or curve_axes([dataframe[setting_col]])[0]
    order = np.argsort(positions, kind='stable')
    dataframe, positions = dataframe.iloc[order], positions[order]

    # A curve with a label of the caller, as each curve of compare() has, puts no entry of its band in the legend.
    own = 'label' not in kwargs
    label = kwargs.pop('label', f'Mean {quantity}')
    line, = ax.plot(positions, dataframe[mean_col], 'o-', label=label, **kwargs)
    band = {'estimate_prediction_error': '± prediction interval of the fit',
            'estimate_error': '± confidence interval of the fit'}.get(std_col, '±1 Std Dev')
    ax.fill_between(positions, dataframe[mean_col] - dataframe[std_col],
                    dataframe[mean_col] + dataframe[std_col], alpha=0.2, color=line.get_color(),
                    label=band if own and dataframe[std_col].notna().any() else None)
    if ticks is not None:
        ax.set_xticks(np.arange(len(ticks)), labels=[value_text(value) for value in ticks])

    def line_at(value: Any, name: str, **style) -> None:
        """A vertical line at ``value``, which the argument ``name`` gave. On an axis of texts it stands at the position
        of this value, and a value that the axis does not have gets a warning and no line."""
        at = value if ticks is None else next((at for at, own in enumerate(ticks) if _same_value(own, value)), None)
        if at is None:
            warnings.warn(f"plot_sweep_curve() draws no line for {name}={value!r}. The axis has the values "
                          f"{listed_as([value_text(own) for own in ticks])} of {setting_col} and no place for "
                          f"another one.",
                          UserWarning, stacklevel=user_stacklevel())
        else:
            ax.axvline(x=at, **style)

    if true_value is not None:
        line_at(true_value, 'true_value', color='r', linestyle='--', label=f'True Value = {true_value}')

    if isinstance(estimated_values, dict):
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(estimated_values)))
        for i, (prefix, val) in enumerate(estimated_values.items()):
            line_at(val, 'estimated_values', color=colors[i], linestyle=':', linewidth=3,
                    label=f'Est. ({prefix}) = {val}')
    elif estimated_values is not None:
        line_at(estimated_values, 'estimated_values', color='g', linestyle=':', linewidth=3,
                label=f'Estimated = {estimated_values}')

    ax.set_xlabel(setting_col.replace('_', ' ').title()); ax.set_ylabel(f"{quantity} ({units})")
    ax.set_title(f"{quantity} vs. {setting_col.replace('_', ' ').title()}"); ax.legend()
    ax.grid(True, linestyle=':'); _despine(ax)

    if ticks is None and all(value.is_integer() for value in positions):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    if created_fig: fit_layout(ax.figure)
    if show: plt.show()
    return ax


@closed_on_error()
def plot_sweep_heatmap(dataframe: pd.DataFrame, setting_x: str, setting_y: str,
                       mean_col: str = 'estimate_mean', ax: Optional[plt.Axes] = None,
                       units: str = default_of('units'), show: bool = True, **kwargs) -> plt.Axes:
    """Plots a sweep over two settings as a heatmap (``setting_x`` × ``setting_y`` → MI).

    Use this instead of :func:`plot_sweep_curve` when exactly two settings
    were swept together, a 1-D line/scatter would otherwise have to collapse
    one of the two settings, hiding its effect on MI.

    Parameters
    ----------
    dataframe : pd.DataFrame
        Must contain ``setting_x``, ``setting_y``, and ``mean_col`` columns, with
        one row per ``(setting_x, setting_y)`` combination (as produced by
        an estimate with two swept settings).
    setting_x, setting_y : str
        Column names for the two swept settings. ``setting_x`` becomes the
        heatmap's columns (horizontal axis), ``setting_y`` its rows (vertical
        axis).
    mean_col : str, optional
        Column holding the value to colour by. Defaults to ``'estimate_mean'``.
    ax : plt.Axes, optional
        Axes to draw on. If ``None``, a new figure is created.
    units : str, optional
        MI units for the colourbar label. Defaults to ``'bits'``.
    show : bool, optional
        Whether to call ``plt.show()`` at the end. Defaults to ``True``.
    **kwargs
        ``cmap``, ``fmt`` and ``annot`` set the colour map, the format of the
        values and whether the values are written. ``figsize`` is the size of
        the new figure. Other keyword arguments go to
        :meth:`matplotlib.axes.Axes.pcolormesh`, as ``vmin`` and ``vmax`` do.

    Returns
    -------
    plt.Axes

    Raises
    ------
    ValueError
        When two rows of ``dataframe`` have the same pair of values, because a cell shows one row. A grid that writes
        a value twice gives such rows. :func:`plot_sweep_bar` draws every row.
    """
    quantity = kwargs.pop('_quantity', 'MI')
    _read_columns('plot_sweep_heatmap()', dataframe, (setting_x, setting_y, mean_col))
    # The values of each key stand in the order of _drawn_order, from the left to the right and from the top to the
    # bottom. The table is built from the places of the values, so that values of any kind can be its labels.
    rows, row_values = _drawn_order(dataframe[setting_y])
    columns, column_values = _drawn_order(dataframe[setting_x])
    cells = pd.DataFrame({setting_y: rows, setting_x: columns, mean_col: dataframe[mean_col].to_numpy()})
    again = cells.duplicated([setting_y, setting_x]).to_numpy()
    if again.any():
        row, column = rows[again][0], columns[again][0]
        count = int(((rows == row) & (columns == column)).sum())
        raise ValueError(
            f"A heatmap has one cell for each pair of values of {setting_x} and {setting_y}, but {count} rows have "
            f"{setting_x}={value_text(column_values[column])} and {setting_y}={value_text(row_values[row])}. "
            f"plot(kind='bar') and plot_sweep_bar() draw every row.")
    pivot = cells.pivot(index=setting_y, columns=setting_x, values=mean_col)

    figsize = read_figsize(ax, kwargs, 'plot_sweep_heatmap()')
    created_fig = ax is None
    if created_fig:
        _, ax = plt.subplots(1, 1, figsize=figsize or (max(4, pivot.shape[1] * 0.9 + 1.5),
                                                          max(3, pivot.shape[0] * 0.7 + 1.0)))

    annot = kwargs.pop('annot', True)
    fmt = kwargs.pop('fmt', '.3f')
    cmap = kwargs.pop('cmap', 'viridis')

    # A label is the text of its value, as the line and the bars write it. matplotlib writes no text for None.
    _heatmap(ax, pivot, annot=annot, fmt=fmt, cmap=cmap, cbar_label=f'{quantity} ({units})',
             xticklabels=[value_text(value) for value in column_values],
             yticklabels=[value_text(value) for value in row_values],
             **kwargs)
    ax.set_xlabel(setting_x.replace('_', ' ').title(), fontsize=12)
    ax.set_ylabel(setting_y.replace('_', ' ').title(), fontsize=12)
    ax.set_title(f"{quantity} vs. {setting_x.replace('_', ' ').title()} × "
                f"{setting_y.replace('_', ' ').title()}", fontsize=13)

    if created_fig: fit_layout(ax.figure)
    if show: plt.show()
    return ax


@closed_on_error()
def plot_sweep_bar(dataframe: pd.DataFrame, setting_cols: list, mean_col: str = 'estimate_mean',
                   std_col: str = 'estimate_std', ax: Optional[plt.Axes] = None,
                   units: str = default_of('units'), show: bool = True, **kwargs) -> plt.Axes:
    """Plots a sweep over three or more settings as a bar chart over the combinations of their values.

    Each bar is one combination of ``setting_cols``, labelled on the x-axis as
    ``"p1=v1, p2=v2, ..."``. Its height is ``mean_col`` and its error bar is
    ``std_col``. Intended for sweeps with too many swept settings for a
    heatmap (which only has two axes); see :func:`plot_sweep_heatmap` for the
    case of two settings.

    Parameters
    ----------
    dataframe : pd.DataFrame
        Must contain every column in ``setting_cols`` plus ``mean_col`` (and
        ``std_col`` if present), one row per combination of values.
    setting_cols : list of str
        Column names of the swept settings to combine into each bar's label.
    mean_col : str, optional
        Column holding the bar height. Defaults to ``'estimate_mean'``.
    std_col : str, optional
        Column holding the error-bar half-height. Defaults to ``'estimate_std'``;
        silently skipped if absent.
    ax : plt.Axes, optional
        Axes to draw on. If ``None``, a new figure is created.
    units : str, optional
        MI units for the y-axis label. Defaults to ``'bits'``.
    show : bool, optional
        Whether to call ``plt.show()`` at the end. Defaults to ``True``.
    **kwargs
        ``figsize`` is the size of the new figure and ``color`` the colour of
        every bar. Other keyword arguments go to ``ax.bar``.

    Returns
    -------
    plt.Axes
    """
    quantity = kwargs.pop('_quantity', 'MI')
    _read_columns('plot_sweep_bar()', dataframe, (*setting_cols, mean_col))
    # The bars stand in the order of _drawn_order of each key, the first key first.
    df = dataframe.iloc[np.lexsort([_drawn_order(dataframe[col])[0] for col in reversed(setting_cols)])]
    df = df.reset_index(drop=True)
    # Build labels from each column's own native values (via .tolist()) rather
    # than a row-wise .apply(axis=1), which would construct a per-row Series
    # spanning all setting_cols and upcast integer columns to float wherever
    # another swept column in the same row is a float (e.g. embedding_dim=4
    # rendering as "4.0" because a sibling column is a float dropout value).
    column_values = [df[col].tolist() for col in setting_cols]
    labels = [
        ', '.join(f'{col}={value_text(val)}' for col, val in zip(setting_cols, combo))
        for combo in zip(*column_values)
    ]

    figsize = read_figsize(ax, kwargs, 'plot_sweep_bar()')
    created_fig = ax is None
    if created_fig:
        _, ax = plt.subplots(1, 1, figsize=figsize or (max(6, len(df) * 0.6 + 1.5), 5))

    yerr = df[std_col] if std_col in df.columns else None
    color = kwargs.pop('color', 'steelblue')
    ax.bar(range(len(labels)), df[mean_col], yerr=yerr, capsize=4, color=color,
          edgecolor='white', **kwargs)
    ax.set_ylabel(f'{quantity} ({units})', fontsize=12)
    ax.set_title(f"{quantity} vs. {', '.join(c.replace('_', ' ').title() for c in setting_cols)}",
                fontsize=13)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.grid(True, axis='y', linestyle=':')
    _despine(ax)

    if created_fig: fit_layout(ax.figure)
    if show: plt.show()
    return ax


@closed_on_error()
def plot_dimensionality_curve(
    repeats: pd.DataFrame,
    details: Dict[str, Any],
    ax: Optional[plt.Axes] = None,
    units: str = default_of('units'),
    show: bool = True,
    **kwargs,
) -> plt.Axes:
    """MI against embedding dimension, with every restart, the curve and the reported dimension.

    Each restart is a faint point. The curve is the running maximum of the best
    restart over increasing embedding dimension. The dotted line is
    ``plateau_fraction`` of the plateau and the dashed line the reported
    dimension, ``dimension_at_most``. With several splits of X each gets its own colour.

    Parameters
    ----------
    repeats : pandas.DataFrame
        ``result.repeats`` of one configuration of a call of ``dimensionality()``.
    details : dict
        ``result.details`` of the same configuration.
    ax : plt.Axes, optional
        Axes to plot on. Creates a new figure if ``None``.
    units : str, optional
        The MI units for the axis label.
    show : bool, optional
        Whether to call ``plt.show()`` at the end. Defaults to True.
    **kwargs
        ``figsize`` and ``title``.

    Returns
    -------
    plt.Axes
    """
    if repeats is None or repeats.empty or 'mi_running_max' not in repeats.columns:
        raise ValueError("Cannot plot: repeats holds no fits of a curve of dimensionality().")
    refuse_other_keywords(kwargs, 'plot_dimensionality_curve()',
                          arguments_of(plot_dimensionality_curve) + ('figsize', 'title'))
    figsize = read_figsize(ax, kwargs, 'plot_dimensionality_curve()')
    title = kwargs.pop('title', None)
    created_fig = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (8, 5))
    ratio = details['plateau_fraction']
    splits = sorted(repeats['channel_split_id'].unique())
    colours = _colours(max(len(splits), 1))
    # The scale comes before the points, so that the axis has positive limits when no network gave a value.
    ax.set_xscale('log', base=2)
    for colour, split in zip(colours, splits):
        fits = repeats[repeats['channel_split_id'] == split]
        ax.scatter(fits['embedding_dim'], fits['estimate'], color=colour, alpha=0.35, s=18,
                   edgecolors='none')
        curve = fits.groupby('embedding_dim')['mi_running_max'].first().sort_index()
        ax.plot(curve.index, curve.values, '-o', color=colour, ms=4,
                label=f'split {split}' if len(splits) > 1 else 'best restart, running maximum')
        plateau = (details.get('plateau_mi') or {}).get(split)
        if plateau is not None:
            ax.axhline(ratio * plateau, color=colour, linestyle=':', linewidth=1)
        reading = (details.get('dimension_at_most_per_split') or {}).get(split)
        if reading is not None:
            ax.axvline(reading, color=colour, linestyle='--', linewidth=1)
    ks = sorted(repeats['embedding_dim'].unique())
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel('embedding dimension', fontsize=11)
    ax.set_ylabel(f'MI ({units})', fontsize=11)
    reading = details.get('dimension_at_most')
    ax.set_title(title if title is not None else reported_dimension(reading, ratio), fontsize=12)
    ax.plot([], [], color='grey', linestyle=':', label=f'{ratio:.0%} of the plateau')
    ax.plot([], [], color='grey', linestyle='--', label='reported dimension')
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=':')
    _despine(ax)
    if created_fig:
        fit_layout(ax.figure)
    if show:
        plt.show()
    return ax


@closed_on_error()
def plot_rigorous_fit(trainings: pd.DataFrame, fit: Dict[str, Any],
                      ax: Optional[plt.Axes] = None, units: str = default_of('units'),
                      show: bool = True, label: Optional[str] = None,
                      color: Optional[str] = None, **kwargs):
    """Draws the fit of the rigorous correction of one repeat.

    The figure shows the raw MI estimates for each number of chunks (gamma), the mean
    MI at each gamma, and the final linear fit extrapolated to an infinite
    dataset size (gamma=0).

    Parameters
    ----------
    trainings : pd.DataFrame
        The rungs of the fit: the rows of ``details[config_id]['trainings']``
        with the ``repeat_id`` of the fit. For a difference quantity these are
        the rows whose ``term`` is ``'combined'``, and with ``pairwise`` the
        rows of the pair of the fit. Must contain 'n_chunks' and 'train_mi'
        columns. A column 'left_out' marks the rungs that the fit left out.
        The mean per gamma leaves them out.
    fit : Dict[str, Any]
        The fit of one repeat, as a row of ``result.repeats`` holds it: ``slope``, ``estimate``,
        ``estimate_prediction_error`` and ``n_chunks_used``. The line starts at ``estimate_raw`` where the row has a
        finite one, the value of the fit before the floor at zero, and at ``estimate`` otherwise. The error bar of the
        corrected value is the prediction interval of the fit.
    ax : plt.Axes, optional
        A matplotlib Axes object to plot on. If None, a new figure and axes
        are created. Defaults to None.
    units : str, optional
        The units of the MI estimate (e.g., 'bits' or 'nats') for labels.
        Defaults to 'bits'.
    show : bool, optional
        Whether to call ``plt.show()`` at the end.  Set to ``False`` when
        embedding this plot in a larger figure.  Defaults to ``True``.
    label : str, optional
        Name for this result, used when overlaying several fits (e.g. from
        ``Results.compare()``). If given, the raw points/mean line/fit
        line/corrected-MI marker collapse to a single legend entry under this
        label instead of each carrying its own generic description. Defaults
        to None (single-result appearance: three descriptive legend entries).
    color : str, optional
        Colour for all of this result's plotted elements (raw points, mean
        line, fit line, corrected-MI marker). If None, uses the original
        single-result scheme (grey points, black mean line, red fit/marker).
        Defaults to None.
    **kwargs
        ``figsize`` and ``title``.

    Returns
    -------
    plt.Axes
    """
    quantity = kwargs.pop('_quantity', 'MI')
    refuse_other_keywords(kwargs, 'plot_rigorous_fit()', arguments_of(plot_rigorous_fit) + ('figsize', 'title'))
    figsize = read_figsize(ax, kwargs, 'plot_rigorous_fit()')
    title = kwargs.pop('title', None)
    created_fig = ax is None
    if created_fig:
        _, ax = plt.subplots(1, 1, figsize=figsize or (8, 6))

    raw_color = 'gray' if color is None else color
    mean_color = 'black' if color is None else color
    fit_color = 'red' if color is None else color

    # Every rung is a point at gamma - 1, the place of its value of gamma on this axis. A small horizontal jitter
    # keeps the rungs of one gamma apart. It is drawn from a generator of its own, so the figure is the same on
    # every call and the global random state stays as it was.
    jitter = np.random.default_rng(0).uniform(-0.1, 0.1, len(trainings))
    ax.scatter(trainings['n_chunks'] - 1 + jitter, trainings['train_mi'], s=25, color=raw_color,
               alpha=0.5, linewidths=0, label='_nolegend_')
    # The mean per gamma uses the rungs the fit used: not those that produced nothing or did not resolve (the
    # column left_out of the ladder), and only at the values of gamma the fit kept. Every rung still shows as a
    # point.
    used = trainings['n_chunks'].isin(fit['n_chunks_used'])
    if 'left_out' in trainings.columns:
        used &= ~trainings['left_out'].eq(True)
    agg = trainings[used].groupby('n_chunks')['train_mi'].mean().reset_index()

    # A single label collapses the three elements below to one legend entry
    # (via the proxy artist added after them) instead of three near-duplicate
    # ones -- readable when compare() overlays several results on one ax.
    element_label = '_nolegend_' if label is not None else f'Mean {quantity} per Gamma'
    ax.plot(agg['n_chunks'] - 1, agg['train_mi'], 'o-', color=mean_color, label=element_label)

    raw = fit.get('estimate_raw')
    slope = fit['slope']
    intercept = raw if raw is not None and np.isfinite(raw) else fit['estimate']
    error, n_chunks_used = fit.get('estimate_prediction_error', 0), fit['n_chunks_used']

    fit_x = np.array([0] + n_chunks_used)
    fit_label = '_nolegend_' if label is not None else 'WLS Extrapolation'
    ax.plot(fit_x - 1, slope * fit_x + intercept, linestyle='--', color=fit_color,
             linewidth=2, label=fit_label)

    errorbar_label = ('_nolegend_' if label is not None
                       else f'Corrected {quantity} = {intercept:.2f} ± {error:.2f} {units}'
                       if np.isfinite(intercept) else f'Corrected {quantity} = (none)')
    ax.errorbar(x=-1, y=intercept, yerr=error, marker='*', linestyle='None',
                color=fit_color, markersize=15, capsize=5, label=errorbar_label)

    if label is not None:
        # Zero-length proxy artist purely to give this result one legend entry.
        ax.plot([], [], marker='*', linestyle='--', color=fit_color, markersize=10, label=label)

    ax.set_xticks(np.unique(trainings['n_chunks']) - 1)
    ax.set_xticklabels(np.unique(trainings['n_chunks']))
    # The quantity 'Estimate' stands for the results of different quantities (figures.quantity_name).
    values = quantity if quantity == 'Estimate' else f'{quantity} Estimate'
    ax.set_xlabel(r"Number of chunks ($\gamma$)"); ax.set_ylabel(f"{values} ({units})")
    ax.set_title(title if title is not None else "Bias Correction via Extrapolation"); ax.legend()
    ax.grid(True, linestyle=':'); _despine(ax)

    if created_fig:
        fit_layout(ax.figure)
    if show:
        plt.show()
    return ax

@closed_on_error()
def plot_embeddings(
    z: np.ndarray,
    embedding_labels: Optional[np.ndarray] = None,
    reduction_method: str = 'auto',
    n_components: int = 2,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    show: bool = True,
    **kwargs,
) -> plt.Axes:
    """Visualise learned embeddings in 2-D or 3-D.

    Parameters
    ----------
    z : np.ndarray
        Embedding array of shape ``(n_samples, embedding_dim)``.
    embedding_labels : np.ndarray, optional
        Length-n array of values used for colouring points.  Continuous arrays
        produce a colour map; integer / string arrays produce a discrete palette
        with a legend.  Defaults to None (uniform colour).
    reduction_method : {'auto', 'none', 'pca', 'tsne', 'umap'}, default='auto'
        Dimensionality-reduction method applied before plotting:

        - ``'none'``: use the first ``n_components`` dimensions directly (requires
          ``embedding_dim >= n_components``).
        - ``'pca'``: PCA of scikit-learn.
        - ``'tsne'``: t-SNE of scikit-learn.
        - ``'umap'``: UMAP of umap-learn.
        - ``'auto'``: uses ``'none'`` if ``embedding_dim <= n_components``, else tries
          ``'umap'``, falls back to ``'pca'``.

        ``pip install "neural_mi[viz]"`` installs scikit-learn and umap-learn.
    n_components : {2, 3}, default=2
        Number of dimensions of the figure: 2 → 2-D scatter, 3 → 3-D scatter.
    title : str, optional
        Plot title.  Defaults to None.
    ax : plt.Axes, optional
        Axes to plot on.  Created automatically if None.  For ``n_components=3``
        the axes must be a 3-D axes (``projection='3d'``).
    show : bool, optional
        Whether to call ``plt.show()`` at the end.  Set to ``False`` when
        composing the axes into a larger figure.  Defaults to True.
    **kwargs
        With ``reduction_method='tsne'`` the keywords ``perplexity``, ``learning_rate``, ``random_state``, ``init``
        and the number of iterations go to t-SNE. The number of iterations has the name that the installed
        scikit-learn gives it, ``max_iter`` or ``n_iter``. With ``reduction_method='umap'`` the keywords
        ``n_neighbors``, ``min_dist``, ``metric`` and ``random_state`` go to UMAP. ``figsize`` is the size of a new
        figure. Every other keyword goes to ``ax.scatter``.

    Returns
    -------
    plt.Axes
        The axes containing the plot.

    Examples
    --------
    >>> zx, zy = nmi.extract_embeddings('model.pt', x_test, y_test)
    >>> ax = nmi.visualize.plot_embeddings(zx, embedding_labels=labels, reduction_method='pca')
    """

    z = np.asarray(z)
    if z.ndim != 2:
        raise ValueError(f"plot_embeddings(z=...) must be an array of shape (n_samples, embedding_dim). It has the "
                         f"shape {z.shape}.")
    embedding_dim = z.shape[1]

    check_value("plot_embeddings(n_components=...)", _N_COMPONENTS, n_components)
    n_components = read_as(_N_COMPONENTS, n_components)
    figsize = read_figsize(ax, kwargs, 'plot_embeddings()')

    # --- Resolve the reduction ---
    check_value("plot_embeddings(reduction_method=...)", _REDUCTION_METHOD, reduction_method)
    if reduction_method == 'auto':
        if embedding_dim <= n_components:
            reduction_method = 'none'
        else:
            # The search finds the package without importing it. The branch of 'umap' below imports it.
            reduction_method = 'umap' if importlib.util.find_spec('umap') is not None else 'pca'

    # --- Apply dimensionality reduction ---
    if reduction_method == 'none':
        if embedding_dim < n_components:
            raise ValueError(
                f"plot_embeddings(reduction_method='none') draws the first {n_components} embedding dimensions, but "
                f"z has only {embedding_dim}."
            )
        z_plot = z[:, :n_components]
    elif reduction_method == 'pca':
        z_plot = reduction_class('pca')(n_components=n_components).fit_transform(z)
    elif reduction_method == 'tsne':
        TSNE = reduction_class('tsne')
        # The settings of t-SNE go to t-SNE and every other keyword to ax.scatter. scikit-learn names the number of
        # iterations n_iter before its version 1.5 and max_iter from its version 1.7 on. The versions between them
        # take both names. The call gives the number under a name that the installed scikit-learn takes.
        taken = inspect.signature(TSNE).parameters
        settings = {}
        for name in ('perplexity', 'learning_rate', 'max_iter', 'n_iter', 'random_state', 'init'):
            if name in kwargs and name not in taken:
                other = 'max_iter' if name == 'n_iter' else 'n_iter'
                raise TypeError(f"plot_embeddings(reduction_method='tsne') takes no `{name}`, because the t-SNE of "
                                f"the installed scikit-learn has none. It takes the number of iterations as `{other}`.")
            if name in kwargs:
                settings[name] = kwargs.pop(name)
        z_plot = TSNE(n_components=n_components, **settings).fit_transform(z)
    else:
        settings = {name: kwargs.pop(name) for name in ('n_neighbors', 'min_dist', 'metric', 'random_state')
                    if name in kwargs}
        z_plot = reduction_class('umap')(n_components=n_components, **settings).fit_transform(z)

    _logger.debug(f"plot_embeddings: {reduction_method} → {z_plot.shape}")

    # --- Resolve colour ---
    if embedding_labels is None:
        # Without values to map there is no colormap to apply, and matplotlib
        # warns about one it would ignore. A cmap the caller passed stays in.
        scatter_kwargs, classes = dict(kwargs), None
    else:
        colouring, classes = label_colours(embedding_labels)
        scatter_kwargs = {**colouring, **kwargs}

    # --- Create axes ---
    created_fig = ax is None
    if ax is None:
        if n_components == 3:
            fig = plt.figure(figsize=figsize or (8, 6))
            ax = fig.add_subplot(111, projection='3d')
        else:
            fig, ax = plt.subplots(figsize=figsize or (7, 6))

    # --- Plot ---
    # The axes carry the name of the reduction. Without one they are the embedding dimensions, under the labels
    # that the animation of a training gives them (visualize.animate).
    axis_label = 'Dim ' if reduction_method == 'none' else f'{reduction_method.upper()}-'
    if n_components == 2:
        sc = ax.scatter(z_plot[:, 0], z_plot[:, 1], **scatter_kwargs)
        ax.set_xlabel(f'{axis_label}1')
        ax.set_ylabel(f'{axis_label}2')
    else:
        sc = ax.scatter(z_plot[:, 0], z_plot[:, 1], z_plot[:, 2], **scatter_kwargs)
        ax.set_xlabel(f'{axis_label}1')
        ax.set_ylabel(f'{axis_label}2')
        ax.set_zlabel(f'{axis_label}3')

    if classes is not None:
        class_legend(ax, sc, classes, markersize=8, title='Class')
    elif embedding_labels is not None:
        plt.colorbar(sc, ax=ax, label='Value')

    if title:
        ax.set_title(title)

    _despine(ax)
    if created_fig:
        fit_layout(ax.figure)
    if show:
        plt.show()

    return ax
