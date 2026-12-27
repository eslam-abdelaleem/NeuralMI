# neural_mi/visualize/animate.py
"""Training-history animation utilities.

Produces animated GIFs (or MP4s) that show how MI, spectral metrics, and
learned embeddings evolve over training epochs.

Typical usage::

    result = nmi.mi(x, y, output=nmi.Output(track_embeddings=True))
    result.animate(output_path='training.gif')

    # With labels that colour the embeddings:
    result.animate(
        output_path='training.gif',
        embedding_labels={'stimulus': stim_labels, 'position': pos_values},
    )

A result of several networks, such as one of ``dimensionality()``, picks its network with ``config_id``,
``repeat_id`` and the values of its axis.
"""
import difflib
import inspect
import os
import warnings
from typing import Optional, Union, Dict, List

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as manim

from neural_mi.defaults import setting
from neural_mi.messages import logger, user_stacklevel
from neural_mi.places import check_value, listed_as, wrong_value
from neural_mi.visualize.figures import finite
from neural_mi.visualize.plot import reduction_class

# The panels of an animation. A panel other than 'mi' draws a recording of its own: the key of the recording in the
# repeat, the setting that makes it and what the setting records.
PANELS = ('mi', 'spectral_metrics', 'spectrum', 'embeddings')
_RECORDED_BY = {
    'spectral_metrics': ('embedding_spectrum_history', "Output(track_embedding_spectrum=True)",
                         "the spectrum of the embeddings"),
    'spectrum': ('embedding_spectrum_history', "Output(track_embedding_spectrum=True)",
                 "the spectrum of the embeddings"),
    'embeddings': ('embedding_history_x', "Output(track_embeddings=512) (or any positive value)", "embeddings"),
}
# The reductions that animate(reduction_method=...) takes.
_REDUCTION_METHOD = {'type': str, 'choices': ('pca', 'umap', 'none')}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def animate_training(
    result,
    panels: Optional[List[str]] = None,
    fps: int = 10,
    output_path: Optional[str] = None,
    show: bool = True,
    n_components: int = 2,
    reduction_method: str = 'pca',
    embedding_labels: Optional[Union[np.ndarray, Dict[str, np.ndarray]]] = None,
    config_id: Optional[int] = None,
    repeat_id=None,
    figsize: Optional[tuple] = None,
    **axis,
) -> manim.FuncAnimation:
    """Animate one network's training history as a GIF or MP4.

    Creates a frame-by-frame animation of the training history of one network.
    Panels are auto-detected from the available data or specified explicitly.

    Parameters
    ----------
    result : Results
        A ``Results`` object containing training history. These values of the
        chosen repeat drive the panels:

        - ``'test_mi_history'``: always required (drives the MI panel).
        - ``'train_mi_history'``: overlaid on the MI panel when present.
        - ``'embedding_spectrum_history'``: drives the spectral-metrics panel
          and the spectrum panel.
        - ``'embedding_history_x'``: drives the embedding panel, which shows
          the embeddings of X (populated when ``track_embeddings != False``).

    panels : list of str, optional
        Which panels to include. When ``None`` (default) panels are
        auto-detected from available data. Valid values:

        - ``'mi'``: MI vs epoch line plot (test MI + optional train MI).
        - ``'spectral_metrics'``: participation ratio vs epoch
          (requires ``track_embedding_spectrum=True``).
        - ``'spectrum'``: bar chart of singular values at each epoch
          (requires ``track_embedding_spectrum=True``).
        - ``'embeddings'``: 2-D or 3-D scatter of learned embeddings.

        Any other name is refused. A panel whose recording the repeat does
        not hold is left out with a warning that names the setting that
        makes the recording.

    fps : int, optional
        Frames per second.  Defaults to 10.
    output_path : str, optional
        Path to save the animation.  The extension determines the format:
        ``.gif`` uses ``PillowWriter``; ``.mp4`` uses ``FFMpegWriter``.
        A path without an extension is refused. On a machine without ffmpeg
        the call warns and writes a path that does not end in ``.gif`` as a
        GIF under the same name with the extension ``.gif``.
        When ``None`` the animation is returned without saving.
    show : bool, optional
        Whether to call ``plt.show()`` after creating the animation.
        Defaults to ``True``.
    n_components : {2, 3}, optional
        Dimensionality for the embedding scatter plots.  Defaults to 2.
        It cannot exceed the embedding dimension of the network.
    reduction_method : {'pca', 'umap', 'none'}, optional
        Dimensionality-reduction method for embedding panels.  ``'none'``
        plots the first ``n_components`` dimensions directly.  Defaults to
        ``'pca'``. Embeddings of ``n_components`` dimensions are drawn as
        they are, without a reduction.
    embedding_labels : array-like or dict, optional
        Labels for colouring embedding scatter points.

        - ``None``: uniform colour.
        - 1-D array: single label set; one embedding subplot.
        - dict mapping name → array: multiple label sets; one subplot
          per entry.

        Continuous arrays produce a gradient colour map; integer / string
        arrays produce a discrete palette with a legend.

        An array holds one label for each row of the data, in the order of
        the rows. The animation draws the first rows of the data
        (``Output(track_embeddings=...)``), so it reads the first labels.
        An array with fewer labels than drawn rows is refused.

    config_id, repeat_id : optional
        The configuration and repeat of the network to animate, needed only
        when the result holds more than one.
    figsize : tuple, optional
        The size of the figure, forwarded to ``plt.figure``.
    **axis : optional
        The values of the axis that pick the network, under the names that
        ``result.view['axis']`` gives: the two channels of a pair, or
        ``channel_split_id`` and ``embedding_dim`` of ``dimensionality()``.
        A name that picks no network of the result is refused. A call that
        matches more than one network is refused and names the keys to pass.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        The animation object.  In Jupyter notebooks use
        ``HTML(anim.to_jshtml())`` to display inline.

    Examples
    --------
    >>> result = nmi.mi(x, y, output=nmi.Output(track_embeddings=True))
    >>> anim = result.animate(output_path='training.gif', fps=8)

    >>> # One network of a dimensionality curve
    >>> anim = result.animate(channel_split_id=0, embedding_dim=4, repeat_id=0)

    >>> # With embedding labels
    >>> anim = result.animate(
    ...     embedding_labels={'class': class_labels},
    ...     reduction_method='umap',
    ... )
    """
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not fps > 0:
        raise ValueError(f"animate(fps=...) must be a number above 0. It is {fps!r}.")
    if n_components not in (2, 3):
        raise ValueError(wrong_value("animate(n_components=...)", n_components, "2 or 3"))
    check_value("animate(reduction_method=...)", _REDUCTION_METHOD, reduction_method)
    if panels is not None:
        panels = [panels] if isinstance(panels, str) else list(panels)
        for name in panels:
            if name not in PANELS:
                near = difflib.get_close_matches(name, PANELS, n=1, cutoff=0.75) if isinstance(name, str) else []
                raise ValueError(wrong_value("animate(panels=...)", panels, "a list of the panels "
                                             + listed_as([repr(panel) for panel in PANELS]))
                                 + (f" Did you mean {near[0]!r}?" if near else ''))
    # The extension of the path gives the format of the file.
    extension = '' if output_path is None else os.path.splitext(os.fspath(output_path))[1].lower()
    if output_path is not None and not extension:
        raise ValueError(f"animate(output_path=...) must end in the extension of its format, as 'training.gif' and "
                         f"'training.mp4' do. It is {output_path!r}.")
    # The result names the axes that pick a network in its view. It refuses any other name
    # (Results._one_network).
    details = result._one_network(config_id, repeat_id, what="animate()", takes=_ARGUMENTS, **axis)

    # ---- collect history arrays ----
    test_history = _recorded(details, 'test_mi_history')
    train_history = _recorded(details, 'train_mi_history')
    spectral_history = _recorded(details, 'embedding_spectrum_history')
    embed_history_x = _recorded(details, 'embedding_history_x')
    best_epoch = details.get('best_epoch')

    n_frames = len(test_history)
    if n_frames == 0:
        entry = result.details.get(result._one_config(config_id, "animate()"), {})
        raise ValueError(_no_curve(entry.get('trainings'), details.get('training_error')))

    # ---- resolve panels ----
    if panels is None:
        panels = _auto_panels(details)

    # ---- normalize embedding_labels to dict ----
    if embedding_labels is not None:
        if not isinstance(embedding_labels, dict):
            embedding_labels = {'': np.asarray(embedding_labels)}
        else:
            embedding_labels = {k: np.asarray(v) for k, v in embedding_labels.items()}

    # ---- leave out the panels whose recording this repeat does not hold ----
    held = {'spectral_metrics': bool(spectral_history),
            'spectrum': bool(spectral_history) and 'embedding_spectrum' in spectral_history[0],
            'embeddings': bool(embed_history_x)}
    for name in [panel for panel in panels if not held.get(panel, True)]:
        key, records, what = _RECORDED_BY[name]
        warnings.warn(
            f"panels includes '{name}' but this repeat holds no '{key}'. Pass {records} to record {what} per epoch. "
            f"Removing the '{name}' panel.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    panels = [panel for panel in panels if held.get(panel, True)]

    # ---- pre-fit reducer for consistent embedding coordinates ----
    _reduced_x: List[np.ndarray] = []
    method_label = ''

    if 'embeddings' in panels:
        embedding_dim, n_tracked = embed_history_x[0].shape[1], embed_history_x[0].shape[0]
        if embedding_dim < n_components:
            raise ValueError(f"animate(n_components={n_components}) draws {n_components} dimensions of the "
                             f"embeddings, but the embeddings of this network have only {embedding_dim}.")
        # The embeddings are those of the first rows of the data, so the first labels are their labels.
        for name, labels in (embedding_labels or {}).items():
            n_labels = labels.shape[0] if labels.ndim else 0
            if n_labels < n_tracked:
                of = f" of {name!r}" if name else ''
                raise ValueError(f"animate(embedding_labels=...){of} holds {n_labels} labels. The animation draws the "
                                 f"first {n_tracked} rows of the data, so it needs a label for each of them.")
            embedding_labels[name] = labels[:n_tracked]
        reducer, _reduced_x = _fit_reducer(embed_history_x, n_components, reduction_method)
        # The axes carry the name of the reduction that was applied. Embeddings that are drawn as they are have
        # the embedding dimensions as their axes.
        method_label = reduction_method.upper() if reducer is not None else ''

    # ---- determine column layout ----
    n_embed_label_keys = len(embedding_labels) if embedding_labels else 1
    col_spec: List[str] = []  # e.g. ['mi', 'spectral_metrics', 'embed', 'embed']
    if 'mi' in panels:
        col_spec.append('mi')
    if 'spectral_metrics' in panels:
        col_spec.append('spectral_metrics')
    if 'spectrum' in panels:
        col_spec.append('spectrum')
    if 'embeddings' in panels:
        for _ in range(n_embed_label_keys):
            col_spec.append('embed')

    if not col_spec:
        raise ValueError("No panels could be created. Check panels= against what this repeat recorded.")

    ncols = len(col_spec)
    units = setting(result.settings, 'units')
    figsize = figsize or (max(5 * ncols, 6), 4)

    # ---- build figure with per-column projections ----
    fig = plt.figure(figsize=figsize)
    axes: List[plt.Axes] = []
    for i, ptype in enumerate(col_spec):
        proj = '3d' if (ptype == 'embed' and n_components == 3) else None
        ax = fig.add_subplot(1, ncols, i + 1, projection=proj)
        axes.append(ax)

    col_ax = {ptype: ax for ptype, ax in zip(col_spec, axes)}
    embed_axes = [ax for ptype, ax in zip(col_spec, axes) if ptype == 'embed']
    embed_label_keys = list(embedding_labels.keys()) if embedding_labels else [None] * len(embed_axes)

    # ---- MI panel ----
    line_test = line_train = dot_test = None
    if 'mi' in col_ax:
        ax_mi = col_ax['mi']
        (line_test,) = ax_mi.plot([], [], color='steelblue', linewidth=1.5, label='Test MI')
        dot_test = ax_mi.scatter([], [], color='steelblue', zorder=5, s=40)
        if train_history:
            (line_train,) = ax_mi.plot([], [], color='darkorange', linewidth=1.5,
                                        linestyle='--', alpha=0.8, label='Train MI')
        if best_epoch is not None:
            ax_mi.axvline(best_epoch, color='tomato', linestyle='--',
                          linewidth=1.0, alpha=0.5, label=f'Best ({best_epoch})')
        ax_mi.set_xlim(-0.5, n_frames - 0.5)
        _mi_vals = [v for v in test_history + train_history if np.isfinite(v)]
        _mi_lo = min(_mi_vals) if _mi_vals else 0.0
        _mi_hi = max(_mi_vals) if _mi_vals else 1.0
        _mi_pad = max(abs(_mi_hi - _mi_lo) * 0.12, 0.02)
        ax_mi.set_ylim(_mi_lo - _mi_pad, _mi_hi + _mi_pad)
        ax_mi.set_xlabel('Epoch')
        ax_mi.set_ylabel(f'MI ({units})')
        ax_mi.set_title('Training History')
        ax_mi.legend(fontsize=8)
        ax_mi.grid(True, alpha=0.3)

    # ---- spectral-metrics panel ----
    line_pr = dot_pr = None
    pr_vals: List[float] = []
    if 'spectral_metrics' in col_ax and spectral_history:
        ax_sp = col_ax['spectral_metrics']
        pr_vals = [float(m.get('participation_ratio_singular', np.nan)) for m in spectral_history]
        (line_pr,) = ax_sp.plot([], [], color='mediumseagreen', linewidth=1.5,
                                 label='Participation Ratio (Singular)')
        dot_pr = ax_sp.scatter([], [], color='mediumseagreen', zorder=5, s=40)
        ax_sp.set_xlim(-0.5, len(pr_vals) - 0.5)
        _valid_pr = [v for v in pr_vals if not np.isnan(v)]
        _pr_hi = max(_valid_pr) if _valid_pr else 1.0
        ax_sp.set_ylim(0, _pr_hi * 1.15)
        ax_sp.set_xlabel('Epoch')
        ax_sp.set_ylabel('Participation Ratio (participation_ratio_singular)')
        ax_sp.set_title('Spectral Dimensionality')
        ax_sp.grid(True, alpha=0.3)

    # ---- spectrum panel ----
    bar_container = None
    if 'spectrum' in col_ax and spectral_history and 'embedding_spectrum' in spectral_history[0]:
        ax_spec = col_ax['spectrum']
        _first_spec = np.asarray(spectral_history[0]['embedding_spectrum'])
        bar_container = ax_spec.bar(range(len(_first_spec)), _first_spec,
                                     color='mediumpurple', alpha=0.8)
        _spectra = np.concatenate([np.asarray(m['embedding_spectrum'], dtype=float)
                                   for m in spectral_history if 'embedding_spectrum' in m])
        _valid_spectra = _spectra[~np.isnan(_spectra)]
        ax_spec.set_ylim(0, (_valid_spectra.max() if len(_valid_spectra) else 1.0) * 1.12)
        ax_spec.set_xlabel('Singular value index')
        ax_spec.set_ylabel('Magnitude')
        ax_spec.set_title('Spectrum (epoch 0)')
        ax_spec.grid(True, alpha=0.3, axis='y')

    # ---- embedding panels ----
    # Fix axis limits across all frames for stable animation.
    embed_scatters: List = []
    if embed_axes and _reduced_x:
        _src = _reduced_x
        _all_flat = np.concatenate(_src, axis=0)  # (n_frames * n_tracked, n_components)
        _finite = _all_flat[np.isfinite(_all_flat).all(axis=1)]
        _pad_frac = 0.06

        def _limits(dim_i):
            """The limits of one axis from the points of every epoch. A point that is not finite is not drawn."""
            lo, hi = (_finite[:, dim_i].min(), _finite[:, dim_i].max()) if len(_finite) else (0.0, 0.0)
            pad = (hi - lo) * _pad_frac or 0.1
            return lo - pad, hi + pad

        for ax_emb, lk in zip(embed_axes, embed_label_keys):
            color_arr = embedding_labels[lk] if (embedding_labels and lk in embedding_labels) else None
            c, cmap, vmin, vmax, is_categorical = _resolve_scatter_color(color_arr)

            z0 = _src[0]
            if n_components == 2:
                sc = ax_emb.scatter(z0[:, 0], z0[:, 1],
                                    c=c, cmap=cmap, vmin=vmin, vmax=vmax,
                                    s=20, alpha=0.7)
                # Set fixed limits
                for dim_i, setter in enumerate([ax_emb.set_xlim, ax_emb.set_ylim]):
                    setter(*_limits(dim_i))
                ax_emb.set_xlabel(f'{method_label}-1' if method_label else 'Dim 1')
                ax_emb.set_ylabel(f'{method_label}-2' if method_label else 'Dim 2')
            else:  # 3D
                sc = ax_emb.scatter(z0[:, 0], z0[:, 1], z0[:, 2],
                                    c=c, cmap=cmap, vmin=vmin, vmax=vmax,
                                    s=20, alpha=0.7)
                for dim_i, setter in enumerate([ax_emb.set_xlim, ax_emb.set_ylim, ax_emb.set_zlim]):
                    setter(*_limits(dim_i))
                ax_emb.set_xlabel(f'{method_label}-1' if method_label else 'Dim 1')
                ax_emb.set_ylabel(f'{method_label}-2' if method_label else 'Dim 2')
                ax_emb.set_zlabel(f'{method_label}-3' if method_label else 'Dim 3')

            label_suffix = f' ({lk})' if lk else ''
            ax_emb.set_title(f'Embeddings X{label_suffix}')

            # Add colorbar or legend
            if is_categorical:
                _add_categorical_legend(ax_emb, color_arr)
            elif c is not None:
                fig.colorbar(sc, ax=ax_emb, fraction=0.04, pad=0.04)

            embed_scatters.append(sc)

    plt.tight_layout()

    # ---- update function ----
    def update(frame: int):
        artists = []

        # MI panel
        if line_test is not None:
            epochs_so_far = list(range(frame + 1))
            line_test.set_data(epochs_so_far, test_history[:frame + 1])
            artists.append(line_test)
            if dot_test is not None:
                dot_test.set_offsets([[frame, test_history[frame]]])
                artists.append(dot_test)
        if line_train is not None and frame < len(train_history):
            line_train.set_data(list(range(frame + 1)), train_history[:frame + 1])
            artists.append(line_train)

        # Spectral metrics panel
        if line_pr is not None and frame < len(pr_vals):
            line_pr.set_data(list(range(frame + 1)), pr_vals[:frame + 1])
            artists.append(line_pr)
            if dot_pr is not None:
                dot_pr.set_offsets([[frame, pr_vals[frame]]])
                artists.append(dot_pr)

        # Spectrum panel
        if bar_container is not None and frame < len(spectral_history):
            spec = spectral_history[frame].get('embedding_spectrum')
            if spec is not None:
                spec = np.asarray(spec)
                for rect, val in zip(bar_container, spec):
                    rect.set_height(val)
                col_ax['spectrum'].set_title(f'Spectrum (epoch {frame})')
            artists.extend(list(bar_container))

        # Embedding panels
        _src = _reduced_x
        if embed_scatters and _src and frame < len(_src):
            z = _src[frame]
            for sc in embed_scatters:
                if n_components == 2:
                    sc.set_offsets(z[:, :2])
                else:
                    sc._offsets3d = (z[:, 0], z[:, 1], z[:, 2])
                artists.append(sc)
            for ax_emb, lk in zip(embed_axes, embed_label_keys):
                lsuffix = f' ({lk})' if lk else ''
                ax_emb.set_title(f'Embeddings X{lsuffix} (epoch {frame})')

        return artists

    anim = manim.FuncAnimation(
        fig, update, frames=n_frames, interval=max(1, 1000 // fps), blit=False,
    )

    if output_path is not None:
        if extension == '.gif':
            writer = manim.PillowWriter(fps=fps)
        elif manim.writers.is_available('ffmpeg'):
            writer = manim.FFMpegWriter(fps=fps)
        else:
            # PillowWriter writes a GIF only under the extension .gif.
            output_path = os.path.splitext(os.fspath(output_path))[0] + '.gif'
            warnings.warn(
                f"FFMpeg was not found and the animation is written with PillowWriter "
                f"as a GIF, to '{output_path}'. Install ffmpeg to export MP4.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
            writer = manim.PillowWriter(fps=fps)
        anim.save(output_path, writer=writer)
        logger.info(f"Animation saved to '{output_path}'.")

    if show:
        plt.show()

    return anim


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _recorded(details: dict, key: str) -> list:
    """The recording ``key`` of a network, one entry for each epoch. The list is empty when the network has none. The
    table of the repeats has NaN there for a network that failed to train."""
    history = details.get(key)
    return list(history) if finite(history) else []


def _no_curve(trainings, error) -> str:
    """Why a network has no training curve to animate. ``error`` is the message of the error that stopped its
    training, if one did. ``trainings`` is the table of the networks of its configuration, or None. The networks of
    the terms of a difference and of the chunks of the rigorous correction have their curves in that table. An
    estimator such as KSG trains no network, and a chunk of a difference keeps the combined value alone."""
    if isinstance(error, str):
        return f"The network failed to train, so animate() has no training curve to draw. {error}"
    if trainings is not None and 'test_mi_history' in trainings:
        terms = list(dict.fromkeys(trainings['term'])) if 'term' in trainings else []
        what = (f"the networks of {len(terms)} terms, {listed_as(terms)}" if terms else
                f"{len(trainings)} networks, one for each chunk of the rigorous correction")
        return (f"This result combines {what}. Each network has its own training curve, in the column "
                f"test_mi_history of result.details[config_id]['trainings']. animate() draws the training of one "
                f"network, so it has no curve to draw for this result.")
    return ("This result holds no training curve, so animate() has nothing to draw. animate() reads the curve in the "
            "column test_mi_history of result.repeats.")


# The named arguments of animate_training() besides the result. A keyword that is none of them and no key of the
# axis of the result is refused (Results._one_network).
_ARGUMENTS = tuple(name for name in inspect.signature(animate_training).parameters if name not in ('result', 'axis'))


def _auto_panels(details: dict) -> List[str]:
    """The panels that the record of one network can fill (``Results._one_network``)."""
    panels = ['mi']
    spectral = details.get('embedding_spectrum_history', [])
    if spectral:
        first = spectral[0]
        if 'embedding_spectrum' in first:
            panels.append('spectrum')
        # Always show PR line if it exists (even alongside spectrum)
        if 'participation_ratio_singular' in first or 'participation_ratio_eig' in first:
            panels.append('spectral_metrics')
    if details.get('embedding_history_x'):
        panels.append('embeddings')
    return panels


def _fit_reducer(
    embed_history: List[np.ndarray],
    n_components: int,
    reduction_method: str,
):
    """Fit a reducer on all frames' embeddings and return per-frame projections.

    Fitting on the concatenation of all frames gives consistent coordinates
    across the animation. A row that is not finite has no projection, so its
    coordinates are NaN.

    Returns
    -------
    reducer : fitted reducer object or None
    reduced_per_frame : list of (n_tracked, n_components) arrays
    """
    embedding_dim = embed_history[0].shape[1]
    if embedding_dim <= n_components or reduction_method == 'none':
        return None, [z[:, :n_components] for z in embed_history]

    all_embeds = np.concatenate(embed_history, axis=0)  # (n_frames * n_tracked, embedding_dim)

    usable = np.isfinite(all_embeds).all(axis=1)
    reducer = reduction_class(reduction_method)(n_components=n_components)
    all_reduced = np.full((len(all_embeds), n_components), np.nan, dtype=all_embeds.dtype)
    if usable.any():
        all_reduced[usable] = reducer.fit_transform(all_embeds[usable])

    n_tracked = embed_history[0].shape[0]
    reduced_per_frame = [
        all_reduced[i * n_tracked: (i + 1) * n_tracked]
        for i in range(len(embed_history))
    ]
    return reducer, reduced_per_frame


def _resolve_scatter_color(color_arr):
    """Return (c, cmap, vmin, vmax, is_categorical) for ax.scatter."""
    if color_arr is None:
        return None, None, None, None, False
    color_arr = np.asarray(color_arr)
    is_categorical = not np.issubdtype(color_arr.dtype, np.floating)
    if is_categorical:
        unique_vals = np.unique(color_arr)
        c = np.array([int(np.where(unique_vals == v)[0][0]) for v in color_arr],
                     dtype=float)
        n_cats = len(unique_vals)
        cmap = plt.colormaps.get_cmap('tab10').resampled(n_cats)
        return c, cmap, -0.5, n_cats - 0.5, True
    return color_arr.astype(float), 'viridis', None, None, False


def _add_categorical_legend(ax, color_arr):
    """Add a discrete legend for categorical colour arrays."""
    color_arr = np.asarray(color_arr)
    unique_vals = np.unique(color_arr)
    n_cats = len(unique_vals)
    cmap = plt.colormaps.get_cmap('tab10').resampled(n_cats)
    handles = [
        plt.Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=cmap(i / max(n_cats - 1, 1)),
                   label=str(v), markersize=7)
        for i, v in enumerate(unique_vals)
    ]
    ax.legend(handles=handles, fontsize=7, loc='best')
