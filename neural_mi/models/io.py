# neural_mi/models/io.py
"""Saving trained networks, and extracting embeddings from saved ones.

``Output(save_best_model_path=...)`` saves the best epoch of every network a
call trains. A call that trains one network writes to the path as given. When a
call trains several (a grid, repeats, a rigorous ladder, the components of a
difference quantity, lags, channel pairs, splits), each network's file name
carries the labels that identify it, and every path is recorded as
``model_path`` beside that network's row in ``result.repeats`` or
``details[config_id]['trainings']``. A directory in place of a file name saves
under a generated name in that directory.

:func:`extract_embeddings` reloads a saved critic and embeds any pair of input
arrays with it. A saved model carries a ``build_params`` dict beside its state
dictionary, so the architecture is rebuilt automatically. A file that is not in
that form is refused.
"""
from __future__ import annotations

import datetime
import os
import pickle
import re

import numpy as np
import torch
from typing import Dict, Any, Optional, Tuple, Union

from neural_mi.config import Model, check_form
from neural_mi.defaults import BASE_PARAMS_SCHEMA, norm_layer_of, setting
from neural_mi.exceptions import DataShapeError
from neural_mi.messages import as_written, function_name, logger, warn_ignored_settings
from neural_mi.places import UNREADABLE, listed_as, saved_file, setting_place, wrong_value
from neural_mi.data.arrays import float_tensor, refuse_no_rows, refuse_not_finite, signal_array, with_window_axis
from neural_mi.devices import check_device, get_device
from neural_mi.models.factory import ARCHITECTURE_KEYS, build_critic, check_model_settings, library_encoders


MODEL_EXTENSION = '.pt'
_WRITABLE = "a path that this process can write to"


def _refuse_unwritable(folder: str, given: str, file: Optional[str] = None) -> None:
    """Refuse, before any work, a path of ``Output(save_best_model_path=...)`` that the call could not write to:
    an existing ``file`` that this process may not write, or a ``folder`` whose nearest existing part is no folder
    or one that this process may not write to. The call creates the parts of the folder that do not exist."""
    place, what = setting_place('save_best_model_path'), _WRITABLE
    if file is not None and os.path.exists(file) and not (os.path.isfile(file) and os.access(file, os.W_OK)):
        raise ValueError(f"{wrong_value(place, given, what)} The file exists and this process may not write to it.")
    existing = os.path.abspath(folder)
    while not os.path.exists(existing):
        existing = os.path.dirname(existing)
    if not os.path.isdir(existing):
        raise ValueError(f"{wrong_value(place, given, what)} The part {existing} of the path is a file and not a "
                         f"folder.")
    if not os.access(existing, os.W_OK):
        raise ValueError(f"{wrong_value(place, given, what)} The nearest folder of the path that exists, "
                         f"{existing}, does not let this process write to it.")


def resolve_model_path(path: Optional[str], name: str) -> Optional[str]:
    """The file stem a call saves its networks under.

    A directory (an existing one, or a path ending in a separator) becomes
    ``<dir>/neuralmi_<name>_<timestamp>.pt``, numbered when that stem is taken.
    ``name`` is the name of the function of the call. A file name is used as given, with ``.pt`` added when it
    has no extension. An empty text names no file. It is refused here, and so is a path whose folder the call could
    not write to, before any work.
    """
    if path is None:
        return None
    path = os.fspath(path)
    if not path:
        raise ValueError(f"{wrong_value(setting_place('save_best_model_path'), path, _WRITABLE)} An empty text "
                         f"names no file.")
    folder = path.endswith(('/', os.sep)) or os.path.isdir(path)
    if folder:
        _refuse_unwritable(path, path)
    else:
        root, ext = os.path.splitext(path)
        _refuse_unwritable(os.path.dirname(os.path.abspath(path)), path, path if ext else root + MODEL_EXTENSION)
    if folder:
        os.makedirs(path, exist_ok=True)
        stem = f"neuralmi_{name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        taken = {f.split('.')[0] for f in os.listdir(path)}
        base, n = stem, 1
        while any(t == base or t.startswith(base + '_') for t in taken):
            base, n = f"{stem}_{n}", n + 1
        return os.path.join(path, base + MODEL_EXTENSION)
    root, ext = os.path.splitext(path)
    return path if ext else root + MODEL_EXTENSION


# The key under which a producer gathers the labels of a network in its params, until the task of the network
# takes them (analysis.task.make_task).
MODEL_LABELS = '_model_labels'


def with_model_labels(params: Dict[str, Any], **labels) -> Dict[str, Any]:
    """A copy of `params` with `labels` added to the labels of its network. The labels tell the network apart from
    the other networks of its call. They name the file of a saved network and a network that fails to train
    (analysis.task). The messages of a rigorous fit name them as well (analysis.ladder.fit_ladders)."""
    out = dict(params)
    out[MODEL_LABELS] = {**(params.get(MODEL_LABELS) or {}), **labels}
    return out


def _label_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return '-'.join(_label_value(v) for v in value)
    return re.sub(r'[^\w.\-]+', '', str(value))


def model_file(path: str, labels: Optional[Dict[str, Any]] = None) -> str:
    """The file one network is saved to: the call's path plus the labels of the network."""
    if not labels:
        return path
    root, ext = os.path.splitext(path)
    suffix = '_'.join(f"{k}-{_label_value(v)}" for k, v in labels.items())
    return f"{root}_{suffix}{ext}"


def announce_saving_several(save_path: str) -> None:
    """Say that a call will save every network it trains, where, and at what cost."""
    root, ext = os.path.splitext(save_path)
    logger.info(
        f"This call trains several networks. Output(save_best_model_path=...) saves every one of "
        f"them as {root}_<labels>{ext}. The labels name each network by its grid values and "
        f"repeat_id, plus its n_chunks and chunk_id, term, lag, channel pair or channel_split_id where the "
        f"call has them. Each network's path is recorded as 'model_path' in result.repeats. "
        f"Where a repeat trains several networks the paths are in "
        f"result.details[config_id]['trainings']. Every file holds a whole network and the "
        f"files can take a lot of disk space. To keep one model, rerun the configuration you "
        f"want on its own with this path."
    )


def saved_paths(raw: Dict[str, Any]) -> list:
    """The paths of every network saved while producing `raw`, the component dict of an analysis."""
    return [record['model_path'] for value in raw.values() if isinstance(value, list)
            for record in value if isinstance(record, dict) and record.get('model_path')]


def _saved(value: Any) -> Any:
    """``value`` as a saved network carries it: itself, or, for a class pickle cannot store (one defined
    inside a function), a note naming it that ``extract_embeddings`` reports."""
    try:
        pickle.dumps(value)
        return value
    except Exception:
        return _Unsaved(function_name(value))


class _Unsaved(str):
    """The name of a setting's value that could not be saved with a network."""


def save_network(model: torch.nn.Module, params: Dict[str, Any], build_keys,
                 labels: Optional[Dict[str, Any]] = None) -> str:
    """Save `model` with what rebuilding it needs, under the call's path plus `labels`, and return the path
    written."""
    path = model_file(params['save_best_model_path'], labels)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    build_params = {k: _saved(params[k]) for k in build_keys if k in params}
    torch.save({'state_dict': model.state_dict(), 'build_params': build_params}, path)
    logger.debug(f"Model saved to {path}.")
    return os.path.abspath(path)


# Two settings of the architecture belong to the call that builds a network and not to the trained network. The first
# bounds the memory of an evaluation. The second is the threshold of a line of the log.
_SETTINGS_OF_THE_CALL = ('max_rows_at_once', 'warn_first_layer_parameters_above')


def _trained_with(build_params: Dict[str, Any], name: str) -> Any:
    """The setting ``name`` that a network of ``build_params`` was built with. A setting of Y without a value of its
    own is the setting of X, and ``norm_layer='auto'`` is no norm layer."""
    if name == 'norm_layer':
        return norm_layer_of(build_params)
    value = build_params[name] if name in build_params else BASE_PARAMS_SCHEMA[name].get('default')
    if value is None and name.endswith('_y'):
        return _trained_with(build_params, name[:-len('_y')])
    return tuple(value) if isinstance(value, (list, tuple)) else value


def _refuse_other_settings(model_path: str, saved: Dict[str, Any], given: Dict[str, Any]) -> None:
    """Refuse a setting of ``given`` that differs from the one of ``saved``, the settings that were saved with the
    network of ``model_path``. The file and the call would describe one network in two ways. A class that the file
    could not store has no value to compare. A setting that only a training reads produces the warning about settings
    that have no effect."""
    unread = [setting_place(name) for name in given if name not in ARCHITECTURE_KEYS]
    if unread:
        warn_ignored_settings(f"{listed_as(unread)} (extract_embeddings() trains no network and uses no decoder)")
    trained = {name: _trained_with(saved, name) for name in given
               if name in ARCHITECTURE_KEYS and name not in _SETTINGS_OF_THE_CALL}
    differ = [name for name, value in trained.items()
              if not isinstance(value, _Unsaved) and _trained_with({**saved, name: given[name]}, name) != value]
    if differ:
        of_file, of_call = (', '.join(f'{name}={as_written(values[name])}' for name in differ)
                            for values in ({**trained, **{k: v for k, v in saved.items() if v is not None}}, given))
        raise ValueError(f"The network of '{model_path}' was trained with {of_file}. The call gives "
                         f"model=nmi.Model({of_call}). A trained network keeps its settings, so leave out what "
                         f"differs.")


EMBEDDING_BATCH = 512  # internal batch size; no effect on results


def _channels_of(channels: int, values: int) -> str:
    """One part of a row as a message names it: its channels and the values of each channel in a window, from
    ``n_channels`` and ``input_dim`` (the channels times the values of a channel). A value is a sample, a bin or
    the slot of a spike, as the signal gives it."""
    each = values // channels
    return f"{channels} channel{'' if channels == 1 else 's'} of {each} value{'' if each == 1 else 's'}"


def _trained_rows(build_params: Dict[str, Any], side: str) -> str:
    """The rows of ``side`` that a saved network was trained on, as a message names them. The X of the joint term
    of a difference is a pair of rows, the rest of X and the conditioning signal, and the message says so."""
    channels, values = build_params.get(f'n_channels_{side}'), build_params.get(f'input_dim_{side}')
    name = side.upper()
    if isinstance(channels, tuple) and isinstance(values, tuple) and len(channels) == len(values) == 2:
        first, second = (_channels_of(c, v) for c, v in zip(channels, values))
        return f"rows of {name} as a tuple of two parts, one of {first} and one of {second}"
    return f"rows of {name} with {_channels_of(channels, values)}"


def _rows_of(part, channels, values) -> torch.Tensor:
    """The rows ``part`` as a network reads them. The rows of its training had ``channels`` channels and ``values``
    values in all. A call reads rows without a window as windows of one sample (``with_window_axis``), so a network of
    such windows reads rows of two axes in this form here as well."""
    # The last digits of a product of two matrices depend on the order of the values in memory, so the values of a row
    # follow each other.
    rows = float_tensor(part).contiguous()
    return with_window_axis(rows) if isinstance(channels, int) and channels == values else rows


def _has_trained_channels(rows: torch.Tensor, channels: int, values: int) -> bool:
    """Whether ``rows`` have the channels of the rows of the training. Those rows had ``channels`` channels and
    ``values`` values in all. Rows with a channel axis, ``(rows, channels, ...)``, must have that many channels.
    Flat rows, ``(rows, values)``, must have that many values."""
    return rows.shape[1] == (channels if rows.ndim >= 3 else values)


def extract_embeddings(
    model_path: Union[str, os.PathLike],
    x,
    y,
    model: Optional[Model] = None,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a saved critic and extract the embeddings of the rows ``x`` and ``y``.

    All samples are embedded in original order, with no subsampling and no
    shuffling, so the returned arrays are index-aligned with the input arrays.
    Inference runs in mini-batches to avoid OOM errors on large datasets.

    A saved model is a dict with ``'state_dict'`` and ``'build_params'`` keys, as
    ``Output(save_best_model_path=...)`` writes it. ``build_params`` holds every
    architecture hyperparameter, so the critic is reconstructed automatically. A
    file without these keys, such as a bare state dict, raises ``ValueError``.
    Rows of another form than the rows of the training raise ``DataShapeError`` with
    the form of both. A row that the network cannot read stops the call in this
    way. So do rows with other channels than the rows of the training, for which
    some networks return values. A saved network is a pickle. Loading a pickle can run code
    that the file holds, so load only files from a source that you trust.

    Parameters
    ----------
    model_path : str or os.PathLike
        Path to the saved model file (``.pt`` or ``.pth``). A file that torch cannot read raises ``ValueError``.
    x : array-like, or a tuple of two
        The rows of X, in the form of the rows of the training:
        ``(n_samples, n_channels)`` for rows without a window and
        ``(n_samples, n_channels, window_size)`` for windows. An array of one
        dimension is one channel without a window. An MLP reads windows as
        flat rows, ``(n_samples, n_channels * window_size)``, too.
        The joint term of a difference quantity reads X as the pair ``(rest
        of X, conditioning set)``. Its saved network takes that tuple.
    y : array-like
        The rows of Y.
    model : nmi.Model, optional
        The settings of the network that could not be saved with it, such as a
        ``custom_encoder`` defined inside a function. Each setting that it sets
        takes the check of a call. A setting that differs from the saved one
        stops the call with both values. Two settings can differ, because they
        do not describe the network: ``max_rows_at_once`` and
        ``warn_first_layer_parameters_above``.
    device : str, optional
        Compute device (e.g., ``'cpu'``, ``'cuda'``). The CPU when None.

    Returns
    -------
    embeddings_x : np.ndarray
        Shape ``(n_samples, embedding_dim)``.
    embeddings_y : np.ndarray
        Shape ``(n_samples, embedding_dim)``, or ``(n_samples, embedding_dim_y)``
        for a network that was trained with ``Model(embedding_dim_y=...)``.

    Examples
    --------
    >>> zx, zy = nmi.extract_embeddings('best_model.pt', x_test, y_test)
    >>> print(zx.shape)   # (n_samples, embedding_dim)
    """
    check_form('extract_embeddings', 'model', model)
    # The settings of the model take the one check, as the settings of a call do.
    check_model_settings(model)
    # --- Load checkpoint ---
    writer = "Output(save_best_model_path=...)"
    # torch reads an open file as well.
    if not hasattr(model_path, 'read'):
        model_path = saved_file("extract_embeddings(model_path=...)", model_path, writer)
    not_saved = f"'{model_path}' is not a network saved by `{writer}`."
    try:
        loaded = torch.load(model_path, map_location='cpu', weights_only=False)
    except UNREADABLE as error:
        raise ValueError(f"{not_saved} torch cannot read it.") from error

    if isinstance(loaded, dict) and 'state_dict' in loaded and 'build_params' in loaded:
        state_dict = loaded['state_dict']
        given = model.settings() if model is not None else {}
        _refuse_other_settings(model_path, loaded['build_params'], given)
        bp = {**loaded['build_params'], **given}
        unsaved = {k: v for k, v in bp.items() if isinstance(v, _Unsaved)}
        if unsaved:
            raise ValueError(
                f"'{model_path}' was trained with {', '.join(f'{k}={v}' for k, v in unsaved.items())}. A class "
                f"defined inside a function cannot be saved with the network. Pass it as "
                f"model=nmi.Model({', '.join(f'{k}=...' for k in unsaved)})."
            )
    else:
        raise ValueError(f"{not_saved} It has no 'state_dict' and 'build_params' entries.")

    # --- Rebuild critic ---
    check_device("extract_embeddings(device=...)", device)
    _device = get_device(device)
    critic = build_critic(setting(bp, 'critic'), bp)
    critic.load_state_dict(state_dict, strict=True)
    critic = critic.to(_device)
    critic.eval()

    # --- Prepare tensors ---
    rows_wanted = ("extract_embeddings() cuts no window, so the rows must have the form of the rows of the "
                   "training, as nmi.data.create_dataset(x, y, window_size=...) builds them.")
    # A tuple is the pair of a joint term, or rows as a tuple gives them. A network of a joint term reads the pair. For
    # every other network a tuple of two arrays of two or more axes is a pair, and the call refuses it.
    takes_pair = isinstance(bp.get('n_channels_x'), tuple)
    pair = isinstance(x, tuple) and (takes_pair or (len(x) == 2 and all(getattr(part, 'ndim', 0) > 1 for part in x)))
    if pair != takes_pair or (pair and len(x) != 2):
        given = f"a tuple of {len(x)} parts" if pair else "one array"
        raise DataShapeError(
            f"The network of '{model_path}' was trained on {_trained_rows(bp, 'x')}. `x` is {given}. {rows_wanted}")
    x, y = tuple(signal_array(part) for part in x) if pair else signal_array(x), signal_array(y)
    for name, part in [('x', part) for part in (x if pair else (x,))] + [('y', y)]:
        refuse_no_rows(name, part)
        refuse_not_finite(f'`{name}`', part)
    sizes = {side: (bp.get(f'n_channels_{side}'), bp.get(f'input_dim_{side}')) for side in ('x', 'y')}
    x_t = tuple(map(_rows_of, x, *sizes['x'])) if pair else _rows_of(x, *sizes['x'])
    y_t = _rows_of(y, *sizes['y'])

    for part in (x_t if pair else (x_t,)):
        if part.shape[0] != y_t.shape[0]:
            raise DataShapeError(f"`x` and `y` must have the same number of rows. They have {part.shape[0]} and "
                                 f"{y_t.shape[0]}.")

    def another_form() -> DataShapeError:
        shapes = (tuple(tuple(part.shape) for part in x) if pair else tuple(x.shape), tuple(y.shape))
        return DataShapeError(
            f"The network of '{model_path}' cannot read rows of the shapes {shapes[0]} and {shapes[1]}. It was "
            f"trained on {_trained_rows(bp, 'x')} and {_trained_rows(bp, 'y')}. {rows_wanted}")

    def embed(start: int, end: int):
        """The embeddings of the rows from ``start`` to ``end``. A row that the network cannot read stops in torch,
        with an error about its sizes or about its axes, and the call stops with the form of both."""
        bx = tuple(part[start:end].to(_device) for part in x_t) if pair else x_t[start:end].to(_device)
        try:
            with torch.no_grad():
                return critic.get_embeddings(bx, y_t[start:end].to(_device))
        except (RuntimeError, IndexError) as error:
            raise another_form() from error

    # The first row shows most rows of another form, so the call reads it before the others.
    embed(0, 1)

    # Rows with other channels than the rows of the training stop here. Some networks return values for them. The
    # scaling of the input repeats a row of one channel for every channel of the training. An encoder that flattens
    # its rows reads the values of other channels in the place of its own. The MLP is the only encoder of the library
    # that reads rows of more than four axes. The LRU returns values for one such row.
    encoders = {side: name for side, (_, name) in library_encoders(bp).items()}
    given = [('x', *part) for part in (zip(x_t, *sizes['x']) if pair else [(x_t, *sizes['x'])])]
    for side, rows, channels, values in given + [('y', y_t, *sizes['y'])]:
        if rows.ndim > 4 and encoders.get(side, 'mlp') != 'mlp':
            raise another_form()
        if isinstance(channels, int) and isinstance(values, int) and not _has_trained_channels(rows, channels, values):
            raise another_form()

    # --- Extract embeddings in mini-batches, preserving sample order ---
    n = y_t.shape[0]
    zx_parts, zy_parts = [], []
    for start in range(0, n, EMBEDDING_BATCH):
        bzx, bzy = embed(start, min(start + EMBEDDING_BATCH, n))
        zx_parts.append(bzx.detach().cpu())
        zy_parts.append(bzy.detach().cpu())

    return torch.cat(zx_parts, dim=0).numpy(), torch.cat(zy_parts, dim=0).numpy()
