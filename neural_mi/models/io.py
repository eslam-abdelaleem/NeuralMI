# neural_mi/models/io.py
"""Saving trained networks, and extracting embeddings from saved ones.

``Output(save_best_model_path=...)`` saves the best epoch of every network a
call trains. A call that trains one network writes to the path as given. When a
call trains several (a grid, repeats, a rigorous ladder, the terms of a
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

import os
import pickle
import re
import warnings

import numpy as np
import torch
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

from neural_mi.config import Model, check_form
from neural_mi.defaults import BASE_PARAMS_SCHEMA, norm_layer_of, setting
from neural_mi.exceptions import DataShapeError
from neural_mi.messages import as_written, function_name, logger, user_stacklevel, warn_ignored_settings
from neural_mi.places import (UNREADABLE, file_to_write, is_list, listed_as, names_a_folder, refuse_unwritable,
                              saved_file, setting_place)
from neural_mi.data.arrays import float_tensor, refuse_no_rows, refuse_not_finite, signal_array, with_window_axis
from neural_mi.devices import check_device, get_device
from neural_mi.models.critics import OWN_EMBEDDINGS, embeds_each_side, try_inherited_embeddings
from neural_mi.models.embeddings import encoder_class
from neural_mi.models.factory import ARCHITECTURE_KEYS, build_critic, check_model_settings, library_encoders


MODEL_EXTENSION = '.pt'


def resolve_model_path(path: Optional[str], name: str) -> Optional[str]:
    """The file stem a call saves its networks under.

    It is the path of :func:`neural_mi.places.file_to_write` for ``name``, the name of the function of the call. A
    generated name gets a number when a file of the folder starts with it. A path whose folder the call could not
    write to is refused here, before any work.
    """
    if path is None:
        return None
    place = setting_place('save_best_model_path')
    file = file_to_write(place, path, name, MODEL_EXTENSION)
    path = os.fspath(path)
    if not names_a_folder(path):
        refuse_unwritable(place, path, os.path.dirname(os.path.abspath(file)), file)
        return file
    refuse_unwritable(place, path, path)
    os.makedirs(path, exist_ok=True)
    stem = os.path.splitext(os.path.basename(file))[0]
    taken = {f.split('.')[0] for f in os.listdir(path)}
    base, n = stem, 1
    while any(t == base or t.startswith(base + '_') for t in taken):
        base, n = f"{stem}_{n}", n + 1
    return os.path.join(path, base + MODEL_EXTENSION)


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


class Numbered(NamedTuple):
    """The value of a label whose text an earlier value of its setting has as well, such as the second of two classes
    that one function returns. ``number`` is its place after the first of them. A message writes the value alone."""
    value: Any
    number: int

    def __repr__(self) -> str:
        return repr(self.value)


# A list whose text is longer than this stands in the name of a file as the number of its values, as the rows of a split
# do. A file system takes names of at most 255 characters, and a name has a label for each key of the grid.
_LONGEST_LIST_TEXT = 40


def label_text(value: Any) -> str:
    """The text of the value of a label in the name of a file: the values of a list or the number of the values of a
    long one, as in '300-values', the text that names a function or a class (``messages.function_name``), and the
    number of a value whose text an earlier one has (:class:`Numbered`), as the file of a saved result is numbered."""
    if isinstance(value, Numbered):
        return f"{label_text(value.value)}_{value.number}"
    if is_list(value):
        text = '-'.join(label_text(v) for v in value)
        return text if len(text) <= _LONGEST_LIST_TEXT else f"{len(value)}-values"
    return re.sub(r'[^\w.\-]+', '', function_name(value) if callable(value) else str(value))


def model_file(path: str, labels: Optional[Dict[str, Any]] = None) -> str:
    """The file one network is saved to: the call's path plus the labels of the network. The path is no label of itself
    where a grid gives several. A path that the grid gives twice has the number of its second place
    (:class:`Numbered`)."""
    own = (labels or {}).get('save_best_model_path')
    labels = {key: value for key, value in (labels or {}).items() if key != 'save_best_model_path'}
    root, ext = os.path.splitext(path)
    root = f"{root}_{own.number}" if isinstance(own, Numbered) else root
    if not labels:
        return root + ext
    suffix = '_'.join(f"{k}-{label_text(v)}" for k, v in labels.items())
    return f"{root}_{suffix}{ext}"


def with_labels(paths: Sequence[str]) -> List[str]:
    """The names of the networks that a call saves under each of ``paths``, as a line of the log writes them:
    'net_<labels>.pt' for 'net.pt'."""
    return ['_<labels>'.join(os.path.splitext(path)) for path in paths]


def announce_saving_several(paths: Sequence[str], one_each: bool) -> None:
    """Say that a call will save several networks, where, and at what cost. ``one_each`` says that the grid gives each
    network that the call saves a path of its own."""
    where = (f"{listed_as(paths)}, one for each configuration with a path." if one_each else
             f"{listed_as(with_labels(paths))}. The labels name each network by its grid values and "
             f"repeat_id, plus its n_chunks and chunk_id, term, lag, channel pair or channel_split_id where the "
             f"call has them.")
    logger.info(
        f"This call saves several networks. Output(save_best_model_path=...) writes them as "
        f"{where} Each network's path is recorded as 'model_path' in result.repeats. "
        f"Where a repeat trains several networks the paths are in "
        f"result.details[config_id]['trainings']. Every file holds a whole network and the "
        f"files can take a lot of disk space. To keep one model, rerun the configuration you "
        f"want on its own with this path."
    )


def saved_paths(raw: Dict[str, Any]) -> list:
    """The paths of every network saved while producing `raw`, the component dict of an analysis."""
    return [record['model_path'] for value in raw.values() if isinstance(value, list)
            for record in value if isinstance(record, dict) and record.get('model_path')]


class _Reference(NamedTuple):
    """A class or a function of the caller in a saved network: its name, and the pickle that finds it where its module
    can be imported. The pickle is None for a class that is defined inside a function."""
    name: str
    pickled: Optional[bytes]


class _NotFound(str):
    """The name of a class or a function that a saved network refers to and that this process cannot import."""


def _saved(value: Any) -> Any:
    """``value`` as a saved network carries it: itself, or a :class:`_Reference` for a class or a function."""
    if not callable(value):
        return value
    try:
        pickled = pickle.dumps(value)
    except Exception:
        pickled = None
    return _Reference(function_name(value), pickled)


def _loaded(value: Any) -> Any:
    """The value of a setting that a saved network carries as ``value`` (:func:`_saved`). A class or a function that
    this process cannot import is given as its name (:class:`_NotFound`)."""
    if not isinstance(value, _Reference):
        return value
    try:
        return pickle.loads(value.pickled)
    except Exception:
        return _NotFound(value.name)


def save_network(model: torch.nn.Module, params: Dict[str, Any], build_keys,
                 labels: Optional[Dict[str, Any]] = None) -> str:
    """Save `model` with what rebuilding it needs, under the call's path plus `labels`, and return the path
    written."""
    path = model_file(params['save_best_model_path'], labels)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    build_params = {k: _saved(params[k]) for k in build_keys if k in params}
    # The transforms behind the rows of each side, for a side whose signals a call transformed.
    applied, signals = params.get('_transforms') or {}, params.get('_signals') or {}
    sides = {side: [name for stream in streams for name in signals.get(stream, (stream,))] for side, streams in
             (('x', params.get('streams_x') or ('x',)), ('y', (params.get('stream_y') or 'y',)))}
    transforms = {side: ' and '.join(dict.fromkeys(applied[name] for name in names if name in applied))
                  for side, names in sides.items() if any(name in applied for name in names)}
    torch.save({'state_dict': model.state_dict(), 'build_params': build_params, 'transforms': transforms}, path)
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
    network of ``model_path``. The file and the call would describe one network in two ways. A class that this process
    cannot import has no value to compare. A setting that only a training reads produces the warning about settings
    that have no effect."""
    unread = [setting_place(name) for name in given if name not in ARCHITECTURE_KEYS]
    if unread:
        warn_ignored_settings(f"{listed_as(unread)} (extract_embeddings() trains no network and uses no decoder)")
    trained = {name: _trained_with(saved, name) for name in given
               if name in ARCHITECTURE_KEYS and name not in _SETTINGS_OF_THE_CALL}
    differ = [name for name, value in trained.items()
              if not isinstance(value, _NotFound) and _trained_with({**saved, name: given[name]}, name) != value]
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


def _reads_images(build_params: Dict[str, Any], side: str) -> bool:
    """Whether an encoder of the library that reads images only embeds ``side`` of a saved network."""
    encoder = library_encoders(build_params).get(side)
    return encoder is not None and getattr(encoder_class(encoder[1]), 'needs_image', False)


def _trained_rows(build_params: Dict[str, Any], side: str) -> str:
    """The rows of ``side`` that a saved network was trained on, as a message names them. The X of the joint term
    of a difference is a pair of rows, the rest of X and the conditioning signal, and the message says so."""
    channels, values = build_params.get(f'n_channels_{side}'), build_params.get(f'input_dim_{side}')
    name = side.upper()
    if _reads_images(build_params, side):
        return (f"images of {name} of the shape (rows, {channels}, height, width) with {values // channels} values in "
                f"each channel")
    if isinstance(channels, tuple) and isinstance(values, tuple) and len(channels) == len(values) == 2:
        first, second = (_channels_of(c, v) for c, v in zip(channels, values))
        return f"rows of {name} as a tuple of two parts, one of {first} and one of {second}"
    return f"rows of {name} with {_channels_of(channels, values)}"


def _rows_of(part, channels, values) -> torch.Tensor:
    """The rows ``part`` as a network reads them. The rows of its training had ``channels`` channels and ``values``
    values in all. A call reads rows without a window as windows of one sample (``with_window_axis``), so a network of
    such windows reads rows of two axes in this form here as well. Flat rows of windows, of ``values`` values each, get
    their channel axis back, because the scaling of the input has one number for each channel."""
    # The last digits of a product of two matrices depend on the order of the values in memory, so the values of a row
    # follow each other.
    rows = float_tensor(part).contiguous()
    if not isinstance(channels, int):
        return rows
    if channels == values:
        return with_window_axis(rows)
    return rows.reshape(len(rows), channels, -1) if rows.ndim == 2 and rows.shape[1] == values else rows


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
    setting of the architecture, so the critic is reconstructed automatically. A
    file without these keys, such as a bare state dict, raises ``ValueError``.
    Rows that the network cannot read raise ``DataShapeError`` with the form of these
    rows and of the rows of the training. So do rows with other channels than the
    rows of the training, for which some networks return values. A network that reads
    windows of any length or images of any size also embeds rows of another size than
    the rows of its training. A saved network is a pickle. Loading a pickle can run code
    that the file holds, so load only files from a source that you trust.

    Parameters
    ----------
    model_path : str or os.PathLike
        Path to the saved model file (``.pt`` or ``.pth``). A file that torch cannot read raises ``ValueError``.
    x : array-like, or a tuple of two
        The rows of X, in the form of the rows of the training:
        ``(n_samples, n_channels)`` for rows without a window and
        ``(n_samples, n_channels, window_size)`` for windows. An array of one
        dimension is one channel without a window. Windows can also be flat
        rows, ``(n_samples, n_channels * window_size)``.
        The joint term of a difference quantity reads X as a pair, and its
        saved network takes a tuple of the two parts. The pair is ``(rest of X,
        conditioning set)``, as in ``(x, given)`` for ``conditional_mi()``. For
        ``interaction_information()`` it is ``(w, x)``.
    y : array-like
        The rows of Y.
    model : nmi.Model, optional
        The settings of the network that this process cannot read from the file: a
        class of yours, such as a ``custom_encoder``, that another script or a function
        defines. The file has the name of such a class. Each setting that it sets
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
        saved = {name: _loaded(value) for name, value in loaded['build_params'].items()}
        given = model.settings() if model is not None else {}
        _refuse_other_settings(model_path, saved, given)
        bp = {**saved, **given}
        missing = {k: v for k, v in bp.items() if isinstance(v, _NotFound)}
        if missing:
            raise ValueError(
                f"'{model_path}' was trained with {', '.join(f'{k}={v}' for k, v in missing.items())}. A saved network "
                f"has the name of a class of yours and no copy of its code. Python cannot import the class here, as "
                f"one that another script or a function defines. Pass it as "
                f"model=nmi.Model({', '.join(f'{k}=...' for k in missing)})."
            )
    else:
        raise ValueError(f"{not_saved} It has no 'state_dict' and 'build_params' entries.")

    transforms = loaded.get('transforms') or {}
    if transforms:
        texts = [f"{text} transformed {listed_as([f'`{side}`' for side, own in transforms.items() if own == text])}"
                 for text in dict.fromkeys(transforms.values())]
        warnings.warn(
            f"The rows of the training of '{model_path}' came from transformed signals. {listed_as(texts)}. "
            f"extract_embeddings() transforms nothing, so rows of signals without the transform get wrong embeddings. "
            f"Fit the transform on the signals of the training and apply it to the new signals before you build their "
            f"rows, as in nmi.transforms.Standardize().fit(x).transform(x_new).",
            UserWarning, stacklevel=user_stacklevel())

    # --- Rebuild critic ---
    check_device("extract_embeddings(device=...)", device)
    _device = get_device(device)
    critic = build_critic(setting(bp, 'critic'), bp, load_weights=False)
    critic.load_state_dict(state_dict, strict=True)
    critic = critic.to(_device)
    critic.eval()

    # --- Prepare tensors ---
    rows_wanted = "extract_embeddings() cuts no window, so the rows must have the form of the rows of the training"
    # A call reads images as they are, without a window.
    rows_wanted += ("." if any(_reads_images(bp, side) for side in ('x', 'y')) else
                    ", as nmi.data.create_dataset(x, y, window_size=...) builds them.")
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

    # Each side of the given rows with the channels and the values of the rows of the training.
    given = [('x', *part) for part in (zip(x_t, *sizes['x']) if pair else [(x_t, *sizes['x'])])]
    given += [('y', y_t, *sizes['y'])]

    # A critic of the caller can give no embeddings. Its encoders then stop on rows of the form of the training as well.
    stopped = None
    if all(rows.shape[1] == channels and rows[0].numel() == values for _, rows, channels, values in given):
        stopped = try_inherited_embeddings(critic, *(tuple(part[:1].to(_device) for part in side) if isinstance(
            side, tuple) else side[:1].to(_device) for side in (x_t, y_t)))
    if bp.get('custom_critic') is not None and not embeds_each_side(critic):
        raise ValueError(f"The network of '{model_path}' gives no embedding of either side. {OWN_EMBEDDINGS}"
                         + ("" if stopped is None else f" {stopped}"))

    # The first row shows most rows of another form, so the call reads it before the others.
    embed(0, 1)

    # Rows with other channels than the rows of the training stop here. Some networks return values for them. The
    # scaling of the input repeats a row of one channel for every channel of the training. An encoder that flattens
    # its rows reads the values of other channels in the place of its own. The MLP is the only encoder of the library
    # that reads rows of more than four axes. The LRU returns values for one such row.
    encoders = {side: name for side, (_, name) in library_encoders(bp).items()}
    for side, rows, channels, values in given:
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
