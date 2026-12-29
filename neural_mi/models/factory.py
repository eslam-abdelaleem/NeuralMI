"""The critic factory: the network that the settings of a call name.

`build_critic` builds the critic of a call from its settings. It is a library critic of encoders that
`ENCODERS` or torchvision names, or a custom critic from a recipe of the user. `ARCHITECTURE_KEYS` lists every setting
that the build reads, so that a saved network is rebuilt as it was trained.
"""
import functools
import inspect
import warnings
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn

from neural_mi.defaults import (BASE_PARAMS_SCHEMA, NO_NORM_LAYER, default_of, norm_layer_of, processor_setting, setting,
                                setting_of_y)
from neural_mi.data.arrays import form_of
from neural_mi.messages import as_written, logger, user_stacklevel
from neural_mi.places import check_value, listed_as, setting_place
from neural_mi.models.critics import (CRITICS, BaseCritic, ConcatCritic, HybridCritic, SeparableCritic,
                                      batch_size_of, embeds_each_side)
from neural_mi.models.decoders import OUTPUT_ACTIVATIONS, decoder_class
from neural_mi.models.embeddings import (ACTIVATIONS, ENCODERS, MLP, NORM_LAYERS, POOLING_METHODS, BranchedEncoder,
                                         FrozenEncoder, InputScaling, TorchvisionEncoder, VariationalWrapper,
                                         check_heads, encoder_class, hidden_widths, no_widths, unknown_encoder)



def accepts_kwarg(cls: type, name: str) -> bool:
    """Whether ``cls.__init__`` can receive ``name``, directly or via **kwargs."""
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(prm.kind is inspect.Parameter.VAR_KEYWORD for prm in params.values())


# The Model settings an encoder or a head can read beyond its sizes: the union of the settings that the
# encoders of the library and the networks of torchvision declare (BaseEncoder.settings).
MODEL_SETTINGS = tuple(sorted(set().union(*(cls.settings for cls in (*ENCODERS.values(), TorchvisionEncoder)))))


def takes_width_list(name: str) -> bool:
    """Whether the encoder `name` takes a list in `hidden_dim`, one width for each hidden layer."""
    return getattr(encoder_class(name), 'hidden_dim_list', None) is True


def _width_list_names() -> str:
    """The encoders that take a list in `hidden_dim`, as a message names them."""
    return listed_as([f"'{name}'" for name, cls in ENCODERS.items() if cls.hidden_dim_list is True]
                     + ["the networks of torchvision"])


# The encoders that take an empty list in hidden_dim: the MLP, and a network of torchvision, whose MLP head is then one
# linear layer.
_TAKES_NO_WIDTH = (MLP, TorchvisionEncoder)


# Every setting build_critic reads, and so the list a saved network carries for
# extract_embeddings to rebuild it as it was trained (models.io.save_network).
# build_critic sees nothing else, so the two cannot drift apart.
ARCHITECTURE_KEYS = (
    'critic', 'encoder', 'embedding_dim', 'hidden_dim', 'n_layers',
    'encoder_y', 'embedding_dim_y', 'hidden_dim_y', 'n_layers_y',
    'custom_critic', 'custom_encoder', 'custom_encoder_y', 'hidden_dim_head', 'n_layers_head',
    'use_variational', 'use_shared_encoder', 'max_rows_at_once',
    'input_dim_x', 'input_dim_y', 'n_channels_x', 'n_channels_y',
    'difference_term', '_padding_values', 'streams_x', 'stream_y', 'use_input_scaling',
    'freeze_encoder', 'use_pretrained_weights_y', 'freeze_encoder_y',
    'input_scaling_x', 'input_scaling_y', 'warn_first_layer_parameters_above', 'use_zero_start',
) + MODEL_SETTINGS


# What a custom critic recipe can take, by name: the input sizes the task
# computed, and the architecture settings.
CRITIC_SIZES = ('input_dim_x', 'input_dim_y', 'n_channels_x', 'n_channels_y', 'window_size_x', 'window_size_y')
CRITIC_SETTINGS = ('embedding_dim', 'hidden_dim', 'n_layers', 'use_input_scaling') + MODEL_SETTINGS

# The sizes that an encoder is built with, and every name that a custom encoder class can have after its input size.
ENCODER_SIZES = ('hidden_dim', 'embedding_dim', 'n_layers')
ENCODER_ARGUMENTS = ENCODER_SIZES + MODEL_SETTINGS + ('window_size', 'padding_value')

# The words that a setting of nmi.Model takes, from the registries of the models. A call checks the settings of its
# model with them (validation.ALLOWED_VALUES), and so does extract_embeddings (check_model_settings).
MODEL_CHOICES = {
    'critic': list(CRITICS),
    'norm_layer': [*NO_NORM_LAYER, *NORM_LAYERS],
    'activation': list(ACTIVATIONS),
    'pooling_method': list(POOLING_METHODS),
    'decoder_output_activation_x': list(OUTPUT_ACTIVATIONS),
    'decoder_output_activation_y': list(OUTPUT_ACTIVATIONS),
}


def check_model_settings(model) -> None:
    """The one check of each setting that ``model`` holds, a ``nmi.Model`` or None, against its entry of the schema
    and its words (``places.check_value``), as a call checks it."""
    for key, value in (model.settings() if model is not None else {}).items():
        if key in BASE_PARAMS_SCHEMA and value is not None:
            check_value(setting_place(key), BASE_PARAMS_SCHEMA[key], value, MODEL_CHOICES.get(key))


def check_custom_critic(recipe) -> None:
    """Refuse a ``custom_critic`` that is not a recipe: an object would be trained in place and shared by every
    repeat and every term of a difference."""
    if recipe is None:
        return
    if isinstance(recipe, nn.Module) or not callable(recipe):
        raise TypeError(
            f"Model(custom_critic=...) takes a class or a function that builds the critic, and got "
            f"{type(recipe).__name__!r} object. The library calls it in each task, under that task's seed, "
            f"so every repeat and every term of a difference trains a critic of its own. An object would be "
            f"trained in place and shared by all of them. Pass the class, Model(custom_critic=MyCritic), or a "
            f"function, Model(custom_critic=make_critic) with def make_critic(input_dim_x, input_dim_y): "
            f"return MyCritic(input_dim_x, input_dim_y). It receives the parameters it names among "
            f"{', '.join(CRITIC_SIZES + CRITIC_SETTINGS)}."
        )


def _parameters_of(recipe) -> Mapping[str, inspect.Parameter]:
    """The parameters of a critic recipe by name. A callable whose signature Python cannot read, such as some built-in
    functions, has none here."""
    try:
        return inspect.signature(recipe).parameters
    except (TypeError, ValueError):
        return {}


def _refuse_required(place: str, parameters, passed, can_name: str) -> None:
    """Refuse a class or a recipe of the caller that has a parameter without a default among ``parameters`` that is
    not in ``passed``, the names that the library passes to it. ``can_name`` says which names it can have."""
    required = [p.name for p in parameters if p.default is p.empty and p.name not in passed
                and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    if required:
        raise TypeError(f"{place} requires {listed_as([repr(name) for name in required])}, but the library does not "
                        f"pass {'it' if len(required) == 1 else 'them'}. {can_name}")


def _check_custom_encoder(setting_name: str, cls: type, passed: Mapping[str, Any]) -> None:
    """Refuse a class of ``custom_encoder`` or ``custom_encoder_y`` (``setting_name``) that the library cannot build.
    The library passes the input size as the first argument and the names of ``passed`` as keywords."""
    try:
        parameters = list(inspect.signature(cls).parameters.values())
    except (TypeError, ValueError):
        return
    place = f"Model({setting_name}={as_written(cls)})"
    if not issubclass(cls, nn.Module):
        raise TypeError(f"{place} must be a subclass of torch.nn.Module.")
    if not parameters or parameters[0].kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.VAR_KEYWORD):
        raise TypeError(f"{place} takes no argument by position. The library passes the input size as the first "
                        f"argument of its __init__.")
    _refuse_required(place, parameters[1:], passed,
                     f"The first parameter of the class receives the input size. The class can name any of "
                     f"{', '.join(ENCODER_ARGUMENTS)}.")


def critic_recipe_takes(recipe) -> Optional[set]:
    """The names a critic recipe takes among ``CRITIC_SIZES`` and ``CRITIC_SETTINGS``, or None when it takes
    them all (``**kwargs``)."""
    parameters = _parameters_of(recipe)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return None
    return set(parameters) & set(CRITIC_SIZES + CRITIC_SETTINGS)


def _scaling_modes(settings: Dict[str, Any], n_parts_x: int
                   ) -> Tuple[Tuple[Optional[str], ...], Optional[str]]:
    """How the critic scales each part of its X input and its Y input, as the task decided for the streams
    behind them (``input_scaling_x``, ``input_scaling_y``, :func:`neural_mi.data.processors.side_scaling`): a mode
    of :class:`neural_mi.models.embeddings.ChannelScaling`, or None for an input left as it is."""
    fx = settings.get('input_scaling_x')
    fx = tuple(fx) if isinstance(fx, (tuple, list)) else (fx,)
    # A pair X whose parts were decided as one input (rows that an analysis built itself) takes that decision for both.
    return (fx if len(fx) == n_parts_x else fx[:1] * n_parts_x), settings.get('input_scaling_y')


def _side_padding(settings: Dict[str, Any], side: str):
    """The value that pads the spike times of ``side`` ('x' or 'y'), a pair of them for a paired input: as the call
    read it from the record of each signal (``_padding_values``), or the default of a spike record. ``streams_x`` and
    ``stream_y`` name the signals that the task reads as the two sides. A signal without a value has that of X, as its
    scaling has (:func:`neural_mi.data.processors.side_scaling`)."""
    values = settings.get('_padding_values') or {}
    default = values.get('x', processor_setting('spike', {}, 'padding_value'))
    channels = settings.get(f'n_channels_{side}')
    streams = ((settings.get('stream_y', 'y'),) if side == 'y' else
               settings.get('streams_x') or ('x',) * (len(channels) if isinstance(channels, tuple) else 1))
    padding = tuple(values.get(name, default) for name in streams)
    return padding if isinstance(channels, tuple) else padding[0]


def _scaled_input(net: nn.Module, settings: Dict[str, Any], side: str, modes, centre: bool,
                  masks_padding: bool = False, always: bool = False) -> nn.Module:
    """``net`` behind :class:`InputScaling` for the input of ``side`` ('x' or 'y') under ``modes``
    (:func:`_scaling_modes`), or ``net`` itself when no part is scaled and not ``always``. ``centre`` is
    False for an encoder without biases. An encoder that reads the padding value (``masks_padding``, such as
    DeepSets) reads spike times, so each part it scales is scaled as spike times and keeps that value."""
    if not any(modes) and not always:
        return net
    if masks_padding:
        modes = tuple(tuple((mode and 'times', width) for mode, width in part) if isinstance(part, tuple)
                      else part and 'times' for part in modes)
    return InputScaling(net, settings[f'n_channels_{side}'], modes, centre=centre, empty=_side_padding(settings, side))


def encoders_scale(use_input_scaling, custom_critic=None) -> bool:
    """Whether the encoders scale their own input: ``Model(use_input_scaling=...)`` is set and reaches them. Every
    encoder the library builds takes it, and a ``custom_critic`` only when its recipe names it."""
    if not use_input_scaling:
        return False
    if custom_critic is None:
        return True
    takes = critic_recipe_takes(custom_critic)
    return takes is None or 'use_input_scaling' in takes


def _custom_critic(recipe, params: Dict[str, Any]) -> nn.Module:
    """The critic a ``custom_critic`` recipe builds, called with the sizes and settings it names."""
    check_custom_critic(recipe)

    available = {**{key: params.get(key) for key in CRITIC_SIZES[:4]},
                 'window_size_x': _window_of(params, 'x'), 'window_size_y': _window_of(params, 'y'),
                 **{name: setting(params, name) for name in CRITIC_SETTINGS}}
    available['norm_layer'] = norm_layer_of(params)
    takes = critic_recipe_takes(recipe)
    kwargs = available if takes is None else {name: available[name] for name in takes}
    _refuse_required(f"Model(custom_critic={as_written(recipe)})", _parameters_of(recipe).values(), kwargs,
                     f"The recipe can name any of {', '.join(CRITIC_SIZES + CRITIC_SETTINGS)}.")
    try:
        critic = recipe(**kwargs)
    except Exception as error:
        if isinstance(params.get('n_channels_x'), tuple):
            error.add_note(
                "In the joint term of a difference, X is the pair (rest of X, conditioning set). The critic "
                "receives X as a tuple of two tensors. input_dim_x, n_channels_x and window_size_x are pairs of "
                "the sizes of the two parts."
            )
        raise
    if not isinstance(critic, nn.Module):
        raise TypeError(f"Model(custom_critic=...) must build a torch.nn.Module. It built a "
                        f"{type(critic).__name__!r}.")
    critic.register_forward_hook(functools.partial(_check_scores, f"Model(custom_critic={as_written(recipe)})"))
    return critic


def _check_scores(place: str, critic: nn.Module, args, returned) -> None:
    """Refuse what the critic of the caller (``place``) returned when it is no pair of the scores and a KL term, with
    one score for each pair of rows. torch calls it after each forward pass of the critic."""
    shape = tuple(batch_size_of(side) for side in args[:2])
    if (isinstance(returned, (tuple, list)) and len(returned) == 2 and isinstance(returned[0], torch.Tensor)
            and tuple(returned[0].shape) == shape):
        return
    raise ValueError(
        f"The forward(x, y) of {place} must return two values, the scores and a KL term. The scores are a tensor of "
        f"shape {shape} here, with one row for each row of x and one column for each row of y. A critic without a KL "
        f"term returns torch.tensor(0.0) for it. It returned {form_of(returned)}.")


def _check_embedding(place: str, encoder: nn.Module, args, returned, *, width: Optional[int], with_kl: bool,
                     flattened: bool) -> None:
    """Refuse what an encoder of the caller (``place``) returned when it is no matrix with one row for each row of its
    input. ``width`` is the number of columns that the next part of the network reads, or None where that part reads any
    number. ``with_kl`` says that the next part also takes a pair of the embedding and a KL term, as the critics do, and
    ``flattened`` that it flattens each row, as an MLP head does. torch calls it after each forward pass of the
    encoder."""
    embedding = returned[0] if with_kl and isinstance(returned, tuple) and len(returned) == 2 else returned
    if flattened and isinstance(embedding, torch.Tensor) and embedding.ndim:
        embedding = embedding.reshape(len(embedding), -1)
    n_rows = batch_size_of(args[0])
    if (isinstance(embedding, torch.Tensor) and embedding.ndim == 2 and len(embedding) == n_rows
            and width in (None, embedding.shape[1])):
        return
    columns = "one column for each dimension of the embedding" if width is None else f"{width} columns"
    raise ValueError(
        f"The forward(x) of {place} must return the embeddings, a tensor of two axes with one row for each of the "
        f"{n_rows} rows of x and {columns}. It returned {form_of(returned)}."
        + ("" if width is None else f" A class that names embedding_dim in its __init__ gets that number, {width}."))


def names(cls, key: str) -> bool:
    """Whether ``cls.__init__`` names ``key`` as a parameter of its own."""
    try:
        return key in inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return False


# The settings that say which encoder embeds each side (side_encoders, library_encoders).
SIDE_ENCODER_SETTINGS = ('critic', 'custom_critic', 'encoder', 'custom_encoder', 'encoder_y', 'custom_encoder_y')


class SideEncoder(NamedTuple):
    """The encoder of one side: the setting that gives it, and the name of the encoder or the class of the caller."""
    setting: str
    name: Optional[str]
    custom: Optional[type]

    @property
    def of_y(self) -> bool:
        """Whether a setting of Y gives the encoder (``encoder_y`` or ``custom_encoder_y``)."""
        return self.setting.endswith('_y')


def side_encoders(settings: Dict[str, Any]) -> Dict[str, SideEncoder]:
    """The encoder of each side, ``'x'`` and ``'y'``, that ``settings`` give. A class (``custom_encoder``,
    ``custom_encoder_y``) takes the place of a name (``encoder``, ``encoder_y``). Y has the encoder of X unless a
    setting of Y gives one. Every part of the library reads the encoder of a side from here."""
    def given(name, encoder, custom_name, custom):
        if custom is not None:
            return SideEncoder(custom_name, None, custom)
        return None if encoder is None else SideEncoder(name, encoder, None)

    x = (given('encoder', settings.get('encoder'), 'custom_encoder', settings.get('custom_encoder'))
         or SideEncoder('encoder', default_of('encoder'), None))
    y = given('encoder_y', settings.get('encoder_y'), 'custom_encoder_y', settings.get('custom_encoder_y'))
    return {'x': x, 'y': y or x}


# The settings that ask for a second encoder, one for Y beside the encoder of X: the encoder of Y and its sizes.
SECOND_ENCODER_SETTINGS = ('encoder_y', 'custom_encoder_y', 'hidden_dim_y', 'n_layers_y', 'embedding_dim_y')


def second_encoder_settings(settings: Dict[str, Any]) -> List[str]:
    """The settings of :data:`SECOND_ENCODER_SETTINGS` that ``settings`` set, in the order of that list. A setting is
    unset where its value is None. One encoder for both sides (``use_shared_encoder``) cannot serve a call that sets
    one of them."""
    return [name for name in SECOND_ENCODER_SETTINGS if settings.get(name) is not None]


def library_encoders(settings: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    """The encoder of the library that embeds each side of the critic of ``settings``, as ``{side: (setting,
    encoder)}`` for the sides ``'x'`` and ``'y'``. ``setting`` is the setting that names the encoder of the side.
    Y follows X unless it has an encoder of its own (:func:`side_encoders`).

    A side that a class of the caller embeds (``custom_encoder``, ``custom_encoder_y``) is left out. So are both
    sides under a critic that the recipe of the caller builds (``custom_critic``) and under a critic of the library
    that embeds no side, such as ``'concat'``. The checks of the rows that an encoder reads ask here, so that no
    call stops because of an encoder that it does not build.
    """
    if settings.get('custom_critic') is not None or not embeds_each_side(setting(settings, 'critic')):
        return {}
    return {side: (own.setting, own.name) for side, own in side_encoders(settings).items() if own.custom is None}


def decoded_sides(settings: Dict[str, Any]) -> Dict[str, SideEncoder]:
    """The sides that a decoder rebuilds under ``use_decoder=True``, each with the encoder that its decoder follows.
    That is the encoder that ``settings`` name for the side (:func:`side_encoders`), whatever builds the critic. A
    critic that the recipe of the caller builds has decoders as well, although the library builds none of its
    encoders. A critic of the library that embeds no side has none."""
    if not setting(settings, 'use_decoder') or (settings.get('custom_critic') is None
                                                and not embeds_each_side(setting(settings, 'critic'))):
        return {}
    return side_encoders(settings)


def read_by_decoders(settings: Dict[str, Any]) -> set:
    """The settings of the encoders that the decoders read as well (:func:`decoded_sides`), and none without
    decoders."""
    sides = decoded_sides(settings).values()
    if not sides:
        return set()
    return {'hidden_dim', 'hidden_dim_y', 'n_layers', 'n_layers_y', *(own.setting for own in sides),
            *(name for own in sides for name in decoder_class(own.name).reads)}


def image_decoders(settings: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    """The sides that a decoder of images rebuilds (:func:`decoded_sides`), in the form of :func:`library_encoders`."""
    return {side: (own.setting, own.name) for side, own in decoded_sides(settings).items()
            if decoder_class(own.name).rebuilds_images}


def _window_of(settings: Dict[str, Any], side: str):
    """The length of the window of ``side``, its flattened size over its number of channels (a pair of them for a
    paired input), or None without the two sizes."""
    flat, channels = settings.get(f'input_dim_{side}'), settings.get(f'n_channels_{side}')
    if flat is None or channels is None:
        return None
    return tuple(f // c for f, c in zip(flat, channels)) if isinstance(channels, tuple) else flat // channels


def _first_layer_weights(encoder: nn.Module) -> int:
    """The number of weights, without biases, of the first layer of ``encoder``, read from the module. The first layer
    is the first one with a matrix of weights, in the order in which the encoder defines its layers. The first layer
    of a recurrent network has the weights of its input and of its state in every direction. The encoder of a pair
    (:class:`BranchedEncoder`) has a first layer in each branch. A network of torchvision starts with its channel
    adapter where it has one. The count is 0 for a frozen layer, because it does not train, and for a layer whose
    size is not known before its first rows."""
    if isinstance(encoder, BranchedEncoder):
        return sum(_first_layer_weights(branch) for branch in encoder.branches)
    if isinstance(encoder, TorchvisionEncoder):
        encoder = encoder.first_layer
    for module in encoder.modules():
        for _, weight in module.named_parameters(recurse=False):
            if isinstance(weight, nn.parameter.UninitializedParameter):
                return 0
            if weight.dim() < 2:
                continue
            layer = [weight]
            if isinstance(module, nn.RNNBase):
                layer = [p for name, p in module.named_parameters(recurse=False)
                         if name.startswith('weight_') and '_l0' in name]
            return sum(p.numel() for p in layer if p.requires_grad)
    return 0


def _note_first_layer(encoder: nn.Module, spec: Dict[str, Any], side: str, window, threshold: int) -> None:
    """Note at the info level a first layer of the encoder of ``side`` ('x' or 'y') with more weights than
    ``threshold`` (``warn_first_layer_parameters_above``), and say what makes that layer smaller. ``spec`` has the
    settings of the side and ``window`` is the length of its window (:func:`_window_of`)."""
    count = _first_layer_weights(encoder)
    if count <= threshold:
        return
    cls = type(encoder.branches[0] if isinstance(encoder, BranchedEncoder) else encoder)
    if spec['custom_cls']:
        advice = f"The class of Model({spec['setting']}=...) sets the size of that layer."
    else:
        ways = []
        windows = window if isinstance(window, tuple) else (window,)
        if cls.input_style == 'flattened' and any(w is not None and w > 1 for w in windows):
            ways.append("a shorter window_size")
        if cls is not TorchvisionEncoder:
            no_hidden = cls is MLP and not hidden_widths(spec['hidden_dim'], spec['n_layers'])
            name = 'embedding_dim' if no_hidden else 'hidden_dim'
            ways.append(f"a smaller Model({name}{'_y' if spec['own'][name] else ''}=...)")
            if 'kernel_size' in cls.settings:
                ways.append("a smaller Model(kernel_size=...)")
        ways.append("another encoder")
        text = listed_as(ways, 'or')
        advice = f"{text[0].upper()}{text[1:]} avoids that."
    logger.info(
        f"The first layer of the encoder of {side.upper()} has {count:,} weights, more than "
        f"Model(warn_first_layer_parameters_above={threshold}). It may overfit a small dataset. {advice}"
    )


def build_critic(critic: str, settings: Dict[str, Any], load_weights: bool = True) -> BaseCritic:
    """Builds and returns a critic model based on the provided parameters.

    A setting missing from `settings` takes the schema's default
    (`defaults.setting`), and only the keys in `ARCHITECTURE_KEYS` are read.

    For ``critic='hybrid'``, the decision head MLP that scores the
    concatenated embeddings can be configured independently of the embedding
    networks via two optional keys in ``settings``:

    - ``hidden_dim_head`` (int or None): hidden width of the decision head.
      Defaults to ``None``, which resolves to ``min(64, hidden_dim)``.
    - ``n_layers_head`` (int or None): number of hidden layers in the decision
      head.  Defaults to ``None``, which resolves to ``max(1, n_layers - 1)``.

    These parameters have no effect for ``critic`` values other than
    ``'hybrid'``.

    A critic that the library builds then starts its scores at zero
    (``Model(use_zero_start=True)``, :meth:`BaseCritic.start_at_zero`). A
    custom critic is the caller's recipe and starts as it builds itself.

    Without ``load_weights`` a network of torchvision loads no pretrained weights
    (:class:`~neural_mi.models.embeddings.TorchvisionEncoder`), because the caller loads every weight of the critic.
    """
    # Only the architecture keys reach the build, so a network saved with them
    # rebuilds as it was trained. A setting absent from them takes its schema
    # default.
    settings = {k: settings[k] for k in ARCHITECTURE_KEYS if k in settings}
    if settings.get('custom_critic') is not None:
        # The caller's recipe builds the whole critic, in each task anew.
        return _custom_critic(settings['custom_critic'], settings)
    built = _library_critic(critic, settings, load_weights)
    if setting(settings, 'use_zero_start'):
        built.start_at_zero()
    return built


def _library_critic(critic: str, settings: Dict[str, Any], load_weights: bool) -> BaseCritic:
    """The critic of ``critic`` that the library builds from ``settings``, the architecture keys
    only (:func:`build_critic`)."""
    use_variational = setting(settings, 'use_variational')
    max_rows_at_once = setting(settings, 'max_rows_at_once')

    # The Model settings every network of the critic can read, resolved once.
    values = {name: setting(settings, name) for name in MODEL_SETTINGS}
    values['norm_layer'] = norm_layer_of(settings)
    # Every MLP the critic builds around its encoders (the hybrid critic's
    # head, the concat critic's network, the head of a difference term's
    # branched encoder) reads the call's MLP settings.
    head_settings = {**{name: values[name] for name in MLP.head_settings}, 'use_linear_path': False}
    critic_kwargs = {
        'max_rows_at_once': max_rows_at_once,
        'use_variational': use_variational,
    }
    if CRITICS[critic] is ConcatCritic:
        # The concat critic scores the flattened pair with one MLP and builds no
        # encoder, so it reads none of the encoder settings, which the settings
        # warning names before any work. Its input is the flattened sizes. A
        # pair X (the joint term of a difference) enters flattened part by part.
        _flat_x = settings['input_dim_x']
        concat_input_dim = (sum(_flat_x) if isinstance(_flat_x, tuple) else _flat_x) + settings['input_dim_y']
        concat_net = MLP(input_dim=concat_input_dim, hidden_dim=setting(settings, 'hidden_dim'),
                         embedding_dim=1, n_layers=setting(settings, 'n_layers'), **head_settings)
        if not hidden_widths(setting(settings, 'hidden_dim'), setting(settings, 'n_layers')):
            warnings.warn(
                "The network of Model(critic='concat') has no hidden layer. Its score of a pair is a number from X "
                "plus a number from Y, so it cannot tell the samples that occurred together from other pairs. An "
                "estimate of 0 then says nothing about the data. Model(n_layers=...) of 1 or more, or a width in "
                "Model(hidden_dim=...), gives the network a hidden layer.", UserWarning,
                stacklevel=user_stacklevel())
        if use_variational:
            # The concat network's one output is the score of a pair, so the
            # variational layer makes each score a Gaussian draw and its KL term
            # regularises the scores. There is no per-variable embedding here
            # for it to compress.
            concat_net = VariationalWrapper(concat_net, 1, use_bias=values['use_bias'])
        # Each side scaled before the pair is formed, part by part for a pair X (_scaled_input).
        modes_x, mode_y = _scaling_modes(settings, len(_flat_x) if isinstance(_flat_x, tuple) else 1)
        scaling = ((_scaled_input(nn.Identity(), settings, 'x', modes_x, values['use_bias'], always=True),
                    _scaled_input(nn.Identity(), settings, 'y', (mode_y,), values['use_bias'], always=True))
                   if any(modes_x) or mode_y else None)
        return ConcatCritic(network=concat_net, scaling=scaling, **critic_kwargs)

    # X sets the architecture and Y follows it unless given its own, the same
    # "unset means same as X" convention that a signal Y without settings follows. Naming
    # a built-in for Y drops X's custom class on that side, since the two
    # settings are alternatives and the explicit one wins.
    encoders = side_encoders(settings)
    # A Y side with an encoder of its own has switches of its own, off unless set. Otherwise Y takes the
    # switches of X.
    _own_y = encoders['y'].of_y
    spec_x = {
        'setting': encoders['x'].setting,
        'encoder': encoders['x'].name,
        'custom_cls': encoders['x'].custom,
        'own': {'hidden_dim': False, 'embedding_dim': False},
        'hidden_dim': setting(settings, 'hidden_dim'),
        'n_layers': setting(settings, 'n_layers'),
        'embedding_dim': setting(settings, 'embedding_dim'),
        'use_pretrained_weights': bool(setting(settings, 'use_pretrained_weights')),
        'freeze_encoder': bool(setting(settings, 'freeze_encoder')),
    }
    spec_y = {
        'setting': encoders['y'].setting,
        'encoder': encoders['y'].name,
        'custom_cls': encoders['y'].custom,
        'own': {name: settings.get(f'{name}_y') is not None for name in ('hidden_dim', 'embedding_dim')},
        'hidden_dim': setting_of_y(settings, 'hidden_dim'),
        'n_layers': setting_of_y(settings, 'n_layers'),
        'embedding_dim': settings.get('embedding_dim_y') or spec_x['embedding_dim'],
        'use_pretrained_weights': (bool(settings.get('use_pretrained_weights_y')) if _own_y
                                   else spec_x['use_pretrained_weights']),
        'freeze_encoder': bool(settings.get('freeze_encoder_y')) if _own_y else spec_x['freeze_encoder'],
    }
    _given_y = second_encoder_settings(settings)

    use_shared_encoder = setting(settings, 'use_shared_encoder')
    if _given_y:
        if use_shared_encoder:
            raise ValueError(
                f"Model({_given_y[0]}=...) was set with Model(use_shared_encoder=True). One encoder "
                f"cannot also be a second, different one. Set "
                f"Model(use_shared_encoder=False) to give the two sides their own encoders."
            )
    if (settings.get('embedding_dim_y') is not None
            and spec_y['embedding_dim'] != spec_x['embedding_dim']
            and CRITICS[critic] is SeparableCritic):
        raise ValueError(
            f"Model(embedding_dim_y={spec_y['embedding_dim']}) differs from "
            f"Model(embedding_dim={spec_x['embedding_dim']}). Model(critic='separable') "
            f"scores a pair by the dot product of the two embeddings and needs "
            f"one width. Model(critic='hybrid') concatenates them and accepts "
            f"different widths."
        )

    def _resolve_side(spec, side):
        """The class, the ``input_dim`` it expects, and its kwargs, for one side.

        A built-in class gets its sizes and the Model settings it declares (``settings``). A custom class gets the
        sizes that its ``__init__`` can receive, every other Model setting that it names, and ``use_bias`` also
        through ``**kwargs``.
        """
        if spec['custom_cls']:
            Encoder = spec['custom_cls']
        else:
            Encoder = encoder_class(spec['encoder'])
            if Encoder is None:
                raise unknown_encoder(spec['encoder'], spec['setting'])
        # A list of widths sets the depth, so an empty list asks for no hidden layer, as n_layers=0 does.
        empty = no_widths(spec['hidden_dim'])
        if empty:
            own = side == 'y' and settings.get('hidden_dim_y') is not None
            asked = f"Model({'hidden_dim_y' if own else 'hidden_dim'}=[])"
        else:
            own = side == 'y' and settings.get('n_layers_y') is not None
            asked = f"Model({'n_layers_y' if own else 'n_layers'}=0)"
        # An encoder that takes one width refuses every list below.
        if (not spec['custom_cls'] and Encoder is not MLP
                and not hidden_widths(spec['hidden_dim'], spec['n_layers'])
                and not (empty and (Encoder in _TAKES_NO_WIDTH or not Encoder.hidden_dim_list))):
            raise ValueError(
                f"{asked} builds a linear encoder. Only the MLP can be linear, so "
                f"Model({spec['setting']}={spec['encoder']!r}) needs at least one layer."
            )
        if (not spec['custom_cls'] and Encoder.hidden_dim_list is False
                and isinstance(spec['hidden_dim'], list)):
            widths = 'hidden_dim_y' if side == 'y' and settings.get('hidden_dim_y') is not None else 'hidden_dim'
            raise ValueError(
                f"Model({spec['setting']}={spec['encoder']!r}) takes one "
                f"hidden width. Model({widths}=...) is the list {spec['hidden_dim']}. Pass an int. Only "
                f"{_width_list_names()} take a list."
            )
        # A transformer checks its width against its heads when it is built, under the name `hidden_dim`. The width
        # that a setting of Y gives is checked here under the name of that setting.
        if not spec['custom_cls'] and Encoder is ENCODERS['transformer'] and spec['own']['hidden_dim']:
            check_heads(spec['hidden_dim'], values['n_heads'], 'hidden_dim_y')
        model_kwargs = {
            'hidden_dim': spec['hidden_dim'],
            'embedding_dim': spec['embedding_dim'],
            'n_layers': spec['n_layers'],
        }
        if spec['custom_cls']:
            model_kwargs = {name: value for name, value in model_kwargs.items() if accepts_kwarg(Encoder, name)}
            model_kwargs.update({name: values[name] for name in MODEL_SETTINGS
                                 if names(Encoder, name)})
            if accepts_kwarg(Encoder, 'use_bias'):
                model_kwargs['use_bias'] = values['use_bias']
        else:
            model_kwargs.update({name: values[name] for name in Encoder.settings})
        # Each side loads weights by its own switch, and a network of torchvision is built by its name.
        if 'use_pretrained_weights' in model_kwargs:
            model_kwargs['use_pretrained_weights'] = spec['use_pretrained_weights']
        if Encoder is TorchvisionEncoder and not spec['custom_cls']:
            model_kwargs.update(network=spec['encoder'], load_weights=load_weights)
        # A class's own `input_style` (see BaseEncoder) decides the input_dim
        # convention it's built with -- 'channels' (raw channel count, the
        # window/sequence axis handled internally by the class) or 'flattened'
        # (n_channels * window_size, the default for any class that doesn't
        # declare otherwise, including a third-party custom class that never
        # sets it). Read per side, since the two sides can be different classes.
        if getattr(Encoder, 'input_style', 'flattened') == 'channels':
            input_dim = settings[f'n_channels_{side}']
        else:
            input_dim = settings[f'input_dim_{side}']
        return Encoder, input_dim, model_kwargs

    Model_x, input_dim_x, model_kwargs = _resolve_side(spec_x, 'x')
    Model_y, input_dim_y, model_kwargs_y = _resolve_side(spec_y, 'y')
    hidden_dim, n_layers = spec_x['hidden_dim'], spec_x['n_layers']
    # An empty list of widths is an unusual way to ask for the linear encoder, so the call says how it
    # was read. A custom class reads the list as it likes.
    _linear_by_list = {}
    for _side, _spec, _cls in (('X', spec_x, Model_x), ('Y', spec_y, Model_y)):
        if no_widths(_spec['hidden_dim']) and _cls in _TAKES_NO_WIDTH:
            _own_y = _side == 'Y' and settings.get('hidden_dim_y') is not None
            _part = "encoder" if _cls is MLP else "MLP head of the encoder"
            _linear_by_list.setdefault('hidden_dim_y' if _own_y else 'hidden_dim', []).append(
                (f"the {_part} of {_side}", _cls is MLP))
    for _name, _parts in _linear_by_list.items():
        _who, _mlps = zip(*_parts)
        _depth = 'n_layers_y' if _name == 'hidden_dim_y' else 'n_layers'
        # Only the MLP can be linear by its depth.
        _same = f", as {_depth}=0 builds it" if all(_mlps) else ""
        logger.info(
            f"{_name}=[] contains no width, so {listed_as(_who)} {'has' if len(_who) == 1 else 'have'} no hidden "
            f"layer. {'It' if len(_who) == 1 else 'Each'} is one linear layer{_same}."
        )
    # A term of a difference quantity: its X encoder reads each part of X on a
    # branch of its own, under one head (BranchedEncoder).
    difference_term = settings.get('difference_term', False)
    if use_shared_encoder and difference_term:
        raise ValueError(
            "Model(use_shared_encoder=True) cannot serve a term of a difference quantity. The encoder of X in such "
            "a term reads the conditioning set and the rest of X on branches of their own under one head. That "
            "encoder cannot also be the encoder of Y. Set Model(use_shared_encoder=False)."
        )

    # An encoder that reads every position of its window is built for one length of the window.
    one_length = names(Model_x, 'window_size') and model_kwargs.get('pooling_method') == 'flatten'
    if use_shared_encoder and (input_dim_x != input_dim_y or
                               (one_length and settings['input_dim_x'] != settings['input_dim_y'])):
        def rows(side):
            channels, values = settings[f'n_channels_{side}'], settings[f'input_dim_{side}']
            text = f"{channels} channel{'' if channels == 1 else 's'}"
            if values != channels:
                text += f" ({values} values in a row)"
            return f"{side.upper()} has {text}"
        raise ValueError(
            f"Model(use_shared_encoder=True) reads X and Y with one encoder, so they need the same input size. "
            f"{rows('x')} and {rows('y')}. Set Model(use_shared_encoder=False)"
            + ("." if input_dim_x != input_dim_y else
               ", or Model(pooling_method='mean') to average over a window of any length.")
        )

    bias = values['use_bias']

    for Model_, spec in ((Model_x, spec_x), (Model_y, spec_y)):
        preserves = getattr(Model_, 'zero_preserving', True)
        # A sigmoid gives 0.5 for a unit whose input is 0.
        sigmoid = (values['activation'] == 'sigmoid' and not spec['custom_cls']
                   and Model_.reads('activation', len(hidden_widths(spec['hidden_dim'], spec['n_layers']))))
        if not bias and (sigmoid or not preserves):
            what = (f"the custom encoder {Model_.__name__}" if spec['custom_cls']
                    else f"Model({spec['setting']}={spec['encoder']!r})")
            term = ("a positional encoding or the biases inside a network of torchvision" if not preserves
                    else "Model(activation='sigmoid') is 0.5 at an input of 0")
            warnings.warn(
                f"Model(use_bias=False) was set, but {what} adds a term that does not depend on the input ({term}). "
                f"An all-zero input therefore does not embed to zero. The bias terms that the encoder owns are still "
                f"removed.",
                UserWarning, stacklevel=user_stacklevel(),
            )
            break

    # A custom embedding class following the minimal BaseEncoder contract
    # (input_dim, hidden_dim, embedding_dim, n_layers) must still build, so an
    # explicit bias request that such a class cannot receive is reported rather
    # than forced on it. One class for both sides is reported once.
    for Model_, kwargs in {Model_x: model_kwargs, Model_y: model_kwargs_y}.items():
        if 'use_bias' not in kwargs and not bias:
            # Only reachable when bias was actually turned off AND the class cannot
            # receive it. Gating this on any other capability would report a bias
            # problem the class does not have.
            warnings.warn(
                f"Model(use_bias=False) applies to the embedding layers. "
                f"{Model_.__name__}.__init__ takes no `use_bias` argument, so its layers keep their bias "
                f"terms. Add `use_bias=True` to the signature and pass it to the layers to support this.",
                UserWarning, stacklevel=user_stacklevel(),
            )

    # A class that names window_size gets the window length, the flattened size
    # over the channel count (a pair of them for a paired input), so it need
    # not average over the window to stay independent of its length.
    for Model_, kwargs, side in ((Model_x, model_kwargs, 'x'), (Model_y, model_kwargs_y, 'y')):
        window = _window_of(settings, side)
        if names(Model_, 'window_size') and window is not None:
            kwargs['window_size'] = window

    # DeepSets masks padded slots, so it needs the sentinel the processor used.
    # Only an encoder that names it gets it: one that takes **kwargs ignores
    # it, and its input is scaled as its stream asks (_scaled_input). Taken per
    # side, since X and Y can be processed differently.
    for Model_, kwargs, side in ((Model_x, model_kwargs, 'x'), (Model_y, model_kwargs_y, 'y')):
        if names(Model_, 'padding_value'):
            kwargs['padding_value'] = _side_padding(settings, side)

    for spec, kwargs in ((spec_x, model_kwargs), (spec_y, model_kwargs_y)):
        if spec['custom_cls']:
            # A term of a difference passes the sizes to the branches of the class (BranchedEncoder).
            _check_custom_encoder(spec['setting'], spec['custom_cls'], kwargs)

    def _frozen(net: nn.Module, spec: Dict[str, Any]) -> nn.Module:
        """``net`` kept fixed under a head that trains (FrozenEncoder) when its side asks for it
        (Model(freeze_encoder=True))."""
        if not spec['freeze_encoder']:
            return net
        return FrozenEncoder(net, spec['embedding_dim'], spec['hidden_dim'], spec['n_layers'], **head_settings)

    encoder_x = (BranchedEncoder(input_dim_x, spec_x['embedding_dim'], Model_x, model_kwargs, head=head_settings)
                 if difference_term else Model_x(input_dim_x, **model_kwargs))
    net_x_base = _frozen(encoder_x, spec_x)
    # A shared encoder is one network, frozen once with X's switch.
    encoder_y = None if use_shared_encoder else Model_y(input_dim_y, **model_kwargs_y)
    net_y_base = net_x_base if use_shared_encoder else _frozen(encoder_y, spec_y)

    # Every embedding that an encoder of the caller returns is checked. An MLP head over it, the one of a frozen encoder
    # or of the branches, takes embedding_dim values a row, and so do the variational layers and the hybrid critic. The
    # dot product of the separable critic takes two embeddings of any one size.
    own = [(encoder, spec, isinstance(encoder, BranchedEncoder)
            or (spec['freeze_encoder'] and not hasattr(encoder, 'frozen_part')))
           for encoder, spec in ((encoder_x, spec_x), (encoder_y, spec_y))
           if encoder is not None and spec['custom_cls']]
    any_size = (CRITICS[critic] is SeparableCritic and not use_variational and spec_x['custom_cls']
                and spec_y['custom_cls'] and not any(head for _, _, head in own))
    for encoder, spec, head in own:
        check = functools.partial(_check_embedding, f"Model({spec['setting']}={as_written(spec['custom_cls'])})",
                                  width=None if any_size else spec['embedding_dim'],
                                  with_kl=not (use_variational or head), flattened=head)
        for net in (encoder.branches if isinstance(encoder, BranchedEncoder) else (encoder,)):
            net.register_forward_hook(check)

    # Model(use_input_scaling=True): each input reaches its encoder with its units
    # and offset removed, as the stream behind it asks (data.processors.SCALING_OF_KIND),
    # by statistics the trainer sets from the training rows
    # (models.critics.fit_input_scaling). They are buffers of the network, saved
    # and applied with it. The encoder's own needs come on top (_scaled_input):
    # one without biases is not centred, and one that reads a padding value
    # keeps it. Each side of a shared encoder has scalers of its own around the
    # one encoder, so the two sides never share statistics.
    _dim_x = settings['input_dim_x']
    modes_x, mode_y = _scaling_modes(settings, len(_dim_x) if isinstance(_dim_x, tuple) else 1)
    scaled_x = _scaled_input(net_x_base, settings, 'x', modes_x, bias,
                             masks_padding='padding_value' in model_kwargs)
    scaled_y = _scaled_input(net_y_base, settings, 'y', (mode_y,), bias,
                             masks_padding='padding_value' in model_kwargs_y)

    # Optionally wrap with VariationalWrapper, works for every encoder type. A
    # shared encoder shares its variational heads as well.
    if use_variational:
        net_x = VariationalWrapper(scaled_x, spec_x['embedding_dim'], use_bias=bias)
        net_y = (net_x if use_shared_encoder and scaled_y is scaled_x
                 else VariationalWrapper.sharing(net_x, scaled_y) if use_shared_encoder
                 else VariationalWrapper(scaled_y, spec_y['embedding_dim'], use_bias=bias))
    else:
        net_x, net_y = scaled_x, scaled_y

    # A large first layer is a common cause of overfitting in neuroscience data, where windows are long and samples
    # are few. A shared encoder is noted once, as the encoder of X.
    threshold = setting(settings, 'warn_first_layer_parameters_above')
    for net, spec, side in ((encoder_x, spec_x, 'x'), (encoder_y, spec_y, 'y')):
        if net is not None:
            _note_first_layer(net, spec, side, _window_of(settings, side), threshold)
    # An empty list has no last width, and the head of the hybrid critic takes its default width from the default of
    # hidden_dim.
    _widths = hidden_dim if isinstance(hidden_dim, list) else [hidden_dim]
    _last_hidden = _widths[-1] if _widths else default_of('hidden_dim')

    # --- Critic Assembly ---
    if CRITICS[critic] is SeparableCritic:
        return SeparableCritic(encoder=net_x, encoder_y=net_y, **critic_kwargs)
    elif CRITICS[critic] is HybridCritic:
        # Hybrid concatenates the two embeddings before scoring, so the head's
        # input is their combined width and the two may differ.
        decision_head_input_dim = spec_x['embedding_dim'] + spec_y['embedding_dim']
        # The head needs a hidden layer, so its entry refuses an empty list, as a call does before any work.
        check_value(setting_place('hidden_dim_head'), BASE_PARAMS_SCHEMA['hidden_dim_head'],
                    settings.get('hidden_dim_head'))
        _head_hidden_dim = settings.get('hidden_dim_head') or min(64, _last_hidden)
        _head_n_layers = settings.get('n_layers_head') or max(1, n_layers - 1)
        decision_head = MLP(input_dim=decision_head_input_dim, hidden_dim=_head_hidden_dim, embedding_dim=1,
                            n_layers=_head_n_layers, **head_settings)
        return HybridCritic(encoder=net_x, encoder_y=net_y, decision_head=decision_head, **critic_kwargs)
