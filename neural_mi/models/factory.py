"""The critic factory: the network that the settings of a call name.

`build_critic` builds the critic of a call from its settings. It is a library critic of encoders that
`ENCODERS` or torchvision names, or a custom critic from a recipe of the user. `ARCHITECTURE_KEYS` lists every setting
that the build reads, so that a saved network is rebuilt as it was trained.
"""
import inspect
import warnings
from typing import Any, Dict, Optional, Tuple

import torch.nn as nn

from neural_mi.defaults import (BASE_PARAMS_SCHEMA, NO_NORM_LAYER, default_of, norm_layer_of, processor_setting, setting,
                                setting_of_y)
from neural_mi.messages import logger, user_stacklevel
from neural_mi.places import check_value, listed_as, setting_place
from neural_mi.models.critics import (CRITICS, BaseCritic, ConcatCritic, HybridCritic, SeparableCritic,
                                      embeds_each_side)
from neural_mi.models.decoders import OUTPUT_ACTIVATIONS
from neural_mi.models.embeddings import (ACTIVATIONS, ENCODERS, MLP, NORM_LAYERS, POOLING_METHODS, BranchedEncoder,
                                         FrozenEncoder, InputScaling, TorchvisionEncoder, VariationalWrapper,
                                         encoder_class, unknown_encoder)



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
    """Whether the built-in encoder `name` takes a list in `hidden_dim`, one width for each hidden layer."""
    return getattr(ENCODERS.get(str(name)), 'hidden_dim_list', None) is True


def _width_list_names() -> str:
    """The built-in encoders that take a list in `hidden_dim`, as a message names them."""
    names = [f"'{name}'" for name, cls in ENCODERS.items() if cls.hidden_dim_list is True]
    return ', '.join(names[:-1]) + f" and {names[-1]}"


# Every setting build_critic reads, and so the list a saved network carries for
# extract_embeddings to rebuild it as it was trained (models.io.save_network).
# build_critic sees nothing else, so the two cannot drift apart.
ARCHITECTURE_KEYS = (
    'critic', 'encoder', 'embedding_dim', 'hidden_dim', 'n_layers',
    'encoder_y', 'embedding_dim_y', 'hidden_dim_y', 'n_layers_y',
    'custom_critic', 'custom_encoder', 'custom_encoder_y', 'hidden_dim_head', 'n_layers_head',
    'use_variational', 'use_shared_encoder', 'max_rows_at_once',
    'input_dim_x', 'input_dim_y', 'n_channels_x', 'n_channels_y',
    'difference_term', '_padding_values', 'use_input_scaling',
    'freeze_encoder', 'use_pretrained_weights_y', 'freeze_encoder_y',
    'input_scaling_x', 'input_scaling_y', 'warn_first_layer_parameters_above', 'use_zero_start',
) + MODEL_SETTINGS


# What a custom critic recipe can take, by name: the input sizes the task
# computed, and the architecture settings.
CRITIC_SIZES = ('input_dim_x', 'input_dim_y', 'n_channels_x', 'n_channels_y', 'window_size_x', 'window_size_y')
CRITIC_SETTINGS = ('embedding_dim', 'hidden_dim', 'n_layers', 'use_input_scaling') + MODEL_SETTINGS

# The words that a setting of nmi.Model takes, from the registries of the models. A call checks the settings of its
# model with them (validation.ALLOWED_VALUES), and so does extract_embeddings (check_model_settings).
MODEL_CHOICES = {
    'critic': list(CRITICS),
    'norm_layer': [None, *NO_NORM_LAYER, *NORM_LAYERS],
    'activation': [None, *ACTIVATIONS],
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


def critic_recipe_takes(recipe) -> Optional[set]:
    """The names a critic recipe takes among ``CRITIC_SIZES`` and ``CRITIC_SETTINGS``, or None when it takes
    them all (``**kwargs``)."""
    try:
        parameters = inspect.signature(recipe).parameters
    except (TypeError, ValueError):
        return set()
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


def _side_padding(settings: Dict[str, Any], side: str) -> float:
    """The value that pads the spike times of ``side`` ('x' or 'y'): as the call read it from the record of that
    side (``_padding_values``), or the default of a spike record."""
    given = (settings.get('_padding_values') or {}).get(side)
    return given if given is not None else processor_setting('spike', {}, 'padding_value')


def _scaled_input(net: nn.Module, settings: Dict[str, Any], side: str, modes, centre: bool,
                  reads_padding: Optional[float] = None, always: bool = False) -> nn.Module:
    """``net`` behind :class:`InputScaling` for the input of ``side`` ('x' or 'y') under ``modes``
    (:func:`_scaling_modes`), or ``net`` itself when no part is scaled and not ``always``. ``centre`` is
    False for an encoder without biases. An encoder that reads a padding value (``reads_padding``, the
    ``padding_value`` DeepSets masks by) reads spike times, so each part it scales is scaled as spike times
    and keeps that value."""
    if not any(modes) and not always:
        return net
    empty = _side_padding(settings, side)
    if reads_padding is not None:
        modes, empty = tuple('times' if mode else None for mode in modes), reads_padding
    return InputScaling(net, settings[f'n_channels_{side}'], modes, centre=centre, empty=empty)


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

    def window(side):
        flat, channels = params.get(f'input_dim_{side}'), params.get(f'n_channels_{side}')
        if flat is None or channels is None:
            return None
        return tuple(f // c for f, c in zip(flat, channels)) if isinstance(channels, tuple) else flat // channels

    available = {**{key: params.get(key) for key in CRITIC_SIZES[:4]},
                 'window_size_x': window('x'), 'window_size_y': window('y'),
                 **{name: setting(params, name) for name in CRITIC_SETTINGS}}
    available['norm_layer'] = norm_layer_of(params)
    takes = critic_recipe_takes(recipe)
    kwargs = available if takes is None else {name: available[name] for name in takes}
    required = [name for name, p in inspect.signature(recipe).parameters.items()
                if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                and name not in kwargs]
    if required:
        raise TypeError(
            f"Model(custom_critic={getattr(recipe, '__name__', recipe)}) requires "
            f"{listed_as([repr(name) for name in required])}, but the library does not pass "
            f"{'it' if len(required) == 1 else 'them'}. The recipe can name any of "
            f"{', '.join(CRITIC_SIZES + CRITIC_SETTINGS)}."
        )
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
    return critic


def names(cls, key: str) -> bool:
    """Whether ``cls.__init__`` names ``key`` as a parameter of its own."""
    try:
        return key in inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return False


def library_encoders(settings: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    """The encoder of the library that embeds each side of the critic of ``settings``, as ``{side: (setting,
    encoder)}`` for the sides ``'x'`` and ``'y'``. ``setting`` is the setting that names the encoder of the side.
    Y follows X unless it has an encoder of its own, as :func:`build_critic` builds the two sides.

    A side that a class of the caller embeds (``custom_encoder``, ``custom_encoder_y``) is left out. So are both
    sides under a critic that the recipe of the caller builds (``custom_critic``) and under a critic of the library
    that embeds no side, such as ``'concat'``. The checks of the rows that an encoder reads ask here, so that no
    call stops because of an encoder that it does not build.
    """
    if settings.get('custom_critic') is not None or not embeds_each_side(setting(settings, 'critic')):
        return {}
    sides = {}
    if settings.get('custom_encoder') is None:
        sides['x'] = ('encoder', setting(settings, 'encoder'))
    own = settings.get('encoder_y')
    if settings.get('custom_encoder_y') is None and (own is not None or settings.get('custom_encoder') is None):
        sides['y'] = ('encoder_y', own) if own is not None else ('encoder', setting(settings, 'encoder'))
    return sides


def build_critic(critic: str, settings: Dict[str, Any],
                 custom_encoder: Optional[type] = None) -> BaseCritic:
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

    A critic that the library builds then starts with every score at exactly
    zero (``Model(use_zero_start=True)``, :meth:`BaseCritic.start_at_zero`). A
    custom critic is the caller's recipe and starts as it builds itself.
    """
    # Only the architecture keys reach the build, so a network saved with them
    # rebuilds as it was trained. A setting absent from them takes its schema
    # default.
    settings = {k: settings[k] for k in ARCHITECTURE_KEYS if k in settings}
    if settings.get('custom_critic') is not None:
        # The caller's recipe builds the whole critic, in each task anew.
        return _custom_critic(settings['custom_critic'], settings)
    built = _library_critic(critic, settings, custom_encoder)
    if setting(settings, 'use_zero_start'):
        built.start_at_zero()
    return built


def _library_critic(critic: str, settings: Dict[str, Any],
                    custom_encoder: Optional[type] = None) -> BaseCritic:
    """The critic of ``critic`` that the library builds from ``settings``, the architecture keys
    only (:func:`build_critic`)."""
    use_variational = setting(settings, 'use_variational')
    max_rows_at_once = setting(settings, 'max_rows_at_once')
    # The class also travels in settings, so a caller that only has the
    # dict (models.io rebuilding a saved run) still gets it.
    custom_encoder = custom_encoder or settings.get('custom_encoder')

    # The Model settings every network of the critic can read, resolved once.
    # An explicit use_bias of None means unset, not off.
    _bias = setting(settings, 'use_bias')
    values = {name: setting(settings, name) for name in MODEL_SETTINGS}
    values['norm_layer'] = norm_layer_of(settings)
    values['use_bias'] = True if _bias is None else bool(_bias)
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
        if use_variational:
            # The concat network's one output is the score of a pair, so the
            # variational layer makes each score a Gaussian draw and its KL term
            # regularises the scores. There is no per-variable embedding here
            # for it to compress.
            concat_net = VariationalWrapper(concat_net, 1, bias=values['use_bias'])
        # Each side scaled before the pair is formed, part by part for a pair X (_scaled_input).
        modes_x, mode_y = _scaling_modes(settings, len(_flat_x) if isinstance(_flat_x, tuple) else 1)
        scaling = ((_scaled_input(nn.Identity(), settings, 'x', modes_x, values['use_bias'], always=True),
                    _scaled_input(nn.Identity(), settings, 'y', (mode_y,), values['use_bias'], always=True))
                   if any(modes_x) or mode_y else None)
        return ConcatCritic(embedding_net=concat_net, scaling=scaling, **critic_kwargs)

    # X sets the architecture and Y follows it unless given its own, the same
    # "unset means same as X" convention that a signal Y without settings follows. Naming
    # a built-in for Y drops X's custom class on that side, since the two
    # settings are alternatives and the explicit one wins.
    _y_model = settings.get('encoder_y')
    _y_custom = settings.get('custom_encoder_y')
    # A Y side with an encoder of its own has switches of its own, off unless set. Otherwise Y takes the
    # switches of X.
    _own_y = bool(_y_model or _y_custom)
    spec_x = {
        'encoder': setting(settings, 'encoder'),
        'custom_cls': custom_encoder,
        'hidden_dim': setting(settings, 'hidden_dim'),
        'n_layers': setting(settings, 'n_layers'),
        'embedding_dim': setting(settings, 'embedding_dim'),
        'use_pretrained_weights': bool(setting(settings, 'use_pretrained_weights')),
        'freeze_encoder': bool(setting(settings, 'freeze_encoder')),
    }
    spec_y = {
        'encoder': _y_model or spec_x['encoder'],
        'custom_cls': _y_custom or (None if _y_model else spec_x['custom_cls']),
        'hidden_dim': setting_of_y(settings, 'hidden_dim'),
        'n_layers': setting_of_y(settings, 'n_layers'),
        'embedding_dim': settings.get('embedding_dim_y') or spec_x['embedding_dim'],
        'use_pretrained_weights': (bool(settings.get('use_pretrained_weights_y')) if _own_y
                                   else spec_x['use_pretrained_weights']),
        'freeze_encoder': bool(settings.get('freeze_encoder_y')) if _own_y else spec_x['freeze_encoder'],
    }
    _Y_KEYS = ('encoder_y', 'custom_encoder_y', 'hidden_dim_y',
               'n_layers_y', 'embedding_dim_y')
    _given_y = [k for k in _Y_KEYS if settings.get(k) is not None]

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

        A built-in class gets the Model settings it declares (``settings``), a
        custom class every one its ``__init__`` names, and ``use_bias`` also
        through ``**kwargs``.
        """
        # A list of widths sets the depth, so an empty list asks for no hidden layer, as n_layers=0 does.
        empty = isinstance(spec['hidden_dim'], list) and not spec['hidden_dim']
        if empty:
            own = side == 'y' and settings.get('hidden_dim_y') is not None
            asked = f"Model({'hidden_dim_y' if own else 'hidden_dim'}=[])"
        else:
            own = side == 'y' and settings.get('n_layers_y') is not None
            asked = f"Model({'n_layers_y' if own else 'n_layers'}=0)"
        linear = empty or (spec['n_layers'] == 0 and not isinstance(spec['hidden_dim'], list))
        # An encoder that takes one width refuses every list below or in its constructor.
        if (linear and not spec['custom_cls'] and spec['encoder'] != 'mlp'
                and not (empty and not takes_width_list(spec['encoder']))):
            raise ValueError(
                f"{asked} builds a linear encoder. Only the MLP can be linear, so "
                f"Model({'encoder_y' if side == 'y' and _y_model else 'encoder'}="
                f"{spec['encoder']!r}) needs at least one layer."
            )
        if spec['custom_cls']:
            Encoder = spec['custom_cls']
        else:
            Encoder = encoder_class(spec['encoder'])
            if Encoder is None:
                raise unknown_encoder(spec['encoder'], 'encoder_y' if side == 'y' and _y_model else 'encoder')
        if (not spec['custom_cls'] and Encoder.hidden_dim_list is False
                and isinstance(spec['hidden_dim'], list)):
            widths = 'hidden_dim_y' if side == 'y' and settings.get('hidden_dim_y') is not None else 'hidden_dim'
            raise ValueError(
                f"Model({'encoder_y' if side == 'y' and _y_model else 'encoder'}={spec['encoder']!r}) takes one "
                f"hidden width. Model({widths}=...) is the list {spec['hidden_dim']}. Pass an int. Only "
                f"{_width_list_names()} take a list."
            )
        model_kwargs = {
            'hidden_dim': spec['hidden_dim'],
            'embedding_dim': spec['embedding_dim'],
            'n_layers': spec['n_layers'],
        }
        if spec['custom_cls']:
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
            model_kwargs['network'] = spec['encoder']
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
    for _side, _spec in (('X', spec_x), ('Y', spec_y)):
        if _spec['hidden_dim'] == [] and not _spec['custom_cls'] and _spec['encoder'] == 'mlp':
            _own_y = _side == 'Y' and settings.get('hidden_dim_y') is not None
            _linear_by_list.setdefault('hidden_dim_y' if _own_y else 'hidden_dim', []).append(_side)
    for _name, _sides in _linear_by_list.items():
        _depth = 'n_layers_y' if _name == 'hidden_dim_y' else 'n_layers'
        _who, _each = ((f"the encoder of {_sides[0]} has", "It is") if len(_sides) == 1
                       else ("the encoders of X and Y have", "Each is"))
        logger.info(
            f"{_name}=[] contains no width, so {_who} no hidden layer. {_each} one linear layer, as "
            f"{_depth}=0 builds it."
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

    bias = values['use_bias']

    for Model_, spec in ((Model_x, spec_x), (Model_y, spec_y)):
        if not bias and not getattr(Model_, 'zero_preserving', True):
            what = (f"the custom encoder {Model_.__name__}" if spec['custom_cls']
                    else f"Model(encoder={spec['encoder']!r})")
            warnings.warn(
                f"Model(use_bias=False) was set, but {what} adds a term that does not depend on the input (a "
                f"positional encoding or biases in pretrained weights). An all-zero input therefore does not "
                f"embed to zero. The bias terms that the encoder owns are still removed.",
                UserWarning, stacklevel=user_stacklevel(),
            )
            break

    # A custom embedding class following the minimal BaseEncoder contract
    # (input_dim, hidden_dim, embedding_dim, n_layers) must still build, so an
    # explicit bias request that such a class cannot receive is reported rather
    # than forced on it.
    for Model_, kwargs in ((Model_x, model_kwargs), (Model_y, model_kwargs_y)):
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
    # over the channel count (a pair of them for a compound input), so it need
    # not average over the window to stay independent of its length.
    for Model_, kwargs, side in ((Model_x, model_kwargs, 'x'), (Model_y, model_kwargs_y, 'y')):
        n_ch, flat = settings.get(f'n_channels_{side}'), settings.get(f'input_dim_{side}')
        if names(Model_, 'window_size') and n_ch is not None and flat is not None:
            kwargs['window_size'] = (tuple(f // c for f, c in zip(flat, n_ch)) if isinstance(n_ch, tuple)
                                     else flat // n_ch)

    # DeepSets masks padded slots, so it needs the sentinel the processor used.
    # Only an encoder that names it gets it: one that takes **kwargs ignores
    # it, and its input is scaled as its stream asks (_scaled_input). Taken per
    # side, since X and Y can be processed differently.
    for Model_, kwargs, side in ((Model_x, model_kwargs, 'x'), (Model_y, model_kwargs_y, 'y')):
        if names(Model_, 'padding_value'):
            kwargs['padding_value'] = _side_padding(settings, side)

    def _frozen(net: nn.Module, spec: Dict[str, Any]) -> nn.Module:
        """``net`` kept fixed under a head that trains (FrozenEncoder) when its side asks for it
        (Model(freeze_encoder=True))."""
        if not spec['freeze_encoder']:
            return net
        return FrozenEncoder(net, spec['embedding_dim'], spec['hidden_dim'], spec['n_layers'], **head_settings)

    net_x_base = _frozen(BranchedEncoder(input_dim_x, branch_cls=Model_x, head=head_settings, **model_kwargs)
                         if difference_term else Model_x(input_dim_x, **model_kwargs), spec_x)
    # A shared encoder is one network, frozen once with X's switch.
    net_y_base = net_x_base if use_shared_encoder else _frozen(Model_y(input_dim_y, **model_kwargs_y), spec_y)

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
                             reads_padding=model_kwargs.get('padding_value'))
    scaled_y = _scaled_input(net_y_base, settings, 'y', (mode_y,), bias,
                             reads_padding=model_kwargs_y.get('padding_value'))

    # Optionally wrap with VariationalWrapper, works for every encoder type. A
    # shared encoder shares its variational heads as well.
    if use_variational:
        net_x = VariationalWrapper(scaled_x, spec_x['embedding_dim'], bias=bias)
        net_y = (net_x if use_shared_encoder and scaled_y is scaled_x
                 else VariationalWrapper.sharing(net_x, scaled_y) if use_shared_encoder
                 else VariationalWrapper(scaled_y, spec_y['embedding_dim'], bias=bias))
    else:
        net_x, net_y = scaled_x, scaled_y

    # Warn when the first embedding layer is severely overparameterized.
    # Large first layers (input_dim * hidden_dim) are the most common cause of
    # overfitting in neuroscience datasets where windows are high-dimensional but
    # sample counts are modest. Model(warn_first_layer_parameters_above=...) sets the size noted.
    # An empty list has no first and no last width. The first layer of its encoder is the output layer,
    # and the head of the hybrid critic takes its default width from the default of hidden_dim.
    _widths = hidden_dim if isinstance(hidden_dim, list) else [hidden_dim]
    _first_hidden = _widths[0] if _widths else spec_x['embedding_dim']
    _last_hidden = _widths[-1] if _widths else default_of('hidden_dim')
    # A pair of inputs counts with both branches' sizes.
    _input_dim_x_total = sum(input_dim_x) if isinstance(input_dim_x, tuple) else input_dim_x
    first_layer_params = _input_dim_x_total * _first_hidden
    warn_first_layer_parameters_above = setting(settings, 'warn_first_layer_parameters_above')
    if first_layer_params > warn_first_layer_parameters_above:
        logger.info(
            f"The first layer of the encoder of X has {_input_dim_x_total} inputs x "
            + (f"hidden_dim={hidden_dim}" if _widths else f"embedding_dim={spec_x['embedding_dim']}")
            + f" = {first_layer_params:,} parameters, more than "
            f"Model(warn_first_layer_parameters_above={warn_first_layer_parameters_above}). It may overfit a small "
            f"dataset. "
            f"A shorter window_size, a smaller Model({'hidden_dim' if _widths else 'embedding_dim'}=...) or another "
            f"encoder avoids that."
        )

    # --- Critic Assembly ---
    if CRITICS[critic] is SeparableCritic:
        return SeparableCritic(embedding_net_x=net_x, embedding_net_y=net_y, **critic_kwargs)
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
        return HybridCritic(embedding_net_x=net_x, embedding_net_y=net_y, decision_head=decision_head, **critic_kwargs)
