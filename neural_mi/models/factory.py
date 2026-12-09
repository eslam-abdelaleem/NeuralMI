"""The critic factory: the network that the settings of a call name.

`build_critic` builds the critic of a call from its settings. It is a library critic of encoders that
`ENCODERS` or torchvision names, or a custom critic from a recipe of the user. `ARCHITECTURE_KEYS` lists every setting
that the build reads, so that a saved network is rebuilt as it was trained.
"""
import inspect
import warnings
from typing import Any, Dict, Optional, Tuple

import torch.nn as nn

from neural_mi.data.processors import scaled_streams, stream_kind_of
from neural_mi.defaults import default_of, norm_layer_of, processor_setting, setting
from neural_mi.messages import logger, user_stacklevel
from neural_mi.models.critics import BaseCritic, ConcatCritic, HybridCritic, SeparableCritic
from neural_mi.models.embeddings import (ENCODERS, MLP, BranchedEncoder, FrozenEncoder, InputScaling,
                                         TorchvisionEncoder, VariationalWrapper, encoder_class, unknown_encoder)



def _accepts_kwarg(cls: type, name: str) -> bool:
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
    return getattr(ENCODERS.get(str(name).lower()), 'hidden_dim_list', None) is True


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
    'difference_term', 'processor_params_x', 'processor_params_y', 'use_input_scaling',
    'freeze_encoder', 'use_pretrained_weights_y', 'freeze_encoder_y',
    'input_scaling_x', 'input_scaling_y', 'warn_first_layer_parameters_above', 'use_zero_start',
) + MODEL_SETTINGS


# What a custom critic recipe can take, by name: the input sizes the task
# computed, and the architecture settings.
CRITIC_SIZES = ('input_dim_x', 'input_dim_y', 'n_channels_x', 'n_channels_y', 'window_size_x', 'window_size_y')
CRITIC_SETTINGS = ('embedding_dim', 'hidden_dim', 'n_layers', 'use_input_scaling') + MODEL_SETTINGS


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


def _scaling_modes(embedding_params: Dict[str, Any], n_parts_x: int
                   ) -> Tuple[Tuple[Optional[str], ...], Optional[str]]:
    """How the critic scales each part of its X input and its Y input, as the task decided for the streams
    behind them (``input_scaling_x``, ``input_scaling_y``, :func:`neural_mi.data.processors.side_scaling`): a mode
    of :class:`neural_mi.models.embeddings.ChannelScaling`, or None for an input left as it is."""
    fx = embedding_params.get('input_scaling_x')
    fx = tuple(fx) if isinstance(fx, (tuple, list)) else (fx,)
    # A pair X whose parts were decided as one input (rows a mode built itself) takes that decision for both.
    return (fx if len(fx) == n_parts_x else fx[:1] * n_parts_x), embedding_params.get('input_scaling_y')


def _scaled_input(net: nn.Module, embedding_params: Dict[str, Any], side: str, modes, centre: bool,
                  reads_padding: Optional[float] = None, always: bool = False) -> nn.Module:
    """``net`` behind :class:`InputScaling` for the input of ``side`` ('x' or 'y') under ``modes``
    (:func:`_scaling_modes`), or ``net`` itself when no part is scaled and not ``always``. ``centre`` is
    False for an encoder without biases. An encoder that reads a padding value (``reads_padding``, the
    ``padding_value`` DeepSets masks by) reads spike times, so each part it scales is scaled as spike times
    and keeps that value."""
    if not any(modes) and not always:
        return net
    empty = processor_setting('spike', embedding_params.get(f'processor_params_{side}') or {}, 'padding_value')
    if reads_padding is not None:
        modes, empty = tuple('times' if mode else None for mode in modes), reads_padding
    return InputScaling(net, embedding_params[f'n_channels_{side}'], modes, centre=centre, empty=empty)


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
            f"custom_critic {getattr(recipe, '__name__', recipe)!r} requires {required}, which the library "
            f"does not pass. It can name any of {', '.join(CRITIC_SIZES + CRITIC_SETTINGS)}."
        )
    try:
        critic = recipe(**kwargs)
    except Exception as error:
        if isinstance(params.get('n_channels_x'), tuple):
            error.add_note(
                "This is the joint term of a difference, whose X is the pair (rest of X, conditioning set): "
                "the critic receives X as a tuple of two tensors, and input_dim_x, n_channels_x and "
                "window_size_x are pairs of the two parts' sizes."
            )
        raise
    if not isinstance(critic, nn.Module):
        raise TypeError(f"custom_critic must build a torch.nn.Module and built a {type(critic).__name__!r}.")
    return critic


def _names(cls, key: str) -> bool:
    """Whether ``cls.__init__`` names ``key`` as a parameter of its own."""
    try:
        return key in inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return False


def build_critic(critic_type: str, embedding_params: Dict[str, Any],
                 custom_encoder: Optional[type] = None) -> BaseCritic:
    """Builds and returns a critic model based on the provided parameters.

    A setting missing from `embedding_params` takes the schema's default
    (`defaults.setting`), and only the keys in `ARCHITECTURE_KEYS` are read.

    For ``critic='hybrid'``, the decision head MLP that scores the
    concatenated embeddings can be configured independently of the embedding
    networks via two optional keys in ``embedding_params``:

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
    embedding_params = {k: embedding_params[k] for k in ARCHITECTURE_KEYS if k in embedding_params}
    if embedding_params.get('custom_critic') is not None:
        # The caller's recipe builds the whole critic, in each task anew.
        return _custom_critic(embedding_params['custom_critic'], embedding_params)
    critic = _library_critic(critic_type, embedding_params, custom_encoder)
    if setting(embedding_params, 'use_zero_start'):
        critic.start_at_zero()
    return critic


def _library_critic(critic_type: str, embedding_params: Dict[str, Any],
                    custom_encoder: Optional[type] = None) -> BaseCritic:
    """The critic of ``critic`` that the library builds from ``embedding_params``, the architecture keys
    only (:func:`build_critic`)."""
    use_variational = setting(embedding_params, 'use_variational')
    max_rows_at_once = setting(embedding_params, 'max_rows_at_once')
    # The class also travels in embedding_params, so a caller that only has the
    # dict (models.io rebuilding a saved run) still gets it.
    custom_encoder = custom_encoder or embedding_params.get('custom_encoder')

    # The Model settings every network of the critic can read, resolved once.
    # An explicit use_bias of None means unset, not off.
    _bias = setting(embedding_params, 'use_bias')
    values = {name: setting(embedding_params, name) for name in MODEL_SETTINGS}
    values['norm_layer'] = norm_layer_of(embedding_params)
    values['use_bias'] = True if _bias is None else bool(_bias)
    # Every MLP the critic builds around its encoders (the hybrid critic's
    # head, the concat critic's network, the head of a difference term's
    # branched encoder) reads the call's MLP settings.
    head_settings = {**{name: values[name] for name in MLP.head_settings}, 'use_linear_path': False}
    critic_kwargs = {
        'embedding_dim': setting(embedding_params, 'embedding_dim'),
        'max_rows_at_once': max_rows_at_once,
        'use_variational': use_variational,
    }
    if critic_type == 'concat':
        # The concat critic scores the flattened pair with one MLP and builds no
        # encoder, so it reads none of the encoder settings, which the settings
        # warning names before any work. Its input is the flattened sizes. A
        # pair X (the joint term of a difference) enters flattened part by part.
        _flat_x = embedding_params['input_dim_x']
        concat_input_dim = (sum(_flat_x) if isinstance(_flat_x, tuple) else _flat_x) + embedding_params['input_dim_y']
        concat_net = MLP(input_dim=concat_input_dim, hidden_dim=setting(embedding_params, 'hidden_dim'),
                         embedding_dim=1, n_layers=setting(embedding_params, 'n_layers'), **head_settings)
        if use_variational:
            # The concat network's one output is the score of a pair, so the
            # variational layer makes each score a Gaussian draw and its KL term
            # regularises the scores. There is no per-variable embedding here
            # for it to compress.
            concat_net = VariationalWrapper(concat_net, 1, bias=values['use_bias'])
        # Each side scaled before the pair is formed, part by part for a pair X (_scaled_input).
        modes_x, mode_y = _scaling_modes(embedding_params, len(_flat_x) if isinstance(_flat_x, tuple) else 1)
        scaling = ((_scaled_input(nn.Identity(), embedding_params, 'x', modes_x, values['use_bias'], always=True),
                    _scaled_input(nn.Identity(), embedding_params, 'y', (mode_y,), values['use_bias'], always=True))
                   if any(modes_x) or mode_y else None)
        return ConcatCritic(embedding_net=concat_net, scaling=scaling, **critic_kwargs)

    # X sets the architecture and Y follows it unless given its own, the same
    # "unset means same as X" convention processor_type_y already uses. Naming
    # a built-in for Y drops X's custom class on that side, since the two
    # settings are alternatives and the explicit one wins.
    _y_model = embedding_params.get('encoder_y')
    _y_custom = embedding_params.get('custom_encoder_y')
    # A Y side with an encoder of its own has switches of its own, off unless set. Otherwise Y takes the
    # switches of X.
    _own_y = bool(_y_model or _y_custom)
    spec_x = {
        'model_type': setting(embedding_params, 'encoder').lower(),
        'custom_cls': custom_encoder,
        'hidden_dim': setting(embedding_params, 'hidden_dim'),
        'n_layers': setting(embedding_params, 'n_layers'),
        'embedding_dim': setting(embedding_params, 'embedding_dim'),
        'use_pretrained_weights': bool(setting(embedding_params, 'use_pretrained_weights')),
        'freeze_encoder': bool(setting(embedding_params, 'freeze_encoder')),
    }
    spec_y = {
        'model_type': _y_model.lower() if _y_model else spec_x['model_type'],
        'custom_cls': _y_custom or (None if _y_model else spec_x['custom_cls']),
        # A depth of 0 and an empty list of widths are values of their own, the linear encoder, so only
        # None means unset.
        'hidden_dim': (spec_x['hidden_dim'] if embedding_params.get('hidden_dim_y') is None
                       else embedding_params['hidden_dim_y']),
        'n_layers': (spec_x['n_layers'] if embedding_params.get('n_layers_y') is None
                     else embedding_params['n_layers_y']),
        'embedding_dim': embedding_params.get('embedding_dim_y') or spec_x['embedding_dim'],
        'use_pretrained_weights': (bool(embedding_params.get('use_pretrained_weights_y')) if _own_y
                                   else spec_x['use_pretrained_weights']),
        'freeze_encoder': bool(embedding_params.get('freeze_encoder_y')) if _own_y else spec_x['freeze_encoder'],
    }
    _Y_KEYS = ('encoder_y', 'custom_encoder_y', 'hidden_dim_y',
               'n_layers_y', 'embedding_dim_y')
    _given_y = [k for k in _Y_KEYS if embedding_params.get(k) is not None]

    use_shared_encoder = setting(embedding_params, 'use_shared_encoder')
    if _given_y:
        if use_shared_encoder:
            raise ValueError(
                f"{_given_y[0]} was set with use_shared_encoder=True. One encoder "
                f"instance cannot also be a second, different one. Set "
                f"use_shared_encoder=False to give the two sides their own encoders."
            )
    if (embedding_params.get('embedding_dim_y') is not None
            and spec_y['embedding_dim'] != spec_x['embedding_dim']
            and critic_type == 'separable'):
        raise ValueError(
            f"embedding_dim_y={spec_y['embedding_dim']} differs from "
            f"embedding_dim={spec_x['embedding_dim']}. critic='separable' "
            f"scores a pair by the dot product of the two embeddings and needs "
            f"one width. critic='hybrid' concatenates them and accepts "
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
            own = side == 'y' and embedding_params.get('hidden_dim_y') is not None
            asked = f"{'hidden_dim_y' if own else 'hidden_dim'}=[]"
        else:
            own = side == 'y' and embedding_params.get('n_layers_y') is not None
            asked = f"{'n_layers_y' if own else 'n_layers'}=0"
        linear = empty or (spec['n_layers'] == 0 and not isinstance(spec['hidden_dim'], list))
        # An encoder that takes one width refuses every list below or in its constructor.
        if (linear and not spec['custom_cls'] and spec['model_type'] != 'mlp'
                and not (empty and not takes_width_list(spec['model_type']))):
            raise ValueError(
                f"{asked} builds a linear encoder, which only the MLP can be. "
                f"{'encoder_y' if side == 'y' and _y_model else 'encoder'}="
                f"{spec['model_type']!r} needs at least one layer."
            )
        if spec['custom_cls']:
            EmbeddingModel = spec['custom_cls']
        else:
            EmbeddingModel = encoder_class(spec['model_type'])
            if EmbeddingModel is None:
                raise unknown_encoder(spec['model_type'], 'encoder_y' if side == 'y' and _y_model else 'encoder')
        if (not spec['custom_cls'] and EmbeddingModel.hidden_dim_list is False
                and isinstance(spec['hidden_dim'], list)):
            raise ValueError(
                f"encoder={spec['model_type']!r} takes one hidden width, and hidden_dim is the list "
                f"{spec['hidden_dim']}. Pass an int. Only {_width_list_names()} take a list."
            )
        model_kwargs = {
            'hidden_dim': spec['hidden_dim'],
            'embedding_dim': spec['embedding_dim'],
            'n_layers': spec['n_layers'],
        }
        if spec['custom_cls']:
            model_kwargs.update({name: values[name] for name in MODEL_SETTINGS
                                 if _names(EmbeddingModel, name)})
            if _accepts_kwarg(EmbeddingModel, 'use_bias'):
                model_kwargs['use_bias'] = values['use_bias']
        else:
            model_kwargs.update({name: values[name] for name in EmbeddingModel.settings})
        # Each side loads weights by its own switch, and a network of torchvision is built by its name.
        if 'use_pretrained_weights' in model_kwargs:
            model_kwargs['use_pretrained_weights'] = spec['use_pretrained_weights']
        if EmbeddingModel is TorchvisionEncoder and not spec['custom_cls']:
            model_kwargs['network'] = spec['model_type']
        # A class's own `input_style` (see BaseEncoder) decides the input_dim
        # convention it's built with -- 'channels' (raw channel count, the
        # window/sequence axis handled internally by the class) or 'flattened'
        # (n_channels * window_size, the default for any class that doesn't
        # declare otherwise, including a third-party custom class that never
        # sets it). Read per side, since the two sides can be different classes.
        if getattr(EmbeddingModel, 'input_style', 'flattened') == 'channels':
            input_dim = embedding_params[f'n_channels_{side}']
        else:
            input_dim = embedding_params[f'input_dim_{side}']
        return EmbeddingModel, input_dim, model_kwargs

    Model_x, input_dim_x, model_kwargs = _resolve_side(spec_x, 'x')
    Model_y, input_dim_y, model_kwargs_y = _resolve_side(spec_y, 'y')
    hidden_dim, n_layers = spec_x['hidden_dim'], spec_x['n_layers']
    # An empty list of widths is an unusual way to ask for the linear encoder, so the call says how it
    # was read. A custom class reads the list as it likes.
    _linear_by_list = {}
    for _side, _spec in (('X', spec_x), ('Y', spec_y)):
        if _spec['hidden_dim'] == [] and not _spec['custom_cls'] and _spec['model_type'] == 'mlp':
            _own_y = _side == 'Y' and embedding_params.get('hidden_dim_y') is not None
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
    difference_term = embedding_params.get('difference_term', False)
    if use_shared_encoder and difference_term:
        raise ValueError(
            "use_shared_encoder=True cannot serve a term of a difference quantity. Its X encoder reads the "
            "conditioning set and the rest of X on branches of their own under one head (BranchedEncoder), "
            "and cannot also be Y's encoder. Set use_shared_encoder=False."
        )

    bias = values['use_bias']

    for Model_ in (Model_x, Model_y):
        if not bias and not getattr(Model_, 'zero_preserving', True):
            warnings.warn(
                f"use_bias=False was requested and {Model_.__name__} carries an "
                f"input-independent additive term (a positional encoding or biases "
                f"baked into pretrained weights). An all-zero input will not embed "
                f"to zero. The bias terms it does own are still removed.",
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
                f"use_bias=False applies to the embedding layers. "
                f"{Model_.__name__}.__init__ does not accept a `use_bias` "
                f"argument and its layers keep their bias terms. Add `use_bias=True` to "
                f"the signature and pass it to the layers to support this.",
                UserWarning, stacklevel=user_stacklevel(),
            )

    # A class that names window_size gets the window length, the flattened size
    # over the channel count (a pair of them for a compound input), so it need
    # not average over the window to stay independent of its length.
    for Model_, kwargs, side in ((Model_x, model_kwargs, 'x'), (Model_y, model_kwargs_y, 'y')):
        n_ch, flat = embedding_params.get(f'n_channels_{side}'), embedding_params.get(f'input_dim_{side}')
        if _names(Model_, 'window_size') and n_ch is not None and flat is not None:
            kwargs['window_size'] = (tuple(f // c for f, c in zip(flat, n_ch)) if isinstance(n_ch, tuple)
                                     else flat // n_ch)

    # DeepSets masks padded slots, so it needs the sentinel the processor used.
    # Only an encoder that names it gets it: one that takes **kwargs ignores
    # it, and its input is scaled as its stream asks (_scaled_input). Taken per
    # side, since X and Y can be processed differently.
    for Model_, kwargs, key in ((Model_x, model_kwargs, 'processor_params_x'),
                                (Model_y, model_kwargs_y, 'processor_params_y')):
        if _names(Model_, 'padding_value'):
            params = embedding_params.get(key) or {}
            kwargs['padding_value'] = processor_setting('spike', params, 'padding_value')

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
    _dim_x = embedding_params['input_dim_x']
    modes_x, mode_y = _scaling_modes(embedding_params, len(_dim_x) if isinstance(_dim_x, tuple) else 1)
    scaled_x = _scaled_input(net_x_base, embedding_params, 'x', modes_x, bias,
                             reads_padding=model_kwargs.get('padding_value'))
    scaled_y = _scaled_input(net_y_base, embedding_params, 'y', (mode_y,), bias,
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
    warn_first_layer_parameters_above = setting(embedding_params, 'warn_first_layer_parameters_above')
    if first_layer_params > warn_first_layer_parameters_above:
        logger.info(
            f"Large first embedding layer detected: input_dim_x={input_dim_x} x "
            + (f"hidden_dim={hidden_dim}" if _widths else f"embedding_dim={spec_x['embedding_dim']}")
            + f" = {first_layer_params:,} parameters, more than "
            f"Model(warn_first_layer_parameters_above={warn_first_layer_parameters_above}). It may overfit small datasets. A smaller "
            f"window_size or {'hidden_dim' if _widths else 'embedding_dim'} or another embedding model avoids that."
        )

    # --- Critic Assembly ---
    if critic_type == 'separable':
        return SeparableCritic(embedding_net_x=net_x, embedding_net_y=net_y, **critic_kwargs)
    elif critic_type == 'hybrid':
        # Hybrid concatenates the two embeddings before scoring, so the head's
        # input is their combined width and the two may differ.
        decision_head_input_dim = spec_x['embedding_dim'] + spec_y['embedding_dim']
        if embedding_params.get('hidden_dim_head') == []:
            raise ValueError(
                "hidden_dim_head=[] asks for a head without a hidden layer. The head of critic='hybrid' "
                "needs at least one, as n_layers_head >= 1 says. Pass at least one width."
            )
        _head_hidden_dim = embedding_params.get('hidden_dim_head') or min(64, _last_hidden)
        _head_n_layers = embedding_params.get('n_layers_head') or max(1, n_layers - 1)
        decision_head = MLP(input_dim=decision_head_input_dim, hidden_dim=_head_hidden_dim, embedding_dim=1,
                            n_layers=_head_n_layers, **head_settings)
        return HybridCritic(embedding_net_x=net_x, embedding_net_y=net_y, decision_head=decision_head, **critic_kwargs)
    else:
        raise ValueError(f"Unknown critic: {critic_type}")


def _encoders_scale(base_params: dict, processors: Optional[dict] = None) -> Dict[str, bool]:
    """Whether the encoders this call builds scale the input from each stream: as run() decided for the
    stream, or else as the kind of its processor in ``processors`` gives, when the setting reaches the
    encoders (models.factory.encoders_scale)."""
    reaches = encoders_scale(setting(base_params, 'use_input_scaling'), base_params.get('custom_critic'))
    decided = base_params.get('_scaled_streams') or scaled_streams(
        base_params, {name: stream_kind_of(kind, base_params.get(f'processor_params_{name}'))
                      for name, kind in (processors or {}).items()})
    return {name: reaches and mode is not None for name, mode in decided.items()}
