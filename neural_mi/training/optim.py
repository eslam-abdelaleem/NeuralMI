"""The optimiser and the learning-rate scheduler of a training run, built from its settings."""
import inspect
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as _lr_sched

from neural_mi.defaults import setting


OPTIMIZERS = {
    'adam': optim.Adam,
    'adamw': optim.AdamW,
    'sgd': optim.SGD,
    'rmsprop': optim.RMSprop,
    'adagrad': optim.Adagrad,
}


def _cosine(optimizer, max_epochs: int, params: Dict[str, Any]):
    return _lr_sched.CosineAnnealingLR(optimizer, **{'T_max': max_epochs, **params})


def _step(optimizer, max_epochs: int, params: Dict[str, Any]):
    return _lr_sched.StepLR(optimizer, **{'step_size': max(1, max_epochs // 3), **params})


def _plateau(optimizer, max_epochs: int, params: Dict[str, Any], cls: type = _lr_sched.ReduceLROnPlateau):
    """The scheduler that lowers the learning rate when the held-out MI stops rising: ``ReduceLROnPlateau`` or a
    class of it. The trainer steps it with the held-out MI of each epoch, a value that rises while the network
    learns, so its mode is ``'max'`` unless ``params`` sets the mode. A class of the caller that takes no ``mode``
    or sets the mode itself is built from ``params`` alone."""
    if 'mode' not in params:
        try:
            return cls(optimizer, mode='max', **params)
        except TypeError:
            pass
    return cls(optimizer, **params)


# The settings of the warm-up and of the cosine schedule that Training(scheduler='cosine_warmup') joins.
_WARMUP_KEYS = ('start_factor', 'end_factor', 'total_iters')
_COSINE_KEYS = ('T_max', 'eta_min')


def _cosine_warmup(optimizer, max_epochs: int, params: Dict[str, Any]):
    warmup_keys, cosine_keys = set(_WARMUP_KEYS), set(_COSINE_KEYS)
    warmup = max(1, int(max_epochs * 0.1))
    warmup_args = {'start_factor': 0.1, 'end_factor': 1.0, 'total_iters': warmup}
    warmup_args.update({k: v for k, v in params.items() if k in warmup_keys})
    cosine_args = {'T_max': max(1, max_epochs - warmup_args['total_iters'])}
    cosine_args.update({k: v for k, v in params.items() if k in cosine_keys})
    warmup_sched = _lr_sched.LinearLR(optimizer, **warmup_args)
    cosine_sched = _lr_sched.CosineAnnealingLR(optimizer, **cosine_args)
    return _lr_sched.SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched],
                                  milestones=[warmup_args['total_iters']])


# The schedulers by name, each a builder (optimizer, max_epochs, scheduler_params) -> scheduler.
_SCHEDULERS = {'cosine': _cosine, 'step': _step, 'plateau': _plateau, 'cosine_warmup': _cosine_warmup}
SCHEDULER_NAMES = tuple(_SCHEDULERS)


def _keywords(cls) -> Optional[Tuple[str, ...]]:
    """The keywords that the class ``cls`` takes after the parameters or the optimiser that come first, or None for
    a class that takes any keyword."""
    try:
        parameters = list(inspect.signature(cls).parameters.values())[1:]
    except (TypeError, ValueError):
        return None
    if any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters):
        return None
    return tuple(parameter.name for parameter in parameters
                 if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY))


# The class that each named scheduler builds. scheduler_params can set the keywords of that class. 'cosine_warmup'
# joins two schedules and takes the keywords of both.
_SCHEDULER_CLASSES = {'cosine': _lr_sched.CosineAnnealingLR, 'step': _lr_sched.StepLR,
                      'plateau': _lr_sched.ReduceLROnPlateau}


def class_of(setting: str, value: Any) -> Optional[type]:
    """The class that the optimiser ``value`` (``setting='optimizer'``) or the scheduler ``value``
    (``setting='scheduler'``) builds: the class itself, or the class of torch of a name. None for no scheduler and
    for ``'cosine_warmup'``, because ``'cosine_warmup'`` joins two schedules."""
    if isinstance(value, type):
        return value
    return (OPTIMIZERS if setting == 'optimizer' else _SCHEDULER_CLASSES).get(value)


def keywords_taken(setting: str, value: Any) -> Optional[Tuple[str, ...]]:
    """The keys that ``optimizer_params`` can hold beside the optimiser ``value`` (``setting='optimizer'``), or that
    ``scheduler_params`` can hold beside the scheduler ``value`` (``setting='scheduler'``). The learning rate of an
    optimiser is ``Training(learning_rate=...)``, so ``lr`` is no key of ``optimizer_params``. None where any key can
    stand: for a class of the user that takes any keyword, and for no scheduler."""
    if setting == 'scheduler' and value == 'cosine_warmup':
        return _WARMUP_KEYS + _COSINE_KEYS
    cls = class_of(setting, value)
    keys = _keywords(cls) if cls is not None else None
    return None if keys is None else tuple(key for key in keys if not (setting == 'optimizer' and key == 'lr'))


def build_optimizer_and_scheduler(
    params: Dict[str, Any],
    critic: nn.Module,
    decoder_x: Optional[nn.Module] = None,
    decoder_y: Optional[nn.Module] = None,
) -> Tuple[torch.optim.Optimizer, Optional[Any]]:
    """Build the optimizer and optional LR scheduler from settings.

    Used by task.py for each training run, which may include reconstruction
    decoders and a per-head LR multiplier. This function
    expects ``params`` to be fully populated (e.g. via
    ``ParameterValidator.apply_defaults``): it accesses ``learning_rate`` and
    ``max_epochs`` strictly and will raise a ``KeyError`` if either is missing,
    instead of silently substituting a different default than
    ``BASE_PARAMS_SCHEMA``'s.

    Parameters
    ----------
    params : dict
        Must contain ``learning_rate``. May contain ``optimizer``,
        ``optimizer_params``, ``learning_rate_factor_head``, ``scheduler``,
        ``scheduler_params`` (and ``max_epochs`` if a scheduler is requested).
    critic : nn.Module
        The critic whose parameters (plus any decoder parameters) are
        optimized.
    decoder_x, decoder_y : nn.Module, optional
        Reconstruction decoders whose parameters, if given, are added to the
        optimizer alongside the critic's. ``None`` (default) omits them.

    Returns
    -------
    tuple[torch.optim.Optimizer, scheduler or None]
    """
    # A call checks the optimiser and the scheduler before any work (validation.check_values).
    OptCls = class_of('optimizer', setting(params, 'optimizer'))

    # Collect all trainable parameters (critic + optional decoders).
    # When learning_rate_factor_head is set and the critic has a decision_head (i.e. hybrid),
    # split into two param groups so the head can train at a different rate.
    _base_lr = params['learning_rate']
    _head_mult = params.get('learning_rate_factor_head')
    _decoder_params = []
    if decoder_x is not None:
        _decoder_params.extend(decoder_x.parameters())
    if decoder_y is not None:
        _decoder_params.extend(decoder_y.parameters())

    if _head_mult is not None and _head_mult != 1.0 and hasattr(critic, 'decision_head'):
        _head_ids = {id(p) for p in critic.decision_head.parameters()}
        _encoder_params = [p for p in critic.parameters() if id(p) not in _head_ids]
        _encoder_params.extend(_decoder_params)
        _param_groups = [
            {'params': _encoder_params,                        'lr': _base_lr},
            {'params': list(critic.decision_head.parameters()), 'lr': _base_lr * _head_mult},
        ]
        optimizer = OptCls(_param_groups, **setting(params, 'optimizer_params'))
    else:
        _all_params = list(critic.parameters()) + _decoder_params
        optimizer = OptCls(_all_params, lr=_base_lr, **setting(params, 'optimizer_params'))

    _sched_val = setting(params, 'scheduler')
    scheduler = None
    if _sched_val is not None:
        _sched_params = setting(params, 'scheduler_params')
        max_epochs = params['max_epochs']
        if isinstance(_sched_val, type) and issubclass(_sched_val, _lr_sched.ReduceLROnPlateau):
            scheduler = _plateau(optimizer, max_epochs, _sched_params, _sched_val)
        elif isinstance(_sched_val, type):
            scheduler = _sched_val(optimizer, **_sched_params)
        else:
            scheduler = _SCHEDULERS[_sched_val](optimizer, max_epochs, _sched_params)
    return optimizer, scheduler
