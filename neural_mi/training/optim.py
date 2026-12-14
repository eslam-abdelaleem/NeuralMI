"""The optimiser and the learning-rate scheduler of a training run, built from its settings."""
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as _lr_sched

from neural_mi.defaults import setting
from neural_mi.places import listed_as, setting_place, wrong_value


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


def _plateau(optimizer, max_epochs: int, params: Dict[str, Any]):
    return _lr_sched.ReduceLROnPlateau(optimizer, **{'mode': 'max', **params})


def _cosine_warmup(optimizer, max_epochs: int, params: Dict[str, Any]):
    warmup_keys = {'start_factor', 'end_factor', 'total_iters'}
    cosine_keys = {'T_max', 'eta_min'}
    unknown = set(params) - warmup_keys - cosine_keys
    if unknown:
        raise ValueError(
            f"Training(scheduler_params=...) names {listed_as([repr(key) for key in sorted(unknown)])}, but "
            f"Training(scheduler='cosine_warmup') takes only "
            f"{listed_as([repr(key) for key in sorted(warmup_keys | cosine_keys)])}."
        )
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
    _opt_val = setting(params, 'optimizer')
    if isinstance(_opt_val, type):
        OptCls = _opt_val
    else:
        OptCls = OPTIMIZERS.get(str(_opt_val).lower())
        if OptCls is None:
            raise ValueError(
                wrong_value(setting_place('optimizer'), _opt_val,
                            f"one of {listed_as([repr(name) for name in OPTIMIZERS], 'or')} or a subclass of "
                            f"torch.optim.Optimizer")
            )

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
        if isinstance(_sched_val, type):
            scheduler = _sched_val(optimizer, **_sched_params)
        elif _sched_val in _SCHEDULERS:
            scheduler = _SCHEDULERS[_sched_val](optimizer, max_epochs, _sched_params)
        else:
            raise ValueError(
                wrong_value(setting_place('scheduler'), _sched_val,
                            f"None, one of {listed_as([repr(name) for name in sorted(_SCHEDULERS)], 'or')} or a "
                            f"class of torch.optim.lr_scheduler")
            )
    return optimizer, scheduler
