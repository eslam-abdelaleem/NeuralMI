"""The warning about settings without effect on its two paths, for every setting of the five groups (step F-70). A
call without a grid asks `_unread_settings` once. A call with a grid over a setting of a group or over the estimator
asks it at each configuration. A grid of one configuration that sets a key to the value that the call has anyway
changes nothing, so both paths must list the same settings with the same reasons.

`warning_with_and_without_a_grid.py` makes the same comparison with 43 of the 100 settings. It holds neither the two
filters of the held-out curve nor `custom_smoothing_fn`, so it did not see the fault that the step F-70 repairs. This
script draws each of the 100 settings. It draws the key of the grid from every setting that the call wrote and from
the estimator. It calls the check itself, so it trains nothing.

The output on the code after the step:

40000 calls compared | 100 of the 100 settings written in a call | 0 calls differ

The output on the code before the step (commit 3313962). The script also prints the first three calls that differ.
They are left out here.

40000 calls compared | 100 of the 100 settings written in a call | 2662 calls differ
   in 1165 calls the two paths differ on curve_median_window
   in 1120 calls the two paths differ on curve_smoothing_sigma
   in 377 calls the two paths differ on curve_median_window, curve_smoothing_sigma
"""
import random
from dataclasses import fields

import numpy as np
import torch

from neural_mi import validation as v
from neural_mi.config import Estimator, Evaluation, Model, Output, Split, Training

GROUPS = (Model, Training, Output, Evaluation, Split)
SCHEMA = v.BASE_PARAMS_SCHEMA


class OwnEncoder(torch.nn.Module):
    def __init__(self, input_dim=4, embedding_dim=8, hidden_dim=16):
        super().__init__()
        self.net = torch.nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.net(x.flatten(1))


class OwnCritic(torch.nn.Module):
    def __init__(self, embedding_dim=8):
        super().__init__()

    def forward(self, x, y):
        return x @ y.T


def own_curve(curve):
    return list(curve)


# The values among which a setting is drawn when the check reads its value to decide about another setting.
DRAWN = {
    'encoder': sorted(v.ENCODERS), 'encoder_y': sorted(v.ENCODERS), 'critic': sorted(v.CRITICS),
    'custom_encoder': [OwnEncoder], 'custom_encoder_y': [OwnEncoder], 'custom_critic': [OwnCritic],
    'custom_smoothing_fn': [own_curve], 'scheduler': ['step'], 'split_method': ['random', 'blocked'],
    'train_indices': [np.arange(80)], 'test_indices': [np.arange(80, 100)], 'track_embeddings': [True, False, 0.5],
    'track_train_mi': [True, False], 'units': ['bits', 'nats'], 'save_best_model_path': ['model.pt'],
    'scheduler_params': [{'step_size': 1}], 'hidden_dim_head': [8], 'n_layers_head': [1],
}
# A setting of this list is written in one call of twenty, so that the calls without it stay frequent.
RARE = ('custom_encoder', 'custom_encoder_y', 'custom_critic', 'train_indices', 'test_indices')


def value_of(name, rng):
    """A value of the setting ``name`` that is not None."""
    if name in DRAWN:
        return rng.choice(DRAWN[name])
    entry = SCHEMA[name]
    kinds = entry['type'] if isinstance(entry['type'], tuple) else (entry['type'],)
    if bool in kinds:
        return rng.choice([True, False])
    if entry.get('default') is not None:
        return entry['default']
    return {int: 2, float: 0.5, str: 'mlp', dict: {}}[next(kind for kind in kinds if kind in (int, float, str, dict))]


def listed(groups):
    return sorted((tuple(sorted(names)), text) for names, text in groups)


rng = random.Random(0)
checked = differ = 0
drawn, in_a_difference = set(), {}
for trial in range(40000):
    fixed = {}
    for cls in GROUPS:
        chosen = {f.name: value_of(f.name, rng) for f in fields(cls)
                  if rng.random() < (0.05 if f.name in RARE else 0.25)}
        fixed[cls] = cls(**chosen) if chosen or rng.random() < 0.5 else None
    estimator = rng.choice([None, Estimator('ksg'), Estimator('infonce'), Estimator('gaussian'), Estimator('smile')])
    analysis = rng.choice(sorted(v.ANALYSES))
    several, windowed = rng.random() < 0.3, rng.random() < 0.5
    written = {f.name: cls for cls, cfg in fixed.items() if cfg is not None for f in fields(cfg)
               if getattr(cfg, f.name) is not None}
    keys = sorted(written) + (['estimator'] if estimator is not None else [])
    if not keys:
        continue
    key = rng.choice(keys)
    grid = {key: [estimator.name if key == 'estimator' else getattr(fixed[written[key]], key)]}
    try:
        plain = v._unread_settings(analysis, fixed[Model], fixed[Training], fixed[Output], fixed[Split], estimator,
                                   several_terms=several, evaluation=fixed[Evaluation], windowed=windowed)
    except Exception as error:
        print('STOPS', type(error).__name__, str(error)[:150])
        continue
    points = list(v._configurations(grid, {cls: cfg or cls() for cls, cfg in fixed.items()}, estimator))
    assert len(points) == 1
    at, estimator_at = points[0]
    ask = lambda chosen: v._unread_settings(analysis, at[Model], at[Training], at[Output], at[Split], estimator_at,
                                            chosen=chosen, several_terms=several, evaluation=at[Evaluation],
                                            windowed=windowed)
    nowhere = set(written) & {name for names, _ in ask(set(written)) for name in names}
    through = ask(nowhere) if nowhere else []
    checked += 1
    drawn |= set(written)
    if listed(plain) != listed(through):
        differ += 1
        one, other = dict((names, text) for names, text in listed(plain)), dict(listed(through))
        for names in set(one) ^ set(other) | {n for n in set(one) & set(other) if one[n] != other[n]}:
            in_a_difference[names] = in_a_difference.get(names, 0) + 1
        if differ <= 3:
            print('DIFFER', analysis, grid, getattr(estimator, 'name', None),
                  '\n  without the grid:', listed(plain), '\n  with the grid   :', listed(through))
print(f"{checked} calls compared | {len(drawn)} of the {sum(len(fields(cls)) for cls in GROUPS)} settings written "
      f"in a call | {differ} calls differ")
for names, count in sorted(in_a_difference.items(), key=lambda item: -item[1]):
    print(f"   in {count} calls the two paths differ on {', '.join(names)}")
