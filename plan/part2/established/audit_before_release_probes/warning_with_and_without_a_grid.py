"""The grid path of the warning about settings without effect against the path of a call without a grid. For random
fixed settings, a grid of one configuration that sets a key to the value that the call has anyway must name the same
settings with the same reasons as the call without the grid."""
import random
from dataclasses import fields
from neural_mi import validation as v
from neural_mi.config import Model, Training, Output, Evaluation, Split, Estimator

groups = (Model, Training, Output, Evaluation, Split)
names = [f.name for cls in groups for f in fields(cls)]
print('names in two groups:', sorted({n for n in names if names.count(n) > 1}))
print('analyses:', sorted(v.ANALYSES))

VALUES = {
    Model: dict(n_heads=2, kernel_size=3, use_bidirectional=True, hidden_dim_head=8, n_layers_head=1, mi_weight=0.5, embedding_dim=8, hidden_dim=16,
                n_layers=2, dropout=0.1, use_spectral_norm=True, norm_layer='layer', use_bias=True, encoder='mlp', critic='separable',
                use_variational=False, use_decoder=False, reconstruction_weight_x=0.1, embedding_dim_y=4, freeze_encoder_y=True,
                use_shared_encoder=True, pooling_method='mean', activation='relu', use_linear_path=True),
    Training: dict(max_epochs=2, batch_size=32, scheduler_params={'step_size': 1}, patience=3, learning_rate=1e-3, use_random_window_offset=True,
                   max_gradient_norm=1.0),
    Output: dict(return_rotated_embeddings=True, rotate_each_epoch=True, return_rotation_matrices=True, units='nats', return_embeddings=True),
    Evaluation: dict(max_eval_rows=100, train_eval_rows=50, test_eval_rows=50),
    Split: dict(split_method='random', train_fraction=0.8, n_test_blocks=3, split_gap_fraction=0.2),
}
VALUES = {cls: {k: val for k, val in vals.items() if k in {f.name for f in fields(cls)}} for cls, vals in VALUES.items()}
print({cls.__name__: len(vals) for cls, vals in VALUES.items()})
rng = random.Random(0)
checked = differ = 0
for trial in range(6000):
    fixed = {}
    for cls, vals in VALUES.items():
        chosen = {k: val for k, val in vals.items() if rng.random() < 0.3}
        fixed[cls] = cls(**chosen) if chosen or rng.random() < 0.5 else None
    estimator = rng.choice([None, Estimator('ksg'), Estimator('infonce'), Estimator('gaussian'), Estimator('smile')])
    analysis = rng.choice(sorted(v.ANALYSES))
    several, windowed = rng.random() < 0.3, rng.random() < 0.5
    plain = v._unread_settings(analysis, fixed[Model], fixed[Training], fixed[Output], fixed[Split], estimator,
                               several_terms=several, evaluation=fixed[Evaluation], windowed=windowed)
    written = {f.name for cfg in fixed.values() if cfg is not None for f in fields(cfg) if getattr(cfg, f.name) is not None}
    key = rng.choice(['patience', 'estimator', 'train_fraction', 'encoder', 'split_method', 'critic'])
    if key == 'estimator':
        if estimator is None:
            continue
        grid = {'estimator': [estimator.name]}
    else:
        cls = {'patience': Training, 'train_fraction': Split, 'encoder': Model, 'split_method': Split, 'critic': Model}[key]
        value = getattr(fixed[cls], key) if fixed[cls] is not None else None
        if value is None:
            continue
        grid = {key: [value]}
    points = list(v._configurations(grid, {cls: cfg or cls() for cls, cfg in fixed.items()}, estimator))
    assert len(points) == 1
    at, est_at = points[0]
    ask = lambda chosen: v._unread_settings(analysis, at[Model], at[Training], at[Output], at[Split], est_at, chosen=chosen,
                                            several_terms=several, evaluation=at[Evaluation], windowed=windowed)
    nowhere = {n for g, _ in ask(written) for n in g}
    through = ask(nowhere) if nowhere else []
    checked += 1
    a = sorted((tuple(sorted(g)), t) for g, t in plain)
    b = sorted((tuple(sorted(g)), t) for g, t in through)
    if a != b:
        differ += 1
        if differ <= 6:
            print('DIFFER', analysis, grid, estimator, '\n  plain  :', a, '\n  through:', b)
print(checked, 'cases checked,', differ, 'differ')
