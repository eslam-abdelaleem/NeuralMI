"""A grid of more than 1024 configurations of the settings of the groups (step F-69). The check of a grid and the
warning about settings without effect read the configurations of the grid. This script asks both about grids in
which only a configuration after the first 1024 reads a setting. It calls the two checks themselves, so it trains
nothing. Each line gives the grid, the number of its configurations, what the check does and the time of the check.
The outputs below leave the times out and cut a long line.

The output on the code of the step and after it:

check_grid | critic [concat, separable] first, then embedding_dim      |   2176 configurations | accepted
check_grid | the same keys, critic last                                |   2176 configurations | accepted
check_grid | critic [separable, concat] first                          |   2176 configurations | accepted
check_grid | critic [concat] alone: no configuration reads the key     |   1088 configurations | REFUSED: sweep_grid varies 'embedding_dim', but nothing in this call reads Model(embedding_dim=...) ...
check_grid | split_method [random, blocked] first, then n_test_blocks  |   2176 configurations | accepted
check_grid | estimator [ksg, infonce] first, then embedding_dim        |   2176 configurations | accepted
warning    | Model(n_heads=2), encoder [mlp, transformer] first        |   2176 configurations | no warning
warning    | Model(n_heads=2), encoder [transformer, mlp] first        |   2176 configurations | no warning
warning    | Model(n_heads=2), encoder [mlp] alone                     |   1088 configurations | These settings have no effect in this call and are ignored: Model(n_heads=...) (applies to the encod...
warning    | Split(n_test_blocks=3), split_method [random, blocked]    |   2176 configurations | no warning
check_grid | critic [concat], embedding_dim, 50000 other points        | 100000 configurations | REFUSED: sweep_grid varies 'embedding_dim', but nothing in this call reads Model(embedding_dim=...) ...
warning    | Model(n_heads=2), encoder [mlp], 50000 other points       |  50000 configurations | These settings have no effect in this call and are ignored: Model(n_heads=...) (applies to the encod...

The lines that the code before the step (commit d18b77a) printed in another way:

check_grid | critic [concat, separable] first, then embedding_dim      |   2176 configurations | REFUSED: sweep_grid varies 'embedding_dim', but nothing in this call reads Model(embedding_dim=...) ...
check_grid | split_method [random, blocked] first, then n_test_blocks  |   2176 configurations | REFUSED: sweep_grid varies 'n_test_blocks', but nothing in this call reads Split(n_test_blocks=...) ...
check_grid | estimator [ksg, infonce] first, then embedding_dim        |   2176 configurations | REFUSED: sweep_grid varies 'embedding_dim', but nothing in this call reads Model(embedding_dim=...),...
warning    | Model(n_heads=2), encoder [mlp, transformer] first        |   2176 configurations | These settings have no effect in this call and are ignored: Model(n_heads=...) (applies to the encod...
warning    | Split(n_test_blocks=3), split_method [random, blocked]    |   2176 configurations | These settings have no effect in this call and are ignored: Split(n_test_blocks=...) (Split(split_me...
"""
import time
import warnings

import neural_mi as nmi
from neural_mi import validation as v

MANY = {'hidden_dim': [16 + k for k in range(32)], 'learning_rate': [1e-4 * (k + 1) for k in range(17)]}   # 544


def count(grid):
    n = 1
    for values in grid.values():
        n *= len(values)
    return n


def refusal(label, grid, **fixed):
    start = time.perf_counter()
    try:
        v.check_grid('estimate', grid, **fixed)
        out = 'accepted'
    except ValueError as e:
        out = 'REFUSED: ' + str(e)[:110]
    print(f"check_grid | {label:<58}| {count(grid):>6} configurations | {out} | {time.perf_counter() - start:.2f} s")


def warning(label, grid, **fixed):
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        v.warn_ineffective_settings('estimate', fixed.get('model'), fixed.get('training'), fixed.get('output'),
                                    fixed.get('split'), fixed.get('estimator'), grid=grid,
                                    evaluation=fixed.get('evaluation'))
    out = ' / '.join(str(w.message)[:120] for w in caught) or 'no warning'
    print(f"warning    | {label:<58}| {count(grid):>6} configurations | {out} | {time.perf_counter() - start:.2f} s")


# 1. The key embedding_dim is read under the separable critic alone.
refusal("critic [concat, separable] first, then embedding_dim", {'critic': ['concat', 'separable'], 'embedding_dim': [8, 16], **MANY})
refusal("the same keys, critic last", {'embedding_dim': [8, 16], **MANY, 'critic': ['concat', 'separable']})
refusal("critic [separable, concat] first", {'critic': ['separable', 'concat'], 'embedding_dim': [8, 16], **MANY})
refusal("critic [concat] alone: no configuration reads the key", {'critic': ['concat'], 'embedding_dim': [8, 16], **MANY})
# 2. The key n_test_blocks is read under the blocked split alone.
refusal("split_method [random, blocked] first, then n_test_blocks", {'split_method': ['random', 'blocked'], 'n_test_blocks': [3, 5], **MANY})
# 3. The key embedding_dim is read by an estimator that trains.
refusal("estimator [ksg, infonce] first, then embedding_dim", {'estimator': ['ksg', 'infonce'], 'embedding_dim': [8, 16], **MANY})
# 4. A fixed setting that a late configuration reads.
warning("Model(n_heads=2), encoder [mlp, transformer] first", {'encoder': ['mlp', 'transformer'], 'embedding_dim': [8, 16], **MANY}, model=nmi.Model(n_heads=2))
warning("Model(n_heads=2), encoder [transformer, mlp] first", {'encoder': ['transformer', 'mlp'], 'embedding_dim': [8, 16], **MANY}, model=nmi.Model(n_heads=2))
warning("Model(n_heads=2), encoder [mlp] alone", {'encoder': ['mlp'], 'embedding_dim': [8, 16], **MANY}, model=nmi.Model(n_heads=2))
warning("Split(n_test_blocks=3), split_method [random, blocked]", {'split_method': ['random', 'blocked'], 'embedding_dim': [8, 16], **MANY}, split=nmi.Split(n_test_blocks=3))
# 5. The time of a grid in which the check has to read every configuration.
BIG = {'hidden_dim': [16 + k for k in range(100)], 'learning_rate': [1e-4 * (k + 1) for k in range(100)], 'batch_size': [32, 64, 128, 256, 512]}
refusal("critic [concat], embedding_dim, 50000 other points", {'critic': ['concat'], 'embedding_dim': [8, 16], **BIG})
warning("Model(n_heads=2), encoder [mlp], 50000 other points", {'encoder': ['mlp'], **BIG}, model=nmi.Model(n_heads=2))
