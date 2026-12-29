"""The value of ``coding_precision(corruption_method='noise')`` at the level 1.5, for four lists of levels that contain
it. The network, the data and the seed are the same in every call.

Output on 28 Dec 2026, after the steps of the final check:

    5 draws, corruption_levels=[1.5]: 0.9951 bits at the level 1.5
    5 draws, corruption_levels=[1.0, 1.5]: 1.0087 bits at the level 1.5
    5 draws, corruption_levels=[1.5, 1.0]: 1.0087 bits at the level 1.5
    5 draws, corruption_levels=[0.5, 1.0, 1.5]: 0.9987 bits at the level 1.5
    50 draws, corruption_levels=[1.5]: 1.0009 bits at the level 1.5
    50 draws, corruption_levels=[1.0, 1.5]: 1.0006 bits at the level 1.5
    50 draws, corruption_levels=[1.5, 1.0]: 1.0006 bits at the level 1.5
    50 draws, corruption_levels=[0.5, 1.0, 1.5]: 0.9999 bits at the level 1.5

Output on 29 Dec 2026, after the step F-172:

    5 draws, corruption_levels=[1.5]: 1.0047 bits at the level 1.5
    5 draws, corruption_levels=[1.0, 1.5]: 1.0047 bits at the level 1.5
    5 draws, corruption_levels=[1.5, 1.0]: 1.0047 bits at the level 1.5
    5 draws, corruption_levels=[0.5, 1.0, 1.5]: 1.0047 bits at the level 1.5
    50 draws, corruption_levels=[1.5]: 1.0010 bits at the level 1.5
    50 draws, corruption_levels=[1.0, 1.5]: 1.0010 bits at the level 1.5
    50 draws, corruption_levels=[1.5, 1.0]: 1.0010 bits at the level 1.5
    50 draws, corruption_levels=[0.5, 1.0, 1.5]: 1.0010 bits at the level 1.5
"""
import warnings

import numpy as np

import neural_mi as nmi

warnings.simplefilter('ignore')
rng = np.random.default_rng(0)
x = rng.normal(size=(1000, 2))
y = x + 0.4 * rng.normal(size=(1000, 2))
call = dict(model=nmi.Model(hidden_dim=16, embedding_dim=2, n_layers=1), seed=1, show_progress=False, device='cpu',
            training=nmi.Training(max_epochs=20, batch_size=64))
for n_noise_draws in (5, 50):
    for levels in ([1.5], [1.0, 1.5], [1.5, 1.0], [0.5, 1.0, 1.5]):
        table = nmi.coding_precision(x, y, corruption_levels=levels, corruption_method='noise',
                                     n_noise_draws=n_noise_draws, **call).dataframe
        value = table.loc[table['corruption_level'] == 1.5, 'estimate_mean'].iloc[0]
        print(f'{n_noise_draws} draws, corruption_levels={levels}: {value:.4f} bits at the level 1.5')
