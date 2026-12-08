"""The sweep of mode='precision' scores each tau on a random subset of its own when the training rows exceed
max_eval_samples (an open question of the report on phase T).

The baseline is the reported train_mi, scored on the training rows behind the estimate. The sweep scores the
network at tau = 0 and at five corruption levels of 1e-9, which change no value of the data (rounding to bins of
1e-9 of values of order 1). Every difference among the six values therefore comes from the rows that each
evaluation draws. 2000 rows, 1800 of them training rows.

Result on 8 Dec 2026 (after T-08, CPU):

max_eval_samples=200: baseline 1.0895 bits; sweep at tau 0 and five levels that change nothing: [1.1569, 1.131, 1.062, 1.2059, 1.1182, 1.0736] (spread 0.1438)
max_eval_samples=5000: baseline 1.1295 bits; sweep at tau 0 and five levels that change nothing: [1.1295, 1.1295, 1.1295, 1.1295, 1.1295, 1.1295] (spread 0.0000)

The owner chose on 8 Dec 2026 that every tau scores the rows behind the reported estimate (option a). Result
after T-05 h2:

max_eval_samples=200: baseline 1.0895 bits; sweep at tau 0 and five levels that change nothing: [1.0895, 1.0895, 1.0895, 1.0895, 1.0895, 1.0895] (spread 0.0000)
max_eval_samples=5000: baseline 1.1295 bits; sweep at tau 0 and five levels that change nothing: [1.1295, 1.1295, 1.1295, 1.1295, 1.1295, 1.1295] (spread 0.0000)
"""
import numpy as np
import neural_mi as nmi

rng = np.random.default_rng(0)
x = rng.standard_normal((2000, 2))
y = x + 0.7 * rng.standard_normal((2000, 2))
for max_eval in (200, 5000):
    r = nmi.run(x, y, mode='precision', precision=nmi.Precision(tau_grid=[1e-9, 2e-9, 3e-9, 4e-9, 5e-9]),
                model=nmi.Model(embedding_dim=8, hidden_dim=32, n_layers=2),
                training=nmi.Training(n_epochs=20, batch_size=128, max_eval_samples=max_eval),
                seed=0, show_progress=False, n_workers=1, device='cpu')
    values = r.dataframe['mi_mean'].to_numpy()
    print(f"max_eval_samples={max_eval}: baseline {r.details[0]['baseline_mi']:.4f} bits; sweep at tau 0 and "
          f"five levels that change nothing: {np.round(values, 4).tolist()} (spread {values.max() - values.min():.4f})")
