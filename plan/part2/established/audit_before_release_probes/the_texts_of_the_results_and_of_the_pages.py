"""What do the results show, and do the pages say what a call does? (step F-92)

The script follows the entries R19, R49, R50, R51, R62, R75, R116, R120, R174, R190, R206 and R208 of
plan/part2/7_audit_before_release.md.

- Part 1 passes ``device`` to calls that train no network and to calls that train one (R19).
- Part 2 makes a plot of embeddings and an animation without scikit-learn and without umap-learn (R50).
- Part 3 prints the legend of a rigorous result with two repeats (R51).
- Part 4 prints the coding precision of a list of fractions (R62) and a Gaussian estimate with a large ridge beside
  the value of the formula on the correlation matrix (R75). The two agree to about 1e-9, because the
  rows of a call are floats of 32 bits.
- Part 5 sweeps a setting of Evaluation and one of Output (R116), prints the settings that dimensionality() sets
  (R120) and the ceiling columns of SMILE and KSG (R174).
- Part 6 makes three calls that raise the warnings of the entry R49.
- Part 7 prints the title of the figure of dimensionality() for a result with and without a reported dimension (R206).
- Part 8 makes the same call twice inside nmi.grouped_warnings() and counts how often a warning and a line of the log
  are shown (R190). It then runs a filter of the caller that logs a line at the warning level (R208).

Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/the_texts_of_the_results_and_of_the_pages.py

A copy of the script in the root of a worktree of an earlier commit prints the lines of that commit.

OUTPUT_BEFORE (commit 0496766, before the step F-92)

PART 1. device beside an estimator that trains no network (R19)
  ksg, device='cpu': 1.0888149038565615
  ksg, no device: 1.0888149038565615
  gaussian, device='cpu': 1.147834816126668
  grid of ksg and gaussian, device='cpu': [1.0888149038565615, 1.147834816126668]
  grid of ksg and infonce, device='cpu': [1.0888149038565615, 0.00017817402629386974]
  infonce, device='cpu': 0.00017817402629386974
PART 2. A missing package of the extra viz (R50)
  plot_embeddings(method='pca'): ImportError: PCA requires scikit-learn. Install it with: pip install "neural_mi[viz]"
  plot_embeddings(method='umap'): ImportError: method='umap' requires the umap-learn package. Install it with: pip install umap-learn
  animation, pca: ImportError: PCA requires scikit-learn: pip install scikit-learn
  animation, umap: ImportError: UMAP requires umap-learn: pip install umap-learn
PART 3. The legend of two repeats (R51)
  rigorous ksg, n_repeats=2: ['run 0', 'run 1']
PART 4. A list of fractions (R62) and the ridge of the Gaussian estimator (R75)
  coding_precision(threshold_fraction=[0.1, 0.95]): (np.float64(1.0), {0.95: np.float64(1.0), 0.1: np.float64(6.0)})
  gaussian, ridge_fraction=0.5, signals of standard deviation about 10: 0.1337692445
  -0.5 log(1 - (rho / 1.5)^2), the ridge on the correlation matrix: 0.1337692454
PART 5. Grid keys (R116), settings of dimensionality() (R120) and ceiling columns (R174)
  sweep_grid={'max_eval_rows': [50, 100]}: 2 rows
  sweep_grid={'return_embeddings': [True, False]}: 2 rows
  dimensionality() sets max_epochs=500 and patience=50
  ceiling columns, smile: {'train_mi_ceiling': 7.9248, 'test_mi_ceiling': 4.9069, 'train_ceiling_fraction': 0.0, 'test_ceiling_fraction': 0.0}
  ceiling columns, ksg: {}
PART 6. Warnings whose texts are joined in one place (R49)
  signals of scale 1e-4 without input scaling: 0.0
      warns: The channels of the signal `x` have a typical scale of 9.95e-05, more than a factor of Preprocessing(warn_scale_factor_above=10) from unit scale. The networks start from weights sized for inputs near unit scale, so the e
      warns: The channels of the signal `y` have a typical scale of 0.000142, more than a factor of Preprocessing(warn_scale_factor_above=10) from unit scale. The networks start from weights sized for inputs near unit scale, so the e
  use_random_window_offset=True, step of one sample: 0.00012038785560396604
      warns: Training(use_random_window_offset=True) has no effect here. No time inside one step of 1 but 0 is a whole number of the periods of every signal that the call reads by its samples, so the rows do not move. An interpolatio
  independent signals, n_repeats=3: [0.0, 4.815514224158642e-05, 7.429650517273332e-05]
      warns: 1 of 3 repeats produced nothing (reported as 0) and are left out of estimate_mean and estimate_std. A repeat that produced nothing among clearly positive ones is most likely a failed run. When every repeat is near zero,
PART 7. The title of the figure of dimensionality() (R206)
  a result with the reading None: 'at most None embedding dimensions carry 95% of the MI'
  a result with the reading 1: 'at most 1 embedding dimensions carry 95% of the MI'
  a result with the reading 3: 'at most 3 embedding dimensions carry 95% of the MI'
PART 8. The same call twice inside nmi.grouped_warnings() (R190)
  the warning about few rows: shown 1 time(s), counted in 1 line(s)
  the line of the log that starts with 'Data check for mi()': shown 2 time(s)
  a filter of the caller logs a warning: my filter read 3 values
  a filter of the caller logs a warning: 'my filter read 3 values' was raised 22 times in this call and shown once.

OUTPUT_AFTER (after the step F-92)

PART 1. device beside an estimator that trains no network (R19)
  ksg, device='cpu': 1.0888149038565615
      warns: These settings have no effect in this call and are ignored: device=... (Estimator('ksg') trains no network).
  ksg, no device: 1.0888149038565615
  gaussian, device='cpu': 1.147834816126668
      warns: These settings have no effect in this call and are ignored: device=... (Estimator('gaussian') trains no network).
  grid of ksg and gaussian, device='cpu': [1.0888149038565615, 1.147834816126668]
      warns: These settings have no effect in this call and are ignored: device=... (Estimator('ksg') and Estimator('gaussian') train no network).
  grid of ksg and infonce, device='cpu': [1.0888149038565615, 0.00017817402629386974]
  infonce, device='cpu': 0.00017817402629386974
PART 2. A missing package of the extra viz (R50)
  plot_embeddings(method='pca'): ImportError: PCA requires scikit-learn. Install it with: pip install "neural_mi[viz]"
  plot_embeddings(method='umap'): ImportError: UMAP requires umap-learn. Install it with: pip install "neural_mi[viz]"
  animation, pca: ImportError: PCA requires scikit-learn. Install it with: pip install "neural_mi[viz]"
  animation, umap: ImportError: UMAP requires umap-learn. Install it with: pip install "neural_mi[viz]"
PART 3. The legend of two repeats (R51)
  rigorous ksg, n_repeats=2: ['repeat 0', 'repeat 1']
PART 4. A list of fractions (R62) and the ridge of the Gaussian estimator (R75)
  coding_precision(threshold_fraction=[0.1, 0.95]): (np.float64(1.0), {0.95: np.float64(1.0), 0.1: np.float64(6.0)})
  gaussian, ridge_fraction=0.5, signals of standard deviation about 10: 0.1337692445
  -0.5 log(1 - (rho / 1.5)^2), the ridge on the correlation matrix: 0.1337692454
PART 5. Grid keys (R116), settings of dimensionality() (R120) and ceiling columns (R174)
  sweep_grid={'max_eval_rows': [50, 100]}: 2 rows
  sweep_grid={'return_embeddings': [True, False]}: 2 rows
  dimensionality() sets max_epochs=500 and patience=50
  ceiling columns, smile: {'train_mi_ceiling': 7.9248, 'test_mi_ceiling': 4.9069, 'train_ceiling_fraction': 0.0, 'test_ceiling_fraction': 0.0}
  ceiling columns, ksg: {}
PART 6. Warnings whose texts are joined in one place (R49)
  signals of scale 1e-4 without input scaling: 0.0
      warns: The channels of the signal `x` have a typical scale of 9.95e-05, more than a factor of Preprocessing(warn_scale_factor_above=10) from unit scale. The networks start from weights sized for inputs near unit scale, so the e
      warns: The channels of the signal `y` have a typical scale of 0.000142, more than a factor of Preprocessing(warn_scale_factor_above=10) from unit scale. The networks start from weights sized for inputs near unit scale, so the e
  use_random_window_offset=True, step of one sample: 0.00012038785560396604
      warns: Training(use_random_window_offset=True) has no effect here. No time inside one step of 1 but 0 is a whole number of the periods of every signal that the call reads by its samples, so the rows do not move. An interpolatio
  independent signals, n_repeats=3: [0.0, 4.815514224158642e-05, 7.429650517273332e-05]
      warns: 1 of 3 repeats produced nothing (reported as 0) and are left out of estimate_mean and estimate_std. A repeat that produced nothing among clearly positive ones is most likely a failed run. When every repeat is near zero,
PART 7. The title of the figure of dimensionality() (R206)
  a result with the reading None: 'no reported dimension'
  a result with the reading 1: 'at most 1 embedding dimension carries 95% of the MI'
  a result with the reading 3: 'at most 3 embedding dimensions carry 95% of the MI'
PART 8. The same call twice inside nmi.grouped_warnings() (R190)
  the warning about few rows: shown 1 time(s), counted in 1 line(s)
  the line of the log that starts with 'Data check for mi()': shown 2 time(s)
  a filter of the caller logs a warning: my filter read 3 values
  a filter of the caller logs a warning: 'my filter read 3 values' was raised 22 times in this call and shown once.
"""
import logging
import sys
import warnings

sys.path.insert(0, '.')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import neural_mi as nmi
from neural_mi.analysis.dimensionality import analysis_defaults
from tests.results_factory import make_results
from neural_mi.visualize.animate import _fit_reducer

nmi.set_verbosity('error')
rng = np.random.default_rng(0)
X = rng.normal(size=(300, 2))
Y = X + rng.normal(size=(300, 2))
KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
NET = dict(model=nmi.Model(hidden_dim=8, embedding_dim=2), training=nmi.Training(max_epochs=2), show_progress=False,
           seed=0)


def call(label, fn, keep, show=lambda r: repr(float(r.estimate))):
    """Print the outcome of ``fn`` and each of its warnings that contains ``keep``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            outcome = show(fn())
        except Exception as error:
            outcome = f"{type(error).__name__}: {error}"
    print(f"  {label}: {outcome}")
    for warning in caught:
        if keep and keep in str(warning.message):
            print(f"      warns: {str(warning.message)[:220].rstrip()}")
    plt.close('all')


print("PART 1. device beside an estimator that trains no network (R19)")
call("ksg, device='cpu'", lambda: nmi.mi(X, Y, device='cpu', **KSG), 'no effect')
call("ksg, no device", lambda: nmi.mi(X, Y, **KSG), 'no effect')
call("gaussian, device='cpu'", lambda: nmi.mi(X, Y, device='cpu', estimator=nmi.Estimator('gaussian'),
                                              show_progress=False), 'no effect')
call("grid of ksg and gaussian, device='cpu'",
     lambda: nmi.mi(X, Y, device='cpu', sweep_grid={'estimator': ['ksg', 'gaussian']}, show_progress=False),
     'no effect', lambda r: repr([float(v) for v in r.dataframe['estimate_mean']]))
call("grid of ksg and infonce, device='cpu'",
     lambda: nmi.mi(X, Y, device='cpu', sweep_grid={'estimator': ['ksg', 'infonce']}, **NET),
     'no effect', lambda r: repr([float(v) for v in r.dataframe['estimate_mean']]))
call("infonce, device='cpu'", lambda: nmi.mi(X, Y, device='cpu', **NET), 'no effect')

print("PART 2. A missing package of the extra viz (R50)")
Z = np.zeros((20, 4))
for name in ('sklearn', 'sklearn.decomposition', 'umap'):
    sys.modules[name] = None
call("plot_embeddings(method='pca')", lambda: nmi.visualize.plot_embeddings(Z, reduction_method='pca', show=False), '', str)
call("plot_embeddings(method='umap')", lambda: nmi.visualize.plot_embeddings(Z, reduction_method='umap', show=False), '', str)
call("animation, pca", lambda: _fit_reducer([Z], 2, 'pca'), '', str)
call("animation, umap", lambda: _fit_reducer([Z], 2, 'umap'), '', str)
for name in ('sklearn', 'sklearn.decomposition', 'umap'):
    del sys.modules[name]

print("PART 3. The legend of two repeats (R51)")
call("rigorous ksg, n_repeats=2",
     lambda: nmi.mi(X, Y, rigorous=nmi.Rigorous(n_chunks=range(1, 4), min_fit_points=2), n_repeats=2, **KSG), '',
     lambda r: repr([t.get_text() for t in r.plot(show=False).get_legend().get_texts()]))

print("PART 4. A list of fractions (R62) and the ridge of the Gaussian estimator (R75)")
call("coding_precision(threshold_fraction=[0.1, 0.95])",
     lambda: nmi.coding_precision(X, Y, corruption_levels=[0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 16.0],
                                  threshold_fraction=[0.1, 0.95],
                                  split=nmi.Split(split_method='random'),
                                  training=nmi.Training(max_epochs=20), seed=0, show_progress=False, device='cpu'),
     '', lambda r: repr((r.get('coding_precision'),
                         {k: v['coding_precision'] for k, v in r.get('coding_precision_by_threshold').items()})))
a, b = 10.0 * X[:, :1], 10.0 * Y[:, :1]
call("gaussian, ridge_fraction=0.5, signals of standard deviation about 10",
     lambda: nmi.mi(a, b, estimator=nmi.Estimator('gaussian', ridge_fraction=0.5), output=nmi.Output(units='nats'),
                    show_progress=False), '', lambda r: f"{r.estimate:.10f}")
rho = float(np.corrcoef(a[:, 0], b[:, 0])[0, 1])
print(f"  -0.5 log(1 - (rho / 1.5)^2), the ridge on the correlation matrix: {-0.5 * np.log(1 - (rho / 1.5) ** 2):.10f}")

print("PART 5. Grid keys (R116), settings of dimensionality() (R120) and ceiling columns (R174)")
call("sweep_grid={'max_eval_rows': [50, 100]}",
     lambda: nmi.mi(X, Y, sweep_grid={'max_eval_rows': [50, 100]}, device='cpu', **NET), '',
     lambda r: f"{len(r.dataframe)} rows")
call("sweep_grid={'return_embeddings': [True, False]}",
     lambda: nmi.mi(X, Y, sweep_grid={'return_embeddings': [True, False]}, device='cpu', **NET), '',
     lambda r: f"{len(r.dataframe)} rows")
own = analysis_defaults({'norm_layer': 'auto'}, set(), True)
print(f"  dimensionality() sets max_epochs={own['max_epochs']} and patience={own['patience']}")
CEILINGS = ['train_mi_ceiling', 'test_mi_ceiling', 'train_ceiling_fraction', 'test_ceiling_fraction']


def columns(r):
    return repr({c: round(float(r.repeats[c][0]), 4) for c in CEILINGS if c in r.repeats})


call("ceiling columns, smile", lambda: nmi.mi(X, Y, estimator=nmi.Estimator('smile'), device='cpu', **NET), '', columns)
call("ceiling columns, ksg", lambda: nmi.mi(X, Y, **KSG), '', columns)

print("PART 6. Warnings whose texts are joined in one place (R49)")
call("signals of scale 1e-4 without input scaling",
     lambda: nmi.mi(1e-4 * X, 1e-4 * Y, model=nmi.Model(hidden_dim=8, embedding_dim=2, use_input_scaling=False),
                    training=nmi.Training(max_epochs=1), device='cpu', show_progress=False, seed=0), 'typical scale')
call("use_random_window_offset=True, step of one sample",
     lambda: nmi.mi(X, Y, window_size=2, step_size=1,
                    training=nmi.Training(max_epochs=1, use_random_window_offset=True),
                    model=nmi.Model(hidden_dim=8, embedding_dim=2), device='cpu', show_progress=False, seed=0),
     'no effect here')
noise = np.random.default_rng(1).normal(size=(2, 300, 2))
call("independent signals, n_repeats=3",
     lambda: nmi.mi(noise[0], noise[1], n_repeats=3, device='cpu', **NET), 'produced nothing',
     lambda r: repr([float(v) for v in r.repeats['estimate']]))

print("PART 7. The title of the figure of dimensionality() (R206)")
for reading in (None, 1, 3):
    rows = [{'config_id': 0, 'channel_split_id': 0, 'embedding_dim': k, 'repeat_id': 0, 'estimate': 1.0,
             'mi_running_max': 1.0} for k in (1, 2, 3)]
    entry = {'dimension_at_most': reading, 'dimension_at_most_per_split': {0: reading}, 'plateau_mi': {0: 1.0},
             'embedding_dims': [1, 2, 3], 'plateau_fraction': 0.95, 'reference_dim': 3,
             'participation_ratio_singular': 2.0}
    result = make_results('dimensionality', rows, axis_keys=('channel_split_id', 'embedding_dim'), details={0: entry})
    call(f"a result with the reading {reading}", lambda: result.plot(show=False).get_title(), '', repr)

print("PART 8. The same call twice inside nmi.grouped_warnings() (R190)")
lines = []
handler = logging.Handler()
handler.emit = lambda record: lines.append(record.getMessage())
nmi.logger.addHandler(handler)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    with nmi.grouped_warnings():
        for _ in range(2):
            nmi.mi(X[:100], Y[:100], verbose=True, **KSG)
nmi.logger.removeHandler(handler)
few = [str(w.message) for w in caught if 'reach the estimator' in str(w.message)]
print(f"  the warning about few rows: shown {sum('shown once' not in t for t in few)} time(s), "
      f"counted in {sum('was raised 2 times in this block' in t for t in few)} line(s)")
print(f"  the line of the log that starts with 'Data check for mi()': shown "
      f"{sum(t.startswith('Data check for mi()') for t in lines)} time(s)")


def smooth(curve):
    """A filter of the held-out curve that belongs to the caller and logs a line at the warning level."""
    nmi.logger.warning(f"my filter read {len(curve)} values")
    return np.asarray(curve)


lines.clear()
nmi.logger.addHandler(handler)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    nmi.mi(X, Y, evaluation=nmi.Evaluation(custom_smoothing_fn=smooth), n_repeats=3, verbose=True,
           **{**NET, 'training': nmi.Training(max_epochs=6, patience=6)})
nmi.logger.removeHandler(handler)
for line in lines:
    if 'my filter' in line:
        print(f"  a filter of the caller logs a warning: {line}")
