"""Probe of the audit before the release for the residual check of the rigorous fit (a scratch script)."""
import warnings
import numpy as np, pandas as pd, statsmodels, statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence
from neural_mi.analysis.ladder import _compute_fit_diagnostics, fit_ladder
from neural_mi.defaults import rigorous_settings
warnings.simplefilter('ignore')
print("statsmodels", statsmodels.__version__)

def ladder(gammas, rng, noise=0.05):
    g = np.repeat(gammas, gammas)                     # gamma chunks at each gamma, as the library builds them
    return pd.DataFrame({'gamma': g, 'train_mi': 1.0 - 0.05 * g + rng.normal(0, noise, len(g))})

d = ladder([1, 2, 3, 4, 5], np.random.default_rng(0))
w = 1 / d['gamma'].map(d['gamma'].value_counts())
fit = sm.WLS(d['train_mi'], sm.add_constant(d['gamma']), weights=w).fit()
print("the result of the weighted fit is a", type(fit._results).__name__, "| it has get_influence:", hasattr(fit, 'get_influence'))
try:
    fit.get_influence()
except Exception as e:
    print("fit.get_influence() raises", type(e).__name__, str(e)[:120])

for gammas in ([1, 2, 3, 4, 5], list(range(1, 11))):
    flagged = true_flagged = 0
    ratios = []
    for seed in range(200):
        d = ladder(gammas, np.random.default_rng(seed))
        out = _compute_fit_diagnostics(d, gammas, 2.5, 0.2)
        w = 1 / d['gamma'].map(d['gamma'].value_counts())
        f = sm.WLS(d['train_mi'], sm.add_constant(d['gamma']), weights=w).fit()
        true = np.abs(OLSInfluence(sm.OLS(f.model.wendog, f.model.wexog).fit()).resid_studentized_external).max()
        flagged += out['has_large_residual']; true_flagged += true > 2.5
        ratios.append(out['max_residual'] / true)
    print(f"gamma 1 to {gammas[-1]}, 200 straight ladders with equal noise: has_large_residual in {flagged} | the externally "
          f"studentised residual of the weighted fit is above 2.5 in {true_flagged} | max_residual is {np.median(ratios):.2f} times that residual (median)")

print("a ladder of gamma 1, 2, 2 with min_fit_points=2")
d = pd.DataFrame({'gamma': [1, 2, 2], 'chunk': [0, 0, 1], 'train_mi': [1.00, 0.99, 0.99]})
with warnings.catch_warnings(record=True) as rec:
    warnings.simplefilter('always')
    out = fit_ladder(d, rigorous_settings({'n_chunks': [1, 2], 'min_fit_points': 2}), 'Fit: ')
print("  ", {k: (round(float(out[k]), 4) if isinstance(out[k], float) else out[k]) for k in ('estimate', 'leverage', 'has_high_leverage', 'is_reliable')})
for x in rec: print("   WARNS:", ' '.join(str(x.message).split())[:260])
loo = d[d.gamma != 1]
print("   the columns of add_constant on the rows that are left:", list(sm.add_constant(loo['gamma']).to_frame().columns) if hasattr(sm.add_constant(loo['gamma']), 'to_frame') else list(sm.add_constant(loo['gamma']).columns))
