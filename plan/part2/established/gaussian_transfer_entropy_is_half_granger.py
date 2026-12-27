"""A-10 (output: half the Granger statistic 0.006284 nats | gaussian_cmi 0.006284 nats): for Gaussian variables, transfer entropy equals half the Granger causality statistic.

The Granger statistic of one target channel is log(var(e_restricted) / var(e_full)), the residuals of y_t on the
past of y (restricted) and on the pasts of y and x (full), from least squares. For several target channels the
statistic is log(det(Sigma_restricted) / det(Sigma_full)) of the residual covariances. The script compares half of
it with gaussian_cmi on the same lagged rows.
"""
import numpy as np
from neural_mi.estimators.gaussian import gaussian_cmi
from neural_mi.generators.oracle import LatentGaussian

g = LatentGaussian.shared(n_channels={'x': 2, 'y': 2}, latent_dim=1, phi=0.9, coupling=1.0, seed=0)
d = g.sample(100000, seed=0)
x, y, H = d['x'], d['y'], 2
T = len(y)
fut = y[H:]
y_past = np.hstack([y[H - s:T - s] for s in range(1, H + 1)])
x_past = np.hstack([x[H - s:T - s] for s in range(1, H + 1)])


def residual_cov(target, regressors):
    design = np.hstack([regressors, np.ones((len(regressors), 1))])
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ beta
    return np.atleast_2d(np.cov(resid, rowvar=False))


granger = np.log(np.linalg.det(residual_cov(fut, y_past)) / np.linalg.det(residual_cov(fut, np.hstack([y_past, x_past]))))
te = gaussian_cmi(x_past, fut, y_past, ridge_fraction=0.0)
print(f"half the Granger statistic {granger / 2:.6f} nats | gaussian_cmi {te:.6f} nats")
