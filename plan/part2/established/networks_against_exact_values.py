"""The estimators that train a network, against exact values for Gaussian data.

The third pass of the audit of 10 Dec 2026 had compared only the two estimators that train no network with exact
values. This script runs the two that train one (`'infonce'` and `'smile'`) with the three critics (`'separable'`,
`'hybrid'` and `'concat'`). The data are jointly Gaussian, so each exact value follows from the covariance.

Part 1 runs `nmi.mi` with the default settings on five pairs. Part 2 runs the six combinations of an estimator and
a critic on two pairs. Part 3 adds the rigorous correction, also on windows of 3 samples. Part 4 runs four other functions with the default
settings. Each line gives the exact value, the estimate and their ratio.

Run it with `python plan/part2/established/networks_against_exact_values.py 2>/dev/null`. The lines below are its
output of 10 Dec 2026 on commit f2a49a2 (Apple M3 Pro, CPU).

Part 1 | nmi.mi(x, y) with the default settings
rho 0.5, 1 channel(s) | exact 0.208 | estimate 0.208 | ratio 1.00 | 3 s | warnings: []
rho 0.9, 1 channel(s) | exact 1.198 | estimate 1.189 | ratio 0.99 | 6 s | warnings: []
rho 0.5, 3 channel(s) | exact 0.623 | estimate 0.596 | ratio 0.96 | 3 s | warnings: []
rho 0.9, 3 channel(s) | exact 3.594 | estimate 3.546 | ratio 0.99 | 7 s | warnings: []
rho 0.5, 10 channel(s) | exact 2.075 | estimate 2.115 | ratio 1.02 | 3 s | warnings: []
Part 2 | the six combinations of an estimator and a critic
rho 0.5, 1 channel(s), Estimator('infonce'), Model(critic='separable') | exact 0.208 | estimate 0.208 | ratio 1.00 | 3 s | warnings: []
rho 0.5, 1 channel(s), Estimator('infonce'), Model(critic='hybrid') | exact 0.208 | estimate 0.208 | ratio 1.00 | 23 s | warnings: []
rho 0.5, 1 channel(s), Estimator('infonce'), Model(critic='concat') | exact 0.208 | estimate 0.208 | ratio 1.00 | 67 s | warnings: []
rho 0.5, 1 channel(s), Estimator('smile'), Model(critic='separable') | exact 0.208 | estimate 0.207 | ratio 1.00 | 7 s | warnings: []
rho 0.5, 1 channel(s), Estimator('smile'), Model(critic='hybrid') | exact 0.208 | estimate 0.205 | ratio 0.99 | 21 s | warnings: []
rho 0.5, 1 channel(s), Estimator('smile'), Model(critic='concat') | exact 0.208 | estimate 0.208 | ratio 1.00 | 105 s | warnings: []
rho 0.9, 3 channel(s), Estimator('infonce'), Model(critic='separable') | exact 3.594 | estimate 3.546 | ratio 0.99 | 11 s | warnings: []
rho 0.9, 3 channel(s), Estimator('infonce'), Model(critic='hybrid') | exact 3.594 | estimate 3.560 | ratio 0.99 | 51 s | warnings: []
rho 0.9, 3 channel(s), Estimator('infonce'), Model(critic='concat') | exact 3.594 | estimate 3.555 | ratio 0.99 | 97 s | warnings: []
rho 0.9, 3 channel(s), Estimator('smile'), Model(critic='separable') | exact 3.594 | estimate 3.355 | ratio 0.93 | 13 s | warnings: []
rho 0.9, 3 channel(s), Estimator('smile'), Model(critic='hybrid') | exact 3.594 | estimate 3.382 | ratio 0.94 | 17 s | warnings: []
rho 0.9, 3 channel(s), Estimator('smile'), Model(critic='concat') | exact 3.594 | estimate 3.459 | ratio 0.96 | 87 s | warnings: []
Part 3 | nmi.mi(x, y, rigorous=True)
rho 0.5, 1 channel(s), rigorous=True | exact 0.208 | estimate 0.217 +- 0.020 | ratio 1.05 | 33 s | warnings: ["'The held-out MI curve does not rise clearly above its own n", "'gamma=4: the smallest data subset has 1250 samples' was rai", 'Fit for this call: 45 of 55 rungs of the gamma ladder did no', 'Fit for this call: at gamma=[4, 5, 6, 7, 8, 9, 10] the rungs', 'Fit for this call: the fit is unreliable, because it uses fe', 'The held-out MI curve does not rise clearly above its own no', 'The held-out MI stays within Evaluation(band_within_se=1) st', 'gamma=4: the smallest data subset has 1250 samples']
rho 0.9, 3 channel(s), rigorous=True | exact 3.594 | estimate 3.574 +- 0.031 | ratio 0.99 | 47 s | warnings: ["'gamma=4: the smallest data subset has 1250 samples' was rai", 'gamma=4: the smallest data subset has 1250 samples']
rho 0.5, 1 channel, window_size=3, rigorous=True | exact 0.623 | estimate 0.604 +- 0.043 | ratio 0.97 | 21 s | warnings: ["'The held-out MI curve does not rise clearly above its own n", "'The held-out MI stays within Evaluation(band_within_se=1) s", "'gamma=2: the smallest data subset has 833 samples' was rais", 'Fit for this call: 48 of 55 rungs of the gamma ladder did no', 'Fit for this call: at gamma=[4, 5, 6, 7, 8, 9, 10] the rungs', 'Fit for this call: the fit is unreliable, because it uses fe', 'The held-out MI curve does not rise clearly above its own no', 'The held-out MI stays within Evaluation(band_within_se=1) st', 'gamma=2: the smallest data subset has 833 samples']
Part 4 | other functions with the default settings
conditional_mi(x, y, given=w), y = x + w + noise | exact 1.161 | estimate 1.183 | ratio 1.02 | 22 s | warnings: []
conditional_mi(x, y, given=w), x and y depend on w only | exact 0.000 | estimate 0.000 | ratio n/a | 12 s | warnings: ['Conditional MI estimate is negative (-0']
transfer_entropy(source, target, history_window=1) | exact 1.042 | estimate 1.001 | ratio 0.96 | 12 s | warnings: ['All test MI values in the training history are non-positive ', 'TE(source→target): a term learned nothing distinguishable fr']
transfer_entropy in the other direction | exact 0.000 | estimate 0.000 | ratio n/a | 11 s | warnings: ["'The held-out MI curve does not rise clearly above its own n", 'TE(source→target) has an error-amplification factor of 14', 'The held-out MI curve does not rise clearly above its own no']
active_information_storage(x, history_window=1), AR(1) with 0.8 | exact 0.737 | estimate 0.717 | ratio 0.97 | 7 s | warnings: []
mi(x, y, window_size=3), white noise in time | exact 0.623 | estimate 0.664 | ratio 1.07 | 5 s | warnings: []
"""
import time
import warnings

import numpy as np

import neural_mi as nmi

N = 5000
QUIET = dict(seed=0, show_progress=False, device='cpu')


def pair(rho, channels, seed=0, n=N):
    """X and Y with `channels` independent channels each, and the correlation `rho` between channel i of both."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, channels))
    y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=(n, channels))
    return x, y, -0.5 * channels * np.log2(1 - rho ** 2)


def run(label, exact, call):
    start = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            r = call()
        except Exception as exc:
            print(f"{label} | exact {exact:.3f} | {type(exc).__name__}: {str(exc)[:140]}", flush=True)
            return None
    row = r.dataframe.iloc[0]
    estimate = float(row['estimate_mean'])
    error = f" +- {float(row['estimate_error']):.3f}" if 'estimate_error' in r.dataframe.columns and row['estimate_error'] == row['estimate_error'] else ''
    ratio = f"{estimate / exact:.2f}" if abs(exact) > 1e-9 else 'n/a'
    kinds = sorted({str(w.message).split('.')[0][:60] for w in caught})
    print(f"{label} | exact {exact:.3f} | estimate {estimate:.3f}{error} | ratio {ratio} | {time.time() - start:.0f} s | warnings: {kinds}", flush=True)
    return r


def main():
    print("Part 1 | nmi.mi(x, y) with the default settings")
    for rho, channels in ((0.5, 1), (0.9, 1), (0.5, 3), (0.9, 3), (0.5, 10)):
        x, y, exact = pair(rho, channels)
        run(f"rho {rho}, {channels} channel(s)", exact, lambda: nmi.mi(x, y, **QUIET))

    print("Part 2 | the six combinations of an estimator and a critic")
    for rho, channels in ((0.5, 1), (0.9, 3)):
        x, y, exact = pair(rho, channels)
        for estimator in ('infonce', 'smile'):
            for critic in ('separable', 'hybrid', 'concat'):
                run(f"rho {rho}, {channels} channel(s), Estimator('{estimator}'), Model(critic='{critic}')", exact,
                    lambda: nmi.mi(x, y, estimator=nmi.Estimator(estimator), model=nmi.Model(critic=critic), **QUIET))

    print("Part 3 | nmi.mi(x, y, rigorous=True)")
    for rho, channels in ((0.5, 1), (0.9, 3)):
        x, y, exact = pair(rho, channels)
        run(f"rho {rho}, {channels} channel(s), rigorous=True", exact, lambda: nmi.mi(x, y, rigorous=True, n_workers=4, **QUIET))
    x, y, exact = pair(0.5, 1)
    run("rho 0.5, 1 channel, window_size=3, rigorous=True", 3 * exact, lambda: nmi.mi(x, y, window_size=3, rigorous=True, n_workers=4, **QUIET))

    print("Part 4 | other functions with the default settings")
    rng = np.random.default_rng(1)
    x = rng.normal(size=(N, 1))
    w = rng.normal(size=(N, 1))
    y_sum = x + w + 0.5 * rng.normal(size=(N, 1))                    # I(X;Y|W) = 0.5 log2(1 + 1 / 0.25)
    run("conditional_mi(x, y, given=w), y = x + w + noise", 0.5 * np.log2(1 + 1 / 0.25), lambda: nmi.conditional_mi(x, y_sum, given=w, **QUIET))
    y_chain = w + 0.5 * rng.normal(size=(N, 1))
    x_chain = w + 0.5 * rng.normal(size=(N, 1))                      # X and Y depend on W only
    run("conditional_mi(x, y, given=w), x and y depend on w only", 0.0, lambda: nmi.conditional_mi(x_chain, y_chain, given=w, **QUIET))
    source = rng.normal(size=(N, 1))
    target = np.zeros((N, 1))
    target[1:] = 0.9 * source[:-1] + 0.5 * rng.normal(size=(N - 1, 1))  # the target is the source one step earlier, plus noise
    run("transfer_entropy(source, target, history_window=1)", 0.5 * np.log2(1 + 0.81 / 0.25),
        lambda: nmi.transfer_entropy(source=source, target=target, history_window=1, **QUIET))
    run("transfer_entropy in the other direction", 0.0, lambda: nmi.transfer_entropy(source=target, target=source, history_window=1, **QUIET))
    ar = np.zeros((N, 1))
    noise = rng.normal(size=(N, 1))
    for i in range(1, N):
        ar[i] = 0.8 * ar[i - 1] + noise[i]
    run("active_information_storage(x, history_window=1), AR(1) with 0.8", -0.5 * np.log2(1 - 0.64),
        lambda: nmi.active_information_storage(ar, history_window=1, **QUIET))
    x1, y1, exact1 = pair(0.5, 1)
    run("mi(x, y, window_size=3), white noise in time", 3 * exact1, lambda: nmi.mi(x1, y1, window_size=3, **QUIET))


if __name__ == '__main__':
    main()
