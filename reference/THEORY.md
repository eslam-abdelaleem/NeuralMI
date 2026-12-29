# Theory

This page explains what NeuralMI estimates and why its estimators behave as they do. [USING.md](USING.md) shows the calls. [PARAMETERS.md](PARAMETERS.md) lists every setting.

## Contents

- [Estimating mutual information with a critic](#estimating-mutual-information-with-a-critic): [InfoNCE](#infonce), [SMILE](#smile)
- [Estimating mutual information from neighbours (KSG)](#estimating-mutual-information-from-neighbours-ksg)
- [The reported number](#the-reported-number): [finite-sampling bias](#finite-sampling-bias), [correcting it](#correcting-it), [the spread over repeats](#the-spread-over-repeats), [the permutation null](#the-permutation-null), [amplification](#amplification), [the encoder of a difference](#the-encoder-of-a-difference)
- [Quantities and units](#quantities-and-units): [what the number is per](#what-the-number-is-per), [rates](#getting-a-rate), [silent windows](#silent-windows), [temporal information quantities](#temporal-information-quantities), [interaction information](#interaction-information)
- [The dimension that carries the shared information](#the-dimension-that-carries-the-shared-information)
- [Spike-timing precision](#spike-timing-precision)
- [Regularised objectives](#regularised-objectives)

---

## Estimating mutual information with a critic

The mutual information between $X$ and $Y$ is the Kullback-Leibler divergence between their joint distribution and the product of their marginals:

$$
I(X; Y) = \int p(x, y) \log \frac{p(x, y)}{p(x)p(y)} \, dx \, dy
$$

Computing it directly requires the distributions, but these are unknown for high-dimensional continuous data. Binning and kernel density estimates fail as the dimension grows.

Neural estimators avoid the densities. They train a network, called the *critic* $f(x, y)$, to tell pairs that occurred together from pairs that combine different samples of the same batch, that is $(x_i, y_i)$ from $(x_i, y_j)$. Training the critic tightens the variational lower bound into which its scores enter ([Poole et al., 2019](https://proceedings.mlr.press/v97/poole19a.html)). The bounds differ in how they trade bias against variance.

### InfoNCE

InfoNCE ([van den Oord et al., 2018](https://arxiv.org/abs/1807.03748)) is the default estimator:

$$
I(X;Y) \ge \mathbb{E}\left[ f(x,y) - \log\left(\frac{1}{N}\sum_{j=1}^N e^{f(x,y_j)}\right) \right]
$$

For each true pair, the bound measures how well the critic picks out the real partner $y$ of $x$ from $N$ candidates. Its estimates vary little from run to run.

The bound can never exceed $\log N$ for $N$ evaluation samples. Any distribution-free, high-confidence lower bound on MI from $N$ samples is limited to order $\log N$ ([McAllester and Stratos, 2020](https://proceedings.mlr.press/v108/mcallester20a.html)). The reported values are evaluated on `train_eval_rows` training samples and `test_eval_rows` held-out samples. The held-out rows are drawn once and scored at every epoch. A subset larger than `max_eval_rows` is evaluated in blocks of at most that size. The library averages the values of the blocks. Each block is an ordinary evaluation with its own rows as negatives, so the average keeps the bound and the ceiling of one block and gains the precision of all the rows. For weak dependence, a block of $B$ rows gives a value below that of an evaluation on all $N$ rows by about $\chi^2(1/B - 1/N)/2$ nats. Here $\chi^2 \approx 2I$ is the chi-square divergence of the joint distribution from the product of the marginals.

During training, $N$ is the batch size. It shapes the gradients but does not cap the reported value. A short recording, a large `window_size` or a small held-out fraction all reduce $N$. In a sweep over `window_size`, the ceiling falls because fewer windows fit in the recording. The windowed MI grows with the window at the same time, so the estimate and the ceiling approach each other. `repeats` reports the ceiling of each side (`train_mi_ceiling`, `test_mi_ceiling`) and the fraction of it that the value reached (`train_ceiling_fraction`, `test_ceiling_fraction`).

### SMILE

SMILE ([Song and Ermon, 2020](https://arxiv.org/abs/1910.06222)) trains the critic on the Jensen-Shannon bound and estimates the MI through the Donsker-Varadhan representation that MINE ([Belghazi et al., 2018](https://proceedings.mlr.press/v80/belghazi18a.html)) uses. In the normalising term, the scores $f(x, y')$ of the pairs that combine different samples are clipped to $[-\tau, \tau]$, so the estimate is

$$
\hat{I}_{\text{SMILE}} = \mathbb{E}\left[ f(x,y) \right] - \log \mathbb{E}\left[ e^{\text{clip}(f(x,y'), \tau)} \right].
$$

SMILE has a lower variance than MINE because clipping prevents a few large scores from dominating the normalising term. Unlike InfoNCE, SMILE has no $\log N$ ceiling, so its bias at large MI is lower, but its variance is higher. The clip lowers the normalising term, so SMILE is no lower bound. Its value can lie above the information at large MI, also with the best critic and on new rows. In a test with the exact scores of 20 pairs of Gaussian channels and 600 rows, SMILE gave 7.6 bits for 7 bits and 11.4 bits for 10 bits. InfoNCE gave 6.3 and 7.9 bits. A clip below the default $\tau = 5$ lowers the variance but can raise the bias.

:::{admonition} Choosing
:class: tip

InfoNCE is the general-purpose choice. SMILE suits a true MI that may be large compared with the log of the evaluation size.
:::

:::{admonition} References
:class: note

- Aaron van den Oord, Yazhe Li and Oriol Vinyals. Representation learning with contrastive predictive coding. arXiv:1807.03748, 2018. [arxiv.org/abs/1807.03748](https://arxiv.org/abs/1807.03748)
- Ben Poole, Sherjil Ozair, Aaron van den Oord, Alex Alemi and George Tucker. On variational bounds of mutual information. *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97:5171-5180, 2019. [proceedings.mlr.press/v97/poole19a](https://proceedings.mlr.press/v97/poole19a.html)
- David McAllester and Karl Stratos. Formal limitations on the measurement of mutual information. *Proceedings of the 23rd International Conference on Artificial Intelligence and Statistics*, PMLR 108:875-884, 2020. [proceedings.mlr.press/v108/mcallester20a](https://proceedings.mlr.press/v108/mcallester20a.html)
- Jiaming Song and Stefano Ermon. Understanding the limitations of variational mutual information estimators. *International Conference on Learning Representations*, 2020. [arxiv.org/abs/1910.06222](https://arxiv.org/abs/1910.06222)
- Mohamed Ishmael Belghazi, Aristide Baratin, Sai Rajeswar, Sherjil Ozair, Yoshua Bengio, Aaron Courville and R Devon Hjelm. Mutual information neural estimation. *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80:531-540, 2018. [proceedings.mlr.press/v80/belghazi18a](https://proceedings.mlr.press/v80/belghazi18a.html)
- Eslam Abdelaleem, K. Michael Martini and Ilya Nemenman. Accurate estimation of mutual information in high dimensional data. arXiv:2506.00330, 2025. [arxiv.org/abs/2506.00330](https://arxiv.org/abs/2506.00330)
:::

---

## Estimating mutual information from neighbours (KSG)

`nmi.Estimator('ksg')` trains no critic. Instead, the Kraskov-Stögbauer-Grassberger estimator measures the information from the distances between rows. For each row $i$, it finds the distance $\epsilon_i$ to the $k$-th nearest neighbour of the row in the joint space of $X$ and $Y$ under the max norm. It then counts the rows strictly closer than $\epsilon_i$ in each marginal space ($n_x(i)$ and $n_y(i)$):

$$
\hat I(X;Y) = \psi(k) + \psi(N) - \left\langle \psi(n_x + 1) + \psi(n_y + 1) \right\rangle,
$$

where $\psi$ is the digamma function and $\langle\cdot\rangle$ is the mean over rows. The joint neighbour sets one length scale for all three density estimates, so most of their biases cancel. KSG is accurate in a few dimensions. It comes out too low when the information is large or the dimension high, because the $k$-th neighbour is then far away and the counts are no longer local. Each count is at least $k - 1$, so the estimate cannot exceed $\psi(N) - \psi(k)$. A small `k` makes the estimate noisier, while a large `k` makes it less local. The implementation was checked against `bmi` (Czyż et al., 2023), JIDT (Lizier, 2014) and scikit-learn's `mutual_info_regression`. It returns the value of `mutual_info_regression` with `gaussianize=False` and `exclusion_window=0`.

### The conditional form

Frenzel and Pompe (2007) estimate $I(X;Y \mid Z)$ from one neighbour search in the space of all three variables,

$$
\hat I(X;Y \mid Z) = \psi(k) - \left\langle \psi(n_{xz} + 1) + \psi(n_{yz} + 1) - \psi(n_z + 1) \right\rangle,
$$

so the terms share one length scale and their biases cancel inside the estimate. Conditional MI, transfer entropy and the quantities built on them use this estimate. The joint term is $\hat I(Z;Y) + \hat I(X;Y \mid Z)$ and the conditioning term is $\hat I(Z;Y)$ on the same rows. Their difference is therefore the conditional estimate itself, so the [amplification](#amplification) of separately trained terms does not apply. The Gaussian estimator builds the two terms in the same way, from the covariance of the rows. Interaction information becomes the difference of two estimates, $\hat I(W;Y \mid X) - \hat I(W;Y)$.

### Preparing the rows

With the default `gaussianize=True`, each value is replaced by the standard normal quantile of its rank in its column (Holmes and Nemenman, 2019). Equal values have no order, so noise sets the order of their ranks. The noise changes no other rank. A monotone change of one column therefore leaves the estimate unchanged at a given `exclusion_window`, as it leaves the information unchanged. A single value far from the others changes the estimate very little for the same reason. KSG is also less biased on the resulting Gaussian marginals than on skewed or heavy-tailed ones. With `gaussianize=False`, each column is scaled to unit variance and every value gets noise of $10^{-8}$ standard deviations. The noise comes from a seeded generator, so a seeded call is reproducible. The last bit of a quantile can differ between two machines and change a few neighbours, so the numbers of a seeded call are the same on one machine and can differ between two machines.

### Rows of a time series

Rows that are close in time resemble each other. The nearest neighbours of a row can then be its own neighbours in time, so their resemblance looks like dependence between $X$ and $Y$. Rows up to `exclusion_window` steps apart are never counted as neighbours (Theiler, 1986). $\psi(N)$ then becomes the mean of $\psi(M_i + 1)$, where $M_i$ is the number of rows that row $i$ may count. `exclusion_window='auto'` uses the autocorrelation time of the rows. This is the first lag at which the autocorrelation of the columns, averaged over the columns, falls below $1/e$, minus one. Independent rows give 0. A column with one value in every row has no autocorrelation, so it takes no part in the average. Rows in which no column varies also give 0. The rule assumes that the rows are in time order. In one test with two independent first-order autoregressive series (coefficient 0.98, 5000 rows), the estimate was clearly above zero without the exclusion window and close to zero with it. A recording that spans few autocorrelation times contains few independent rows, so the estimate is noisy whatever the window.

### Spread and bias

With the default `gaussianize=True`, KSG is deterministic on rows without equal values in a column, so repeats of one call on such rows return the same value. Each repeat orders equal values with noise of its own, so repeats on rows with equal values can differ. With `gaussianize=False` every value gets noise, so repeats can differ on any rows. `rigorous=True` estimates on $\gamma$ disjoint subsets of the rows and extrapolates in $1/N$. This gives both the spread and the bias correction. Holmes and Nemenman (2019) use such subsets to obtain error bars for KSG. The permutation test works as for the critic estimators.

:::{admonition} Choosing
:class: tip

KSG suits variables of up to about ten dimensions, where it is also a useful check on the critic estimators. In tens or hundreds of dimensions its bias dominates. A critic first learns a low-dimensional embedding, so it is then the better choice. Tutorial 01 shows both estimators on 500 channels that carry 10 shared dimensions.
:::

:::{admonition} References
:class: note

- Alexander Kraskov, Harald Stögbauer and Peter Grassberger. Estimating mutual information. *Physical Review E* 69, 066138, 2004. [doi.org/10.1103/PhysRevE.69.066138](https://doi.org/10.1103/PhysRevE.69.066138)
- Stefan Frenzel and Bernd Pompe. Partial mutual information for coupling analysis of multivariate time series. *Physical Review Letters* 99, 204101, 2007. [doi.org/10.1103/PhysRevLett.99.204101](https://doi.org/10.1103/PhysRevLett.99.204101)
- Caroline M. Holmes and Ilya Nemenman. Estimation of mutual information for real-valued data with error bars and controlled bias. *Physical Review E* 100, 022404, 2019. [arxiv.org/abs/1903.09280](https://arxiv.org/abs/1903.09280)
- James Theiler. Spurious dimension from correlation algorithms applied to limited time-series data. *Physical Review A* 34, 2427, 1986. [doi.org/10.1103/PhysRevA.34.2427](https://doi.org/10.1103/PhysRevA.34.2427)
- Shuyang Gao, Greg Ver Steeg and Aram Galstyan. Efficient estimation of mutual information for strongly dependent variables. *Proceedings of the 18th International Conference on Artificial Intelligence and Statistics*, PMLR 38:277-286, 2015. [proceedings.mlr.press/v38/gao15](https://proceedings.mlr.press/v38/gao15.html)
- Paweł Czyż, Frederic Grabowski, Julia E. Vogt, Niko Beerenwinkel and Alexander Marx. Beyond normal: on the evaluation of mutual information estimators. *Advances in Neural Information Processing Systems* 36, 2023. [arxiv.org/abs/2306.11078](https://arxiv.org/abs/2306.11078)
- Joseph T. Lizier. JIDT: an information-theoretic toolkit for studying the dynamics of complex systems. *Frontiers in Robotics and AI* 1:11, 2014. [doi.org/10.3389/frobt.2014.00011](https://doi.org/10.3389/frobt.2014.00011)
:::

---

## The reported number

A training run splits the samples into a training set and a held-out set. It evaluates the MI on the held-out set at every epoch, smooths this curve and picks the earliest epoch at the top of the curve. The critic's weights at that epoch are then evaluated on the training samples to give `estimate`. The held-out value at the same epoch is `test_mi` in `repeats`. With `Evaluation(peak_fraction=...)` below 1 the estimate can come from an earlier epoch. `test_mi` stays the value at the epoch picked here.

The library picks the earliest epoch at the top of the curve rather than the maximum, because the held-out curve is noisy. On a curve that rises and falls, the two agree. On a plateau, the maximum is the epoch at which the noise happens to be largest. This epoch often lies many epochs into a stretch in which the network no longer improves on the held-out data and only fits its training rows further. This further fitting raises the training value. The library measures the noise of the curve from the curve itself, as the size of its changes between epochs once smooth trends are removed. It uses only the raw curve up to the maximum of the smoothed curve, together with the later epochs that enter the smoothed value at the maximum. The smoothing settings set how many these are. Past its top, a curve falls as the network fits its training rows and grows noisier as it falls. Counting this fall as noise would move the picked epoch earlier, by an amount that grows with the length of training. The level of the top is the median of the smoothed values within twice the noise of the maximum. The library picks the first epoch whose smoothed value comes within half the noise of this level (`epoch_selection_method='plateau_start'`). With `'peak'`, it picks the maximum instead. `curve_diagnosis` reports when the curve cannot support this choice: a top that does not stand clearly above the noise, a curve that is still rising when training ends, or a top reached so early that the smoothing window at the top still covers the first epoch. These thresholds were set on simulated curves of known shape. The noise that a top must clear also includes the sampling error of the held-out rows, counted as 3 standard errors ($\sqrt{2I/N}$ for $I$ nats on $N$ rows). Every epoch scores the same rows, so this error moves the whole curve together and never shows in the changes from epoch to epoch. A network that learned nothing can therefore give a flat curve a little above zero. The epochs whose smoothed held-out value lies within `band_within_se` standard errors of the maximum form the top of the curve (the *band* in the code). On the held-out rows these epochs are indistinguishable, so the band shows how precisely those rows determine the estimate. The library evaluates the training value at the first and the last epoch of the band on the same rows. `band_train_mi_low` and `band_train_mi_high` keep the lower and the higher of these two values. The curve is diagnosed `'flat_top'` when they differ by more than `flat_top_change_fraction` of the estimate. `band_within_se` and `flat_top_change_fraction` are settings of `Evaluation(...)`.

The held-out curve plays the part that the choice of a bandwidth plays in kernel density estimation. The critic can fit ever finer structure in the training rows, while the held-out rows set the scale of structure that the data support. The MI is a property of the dataset. Once the held-out curve has fixed the epoch, the library therefore evaluates the MI on the training rows, because they are the larger sample ([Abdelaleem et al., 2025a](https://arxiv.org/abs/2506.00330)). Evaluating on more rows also raises the $\log N$ ceiling of the estimate and lowers its variance. The rigorous correction (`rigorous=True`) extrapolates the same training values, so every analysis reports the same kind of number.

At the picked epoch, the training value and the held-out value differ. The difference widens as the data shrink, because a critic of fixed capacity fits a small training set more easily. The reported value can therefore be slightly above the true one. Under a blocked split, the difference neither shrinks when consecutive windows stop overlapping nor changes as the correlation time varies over more than an order of magnitude. The reported numbers come from separate computations (the smoothed curve, the picked epoch and the final evaluation on the training rows), so they need not agree exactly.

A quantity that cannot be negative is never reported below zero. A network's value is reported as 0 when its held-out MI never rose above zero or when its training value at the picked epoch came out negative. A conditional MI or transfer entropy formed from two networks, an extrapolated value of the rigorous correction and a point of a precision curve are reported as 0 when they come out negative. So is a plain estimate of an estimator that trains no network, such as KSG. The library warns in every case. It keeps the measured value in `repeats`, under `train_mi_raw` for a network and under `estimate_raw` or `estimate_reverse_raw` otherwise. Interaction information is signed and is reported as measured. An average over repeats of a single network treats a value reported as 0 as a run that produced nothing and leaves it out. A repeat of a combination or of a fit is a measurement whatever its sign, so the average of such repeats uses the measured value of every repeat ([the spread over repeats](#the-spread-over-repeats)).

A quantity combined from separately trained networks takes the value of each term from the training and held-out values of that term's network, repeat by repeat. A held-out value more than 3 of its standard errors above zero ($\sqrt{2I/N}$ for $I$ nats on $N$ held-out rows) shows that the network learned something. A network that learned nothing enters the combination as 0. Either its held-out value never rose above zero, or its training value came out negative while its held-out value stayed within noise of zero. For a term that is zero, such as $I(X;Y)$ in a purely synergistic interaction, 0 is the correct value. It is also the value that a network gives when it misses a term that is not zero. Nothing else shows such a miss, because a difference with one term at 0 has an amplification factor of 1. The library therefore warns and names the term. A network whose training value came out negative while its held-out value stood clearly above zero gives two values that contradict each other, so its term has no value. The term of a network that failed to train has no value as well. The repeat then has no value either. It is NaN in `repeats` (with the term named in `failed_term`), counted in `n_failed_repeats` and left out of the mean and the spread. Setting such a term to 0 would report the other terms alone, as though the term were zero.

### Finite-sampling bias

Any estimate from $N$ samples carries a bias that depends on $N$. The classical limited-sampling bias makes finite samples look more dependent than the source and inflates the estimate. A variational lower bound whose critic learned from little data comes out too low instead. Which effect dominates depends on the regime. In both cases, the bias shrinks with the sample size:

$$
I_{\text{estimated}}(N) \approx I_{\text{true}} + \frac{a}{N} + O\left(\frac{1}{N^2}\right)
$$

The estimate is therefore approximately linear in $1/N$, so fitting a line in $1/N$ removes the trend. [Strong et al. (1998)](https://doi.org/10.1103/PhysRevLett.80.197) used such an extrapolation in $1/N$ to remove the bias of plug-in estimates of the entropy of spike trains.

### Correcting it

The rigorous correction (`rigorous=True`) computes the estimate on disjoint subsets of several sizes and extrapolates it to infinite data ([Abdelaleem et al., 2025a](https://arxiv.org/abs/2506.00330)). [Holmes and Nemenman (2019)](https://doi.org/10.1103/PhysRevE.100.022404) use such subsets to obtain error bars for KSG.

1. At $\gamma = 1$ the whole dataset is one chunk. Each larger $\gamma$ cuts it into $\gamma$ chunks that do not overlap and are estimated on their own. The estimate on each chunk is a *rung* of the resulting *ladder*.
2. Substituting $N_{\text{chunk}} = N/\gamma$ into the bias formula gives the linear relation $I_{\text{estimated}} \approx I_{\text{true}} + \frac{a}{N}\,\gamma$. A weighted linear regression of the estimates against $\gamma$ fits this relation.
3. The fit is extrapolated to the limit of infinitely large chunks at $\gamma = 0$. The intercept is the corrected estimate. Its prediction interval gives `estimate_prediction_error`. Its confidence interval gives `estimate_error`.

The relation is only approximately linear, because at large $\gamma$ the chunks are so small that finite-sample effects and under-fitted networks make it curve. The fit therefore starts from a quadratic in $\gamma$ and drops the largest values of $\gamma$ until the quadratic term's t-statistic $|a_2| / \mathrm{SE}(a_2)$ falls below `max_fit_curvature_t` (default 2.0, roughly the 5% two-sided level). The remaining points give the final regression. A search that reaches `min_fit_points` with the trend still curved stops there and sets `is_linear` to `False`.

The fit leaves out a rung reported as 0, that is, a chunk whose networks learned nothing that generalises ([the reported number](#the-reported-number)). It counts such a rung in `n_zero_chunks` as a failed chunk that produced nothing. A rung without a value (NaN) is treated the same way. Its chunk has too few rows for the estimator, its network failed to train, or a term of a difference has no value on its chunk. The fit also leaves out a rung whose network's held-out curve does not rise clearly above its own noise and counts it in `n_unresolved_chunks`. Such an unresolved rung carries no information about the dependence. The checks of the fit cannot catch it either, because noise hides curvature. On one ladder whose deep chunks were too small for their networks, a line through every rung passed all the checks and extrapolated far from the true value. For a difference, the rung is left out when its joint term is unresolved. The joint term is the one whose inputs include every variable of the other terms. Only this term is checked, since a smaller term may be unresolved simply because its true value is zero. A rung of a difference enters the fit with its signed measured value, even when this value is negative, because leaving out the negative rungs of a small difference would push its fit up. A value of $\gamma$ that loses `max_failed_fraction` or more of its rungs for either reason is dropped together with its remaining rungs. Its chunks are too small for the quantity, so the rungs that it keeps are those that happened to succeed. The values of networks that happened to learn are too high for their chunk size and would tilt the line. `min_fit_points` then sets how many values of $\gamma$ must remain. The fit warns about both kinds of left-out rung and about every value of $\gamma$ that it drops. A ladder with fewer than two values of $\gamma$ left reports NaN, or 0 when every rung produced nothing.

A fit is reliable when it used at least `min_fit_points` values of $\gamma$, found a linear region and does not move by more than `warn_leverage_above` when the $\gamma = 1$ points are left out. It must also use no $\gamma$ whose estimates are at the ceiling of the estimator. For a difference, the estimates of the joint term count. The leave-one-out check tests whether the extrapolation depends on the full-data anchor, independently of the scale of the estimates. $R^2$ and the largest studentised residual are reported beside the fit but do not enter the test of reliability. $R^2$ depends on that scale. With many samples, the estimates at different values of $\gamma$ lie close together. The total variance is then small, so $R^2 = 1 - SS_\text{res}/SS_\text{tot}$ becomes small as well. The largest studentised residual depends on the number of the rungs, because a fit has one residual for each rung that it uses, up to 55 for the default range of $\gamma$. The largest of so many residuals often lies above `warn_residual_above` even when the fit is valid.

The extrapolation removes the part of the bias that changes with the sample size. Bias that is the same at every chunk size stays in the intercept. A flat slope shows that the estimate is stable over a range of $N$, but not that it is unbiased. Likewise, `estimate_error` shows how well the line is determined. A reliable fit with a small `estimate_error` has removed the part of the bias that depends on $N$, but it gives no bound on how far the intercept lies from the true value. The interval is also narrower than the spread of the estimate over new recordings. The chunks of every $\gamma$ are cut from the same rows, so their values share most of the error of this one recording, and the fit treats them as independent. In a test with Gaussian data (one and three pairs of channels, 800 and 1300 rows, the default `n_chunks`), the 68% interval contained the exact value in 41 to 53 of 100 recordings. The prediction interval of the fit (`estimate_prediction_error`) contained it in 68 to 73 of them. The summary and the figures therefore show the prediction interval.

### The spread over repeats

`estimate_mean` and `estimate_std` are the mean and the standard deviation of the result over repeats that retrain the networks from new initialisations on the same data. A repeat of a difference quantity, of a rigorous fit or of an estimator that trains no network is a measurement whatever its sign. A negative repeat is part of the spread of a small value around zero. Leaving it out would keep only the positive repeats, so the mean would come out too high. For these quantities, the summary averages the measured value of every repeat. It reports the mean as 0 when the mean is negative and keeps the measured mean as `estimate_raw_mean`. A repeat of a combination in which a term has no value ([the reported number](#the-reported-number)) has no value itself. It is counted in `n_failed_repeats` and left out. For a single network, a repeat reported as 0 learned nothing that generalises. Such a repeat is counted in `n_zero_repeats` and left out of both statistics, because among clearly positive repeats a zero is most likely a failed run. The result is 0 only when every repeat produced nothing. When every repeat is near zero, the quantity itself may be near zero. The repeats share their data, so the spread shows nothing about how the estimate would change on a new recording. It is not an interval on the population value. For the same reason, the intervals of rigorous repeats cannot be combined into one.

The spread is the most direct test of whether a value is resolved at all. A quantity whose spread over repeats exceeds its own value is not distinguishable from zero at that sample size. The spread of a difference quantity is the spread of the differences computed in each repeat.

### The permutation null

A permutation test checks whether the observed value could arise with no dependence between X and Y. Each null trial reruns the whole call with X moved in time and everything else in place. A circular shift moves X by one random offset with wrap-around. The offset lies at least 10% of the length of the recording away from zero in either direction, so no trial leaves X nearly aligned with Y. A block shuffle cuts X into blocks as long as the span of one row and reorders the blocks, so rows that share samples move together. Y and W keep their temporal structure. X keeps all of its structure under a circular shift, apart from the one seam. Under a block shuffle it keeps the structure within a block and loses the structure across the blocks. A block should therefore be longer than the time over which X resembles itself. Two unrelated slow signals whose rows are single samples give blocks of one sample. In 250 such pairs (autoregressive signals with the coefficient 0.95 and 900 samples) the block shuffle gave a p-value of at most 0.05 in 67% of the pairs, and the circular shift did so in 10% of them. A spike population moves as a whole, so the structure among its neurons is kept.

The p-value of an observed value against $n$ null trials is

$$
p = \frac{1 + \#\{\text{null} \geq \text{observed}\}}{1 + n},
$$

so the smallest p-value that $n$ trials can give is $1/(n+1)$. A small p-value shows that dependence exists at that resolution, but not how large it is.

The null trials of a quantity that cannot be negative collect at exactly zero, because no value of such a quantity is reported below zero ([the reported number](#the-reported-number)). The p-value compares the observed value with the trials on this same scale. With one repeat per value, setting negatives to 0 leaves the p-value unchanged whenever the observed value is positive and makes it 1 when the observed value is 0. `null_distribution_raw` keeps the measured values and so shows the shape of the null distribution. With the correction for the number of samples, a trial can end without a value of $\gamma$ in its fit, because too few of its chunks resolve a dependence. Such a trial counts as 0, because its signals were moved so that they share no information. A trial of several repeats counts as 0 when every repeat ends in this way. Otherwise its value is the mean over the repeats with a value, as for the observed estimate.

### Amplification

The conditional quantities combine separately trained estimates into a result that is often small compared with them:

$$
\begin{aligned}
I(X;Y \mid W) &= I(X,W;Y) - I(W;Y) \\
\mathrm{TE}_{X\to Y} &= I(X_{past}, Y_{past}; Y_0) - I(Y_{past}; Y_0) \\
II &= I(X,W;Y) - I(X;Y) - I(W;Y)
\end{aligned}
$$

Subtracting two similar numbers cancels most of the signal and none of the error. `error_amplification` is the condition number of the combination:

$$
\text{amp} = \frac{\sum_i |t_i|}{|\text{result}|},
$$

For two terms, it is $(|t_1| + |t_2|) / |t_1 - t_2|$. If the errors of the terms are independent, a relative error $\epsilon$ on each term becomes roughly $\text{amp}\,\epsilon$ on the result. The library trains the terms of a difference on the same rows, so part of their errors is shared and cancels in the subtraction. The error of the result is then smaller than $\text{amp}\,\epsilon$.

| factor | meaning |
|---|---|
| about 1 | little cancels, so the errors of the terms pass through at their own size |
| 2 to 10 | ordinary. Report the terms beside the result. |
| 10 or more | the result is a small residual of large, similar numbers, so an error of 1% in a term becomes 10% or more. The library warns. |
| infinite | the result is exactly zero |

The factor grows without bound as the result approaches zero. It is therefore largest when W explains X away, yet a conditional analysis is usually run to support exactly this conclusion:

| $I(X,W;Y)$ | $I(W;Y)$ | $I(X;Y \mid W)$ | amplification |
|---|---|---|---|
| 0.767 | 0.200 | 0.567 | 1.7 |
| 0.767 | 0.600 | 0.167 | 8.2 |
| 0.767 | 0.700 | 0.067 | 21.8 |
| 0.767 | 0.760 | 0.007 | 206.4 |

A negative estimate of a quantity that cannot be negative is usually explained by a large factor. At a factor of 300, the terms would need an accuracy better than 0.3% to fix the sign, so a true value near zero is the more likely explanation. A negative estimate at a factor near 1 means that the joint term came out below the term that it contains by more than noise explains. One of the two networks then learned too little, most often the joint network because its input is larger. Either way, the value is reported as 0 ([the reported number](#the-reported-number)).

The estimate $\text{amp}\,\epsilon$ assumes that the errors of the terms are independent or aligned. The terms come from the same estimator on the same data with the same architecture, so part of their bias is shared and cancels. The factor is therefore a bound on the damage more than a prediction of it. One effect works in the other direction. The joint term is the largest term and reaches the InfoNCE ceiling first. A saturated joint term biases the difference toward zero, so any small value should be reported together with `test_ceiling_fraction` of the joint network (in `details[config_id]['trainings']`). The factor shows how fragile the arithmetic is. Whether the result is distinguishable from zero is settled by the spread over repeats or by a permutation test.

### The encoder of a difference

Only the errors that the two terms make in the same way cancel in the subtraction. Both terms must learn what the conditioning set $C$ says about $Y$. The joint term must also learn what the rest of X (called $A$) adds. Every term of a difference therefore encodes X with one branch per part of X, followed by one small MLP head (`BranchedEncoder`). The joint term has a branch for $A$ and one for $C$, while the conditioning term has a branch for $C$ alone. Each branch is the encoder of the call. The joint term takes X as the pair $(A, C)$, so each branch receives its own part, with the channels and the window length of that part. $C$ passes through a branch and then the head in both terms, so its path is the same in both. Each term has its own weights and training, with its epoch picked from its own held-out curve. The terms share their architecture and their rows. In a pilot, sharing the encoder of $C$ between the terms or training them on one loss did not improve on this.

Two simpler forms do worse.

- **One encoder over all of X** mixes $C$ with $A$ from the first layer. The joint term then learns the part of $C$ differently from the conditioning term and reaches its picked epoch later. By then, the network has fitted noise in the inputs from $A$ on the training rows. In a test of transfer entropy on linear-Gaussian data with 64 source neurons over 10 bins of history and $2\times10^5$ samples, one encoder gave a clear transfer from sources shifted in time, where the transfer is zero. It also could not distinguish a small true transfer from this spurious one. With branches, the shifted sources gave values near zero.
- **Branches in the joint term only**, with a bare encoder in the conditioning term, make the path of $C$ one head deeper in the joint term than in the conditioning term. In a test with W a copy of X, where the two terms are equal, one-layer encoders on a small spike data set gave $I(X,W;Y)$ several times above $I(W;Y)$. With the head in both terms, the two values came close.

In a test of conditional MI on independent rows (10 channels each for X, Y and W, $2\times10^4$ rows, 10 recordings), branches recovered the exact value on average and gave values near zero with X shuffled. One encoder gave values that were too high in both cases. The transfer from the 64 aligned sources still came out too high with branches, as it did with one encoder, because an MLP over all 640 source inputs fits the training rows. In a pilot, one small readout applied to every lag brought the value closer to the true one.

---

## Quantities and units

### What the number is per

On data without a windowing processor, every reported value is per joint observation $(x_i, y_i)$. On windowed data, it is the per-window quantity $I(X_{1:w}; Y_{1:w})$ for windows of $w$ samples. Dividing this quantity by $w$ does not give a rate.

The windowed MI cannot fall as the window grows, because a longer window contains the samples of a shorter one with the same start and MI never decreases when more variables are observed on either side. Going from $w$ to $w + 1$ gives $I_{w+1} \ge I_w$ in two steps. A sweep over `window_size` whose raw values rise and then fall therefore shows an artefact of the estimation. The usual causes are a ceiling that falls as fewer windows fit in the recording ([InfoNCE](#infonce)) and an embedding of fixed capacity that can no longer keep up with the growing input.

Extensivity is a separate and stronger claim. It states that the curve rises linearly as $I_w = \bar{I}w + b$ once $w$ exceeds the dependence timescale of the two processes. Below that timescale, the curve still bends. The rate $\bar{I}$ is the slope of the linear part. The offset $b$ is the subextensive part of the block MI. Writing each block entropy as its rate times $w$ plus an excess entropy ([temporal information quantities](#temporal-information-quantities)) gives $b = E_X + E_Y - E_{XY}$, where $E_X$, $E_Y$ and $E_{XY}$ are the excess entropies of X, of Y and of the pair. Each of them is non-negative, but their combination can take either sign. For example, with independent $X_t$ and $Y_t = X_{t-1} + \nu_t$, the block MI is exactly $(w-1)\,I(X_0; X_0 + \nu_1)$, because the first sample of Y pairs with an X outside the window. Here $b$ is negative.

A larger window generically gives a larger raw MI because it contains more data, whether or not the coupling changed. Windowed values at different window sizes are therefore not comparable as "how much X and Y share". A windowed value quoted without its window size cannot be interpreted.

A reported value is in one of these units:

| unit | where it comes from | comparable across |
|---|---|---|
| bits per observation | unwindowed data, one instant of X against one of Y | datasets of the same variables |
| bits per window | windowed data (it grows with the window by construction) | values at the same window size only |
| bits per step | a rate, from `mi_rate` or the slope of block MI | window sizes |
| a fraction of the target's entropy | a discrete target with $n$ levels (entropy $H = \log_2 n$ when the levels are equally occupied) | targets of different sizes |

"X and Y carry 3 bits" is a statement in bits per observation. It means that knowing Y removes on average 3 bits of uncertainty about X.

### Getting a rate

Dividing one windowed value by its duration does not give the rate, because $I_w = \bar{I}w + b$ with $b$ generally nonzero. The quotient contains a residual $b/w$ that changes with the window and takes the sign of $b$, so it can be too high or too low. The rate comes either from the direct per-step estimate of `mi_rate` ([temporal information quantities](#temporal-information-quantities)) or from the slope of the block MI against the window size over a suitable range of $w$. In this range, $w$ must be large enough for the curve to have straightened and small enough for the estimates to stay below the ceiling. When no range satisfies both conditions, the slope is unavailable on that recording, so `mi_rate` is the only route.

A sweep over the history length $h$ of `mi_rate` finds the lower end of that range. The chain-rule increments $I(X_{all}; Y_t \mid Y_{t-h:t-1})$ converge to $\bar{I}$ as $h$ grows. They settle once $h$ reaches the dependence timescale over which Y's own past still carries information about its present. Above that timescale, the block curve is linear. The autocorrelation time is a poorer substitute, because autocorrelation is a second-order measure. A process can have no autocorrelation at a lag where it has strong nonlinear dependence, so the autocorrelation time is only a lower bound on the timescale. [Fraser and Swinney (1986)](https://doi.org/10.1103/PhysRevA.33.1134) likewise found that the mutual information gives a better choice of the delay of an embedding than the autocorrelation does.

A conditioning term that is large compared with the rate makes the difference fragile. For a conditioning term $M$, the amplification factor is about $1 + 2M/\bar{I}$. On smooth, finely sampled signals, Y's own past predicts its present so well that $M$ is several nats. Filtering each process by an invertible filter of its own past leaves the rate unchanged, because the filtered and the original processes determine each other in the limit of long windows. An autoregressive filter fitted to each channel removes most of $M$. `Preprocessing(time_transform='ar')` applies this filter. Any quantity other than a rate changes under it, because the information between the filtered signals at finite windows is not the information between the original ones.

Dividing a per-step quantity by the bin width converts it to bits per second. Transfer entropy, instantaneous exchange, the directed information rate, active information storage and the MI rate are per step in this sense. Predictive and cross-predictive information have a $B$ group that spans a window, so they are per window. A rate quoted without its bin width cannot be interpreted.

### Silent windows

A spike window without spikes is dropped by default. Let $A = \mathbb{1}\{\text{window kept}\}$ indicate whether a window is kept. An empty spike window is a fixed all-zero vector, so

$$
I(X;Y) = I(A;Y) + p \, I(X;Y \mid A = 1),
$$

where $p$ is the fraction of windows kept. With silent windows dropped, the library estimates the last term, in bits per active window. With silent windows kept (`drop_empty_windows=False`), it estimates the left-hand side, in bits per window. Scaling by $p$ cannot convert between the two, because $I(A;Y)$ carries the information in whether the population is active at all. Two neurons that fall silent and fire together but have unrelated patterns while active carry almost no MI over the active windows, although they carry substantial MI overall. Keeping silent windows can therefore move an estimate up as well as down.

:::{admonition} References
:class: note

- S. P. Strong, Roland Koberle, Rob R. de Ruyter van Steveninck and William Bialek. Entropy and information in neural spike trains. *Physical Review Letters* 80, 197, 1998. [doi.org/10.1103/PhysRevLett.80.197](https://doi.org/10.1103/PhysRevLett.80.197)
- Caroline M. Holmes and Ilya Nemenman. Estimation of mutual information for real-valued data with error bars and controlled bias. *Physical Review E* 100, 022404, 2019. [doi.org/10.1103/PhysRevE.100.022404](https://doi.org/10.1103/PhysRevE.100.022404)
- Eslam Abdelaleem, K. Michael Martini and Ilya Nemenman. Accurate estimation of mutual information in high dimensional data. arXiv:2506.00330, 2025. [arxiv.org/abs/2506.00330](https://arxiv.org/abs/2506.00330)
- Andrew M. Fraser and Harry L. Swinney. Independent coordinates for strange attractors from mutual information. *Physical Review A* 33, 1134, 1986. [doi.org/10.1103/PhysRevA.33.1134](https://doi.org/10.1103/PhysRevA.33.1134)
- James P. Crutchfield and David P. Feldman. Regularities unseen, randomness observed: levels of entropy convergence. *Chaos* 13, 25-54, 2003. [pubs.aip.org](https://pubs.aip.org/aip/cha/article/13/1/25/510735/Regularities-unseen-randomness-observed-Levels-of)
- Pierre-Olivier Amblard and Olivier J. J. Michel. The relation between Granger causality and directed information theory: a review. *Entropy* 15, 113-143, 2013. [doi.org/10.3390/e15010113](https://doi.org/10.3390/e15010113)
:::

### Temporal information quantities

The quantities that describe how information is organised across time within one process or between two all reduce to

$$
\boxed{\;I(A; B \mid C) \;=\; I([A, C]\,;\, B) \;-\; I(C; B)\;}
$$

for a particular choice of which time offsets go into $A$, $B$ and $C$. With $X_{past} = X_{t-k:t-1}$, $X_{fut} = X_{t:t+k-1}$, $X_0 = X_t$ and the two-sided window $X_{all}(L) = X_{t-L:t+L}$ of half-width $L$, the quantities are:

| quantity | $A$ | $B$ | $C$ |
|---|---|---|---|
| instantaneous MI | $X_0$ | $Y_0$ | none |
| active information storage | $X_{past}$ | $X_0$ | none |
| predictive information | $X_{past}$ | $X_{fut}$ | none |
| cross-predictive information | $X_{past}$ | $Y_{fut}$ | none |
| block MI | $X_{1:w}$ | $Y_{1:w}$ | none |
| transfer entropy | $X_{past}$ | $Y_0$ | $Y_{past}$ |
| conditional transfer entropy | $X_{past}$ | $Y_0$ | $Y_{past}, W_{past}$ |
| MI rate | $X_{all}(L)$ | $Y_0$ | $Y_{past}(h)$ |
| instantaneous exchange | $X_0$ | $Y_0$ | $X_{past}, Y_{past}$ |
| directed information rate | $X_{past}, X_0$ | $Y_0$ | $Y_{past}$ |

In the formulas below, $k$ and $h$ are lengths of a past in steps. The argument `history_window` of each function sets them.

The first five have no conditioning set. Each of them is a single estimate of $I(A;B)$, so it is free of the [amplification](#amplification) that a difference carries. The literature defines these quantities in several ways that differ in formalism and in name. Which set of offsets fits depends on the question being asked.

**Instantaneous MI**, $I(X_0; Y_0)$, is the MI between two processes at matching time indices.

**Active information storage**, $\mathrm{AIS}_X = I(X_{past}(k); X_0)$, measures how much of the present value of a process is stored in its recent history rather than new ([Lizier et al., 2012](https://doi.org/10.1016/j.ins.2012.04.016)).

**Predictive information**, $I_{pred}(k) = I(X_{past}(k); X_{fut}(k))$, measures what a past says about its own future ([Bialek et al., 2001](https://direct.mit.edu/neco/article/13/11/2409/6472/Predictability-Complexity-and-Learning); [Palmer et al., 2015](https://doi.org/10.1073/pnas.1506855112)). By the monotonicity argument of [what the number is per](#what-the-number-is-per), a longer future can only reveal more about the past, so $I_{pred}(k) \ge \mathrm{AIS}_X$. Its limit as $k \to \infty$ is the excess entropy of the process ([Crutchfield and Feldman, 2003](https://pubs.aip.org/aip/cha/article/13/1/25/510735/Regularities-unseen-randomness-observed-Levels-of)). A sweep over $k$ finds this limit as the plateau of the curve. A curve that keeps climbing belongs to a process whose excess entropy is infinite. The growth law is then often the finding. [Bialek et al. (2001)](https://direct.mit.edu/neco/article/13/11/2409/6472/Predictability-Complexity-and-Learning) found that, as the observed past grows, the information that it carries about the whole future can stay finite, grow logarithmically or grow as a fractional power. When the series allows a model with finitely many parameters to be learned, this information grows logarithmically, with a coefficient that counts the parameters. Power-law growth is associated, for example, with learning a nonparametric model.

**Cross-predictive information**, $I(X_{past}(k); Y_{fut}(k))$, is the two-process version of predictive information. It measures how much a window of X's past tells about an equally long window of Y's future.

**Block MI**, $I(X_{1:w}; Y_{1:w})$, is what a windowed estimate computes. Its growth with $w$ is discussed under [what the number is per](#what-the-number-is-per).

**Transfer entropy**, $\mathrm{TE}_{X\to Y} = I(X_{past}; Y_0 \mid Y_{past})$, conditions on Y's past so that Y's own storage is not counted as something X transferred ([Schreiber, 2000](https://doi.org/10.1103/PhysRevLett.85.461)). A history that is too short leaves part of that storage uncontrolled and inflates the transfer, while a history that is too long enlarges the input of the critic and can cost accuracy. A sweep over `history_window` finds the plateau. A curve that is still changing at the longest history has not converged. For Gaussian variables, transfer entropy and Granger causality are equivalent up to a factor of 2 ([Barnett et al., 2009](https://doi.org/10.1103/PhysRevLett.103.238701)).

Transfer entropy measures the predictive information that a source adds under conditioning. This information mixes what the source provides on its own with what arises only from the source and the target's past together ([James et al., 2016](https://doi.org/10.1103/PhysRevLett.116.238701)). Transfer entropy therefore measures neither a causal effect nor an information flow in the sense that its name suggests.

**Conditional transfer entropy**, $\mathrm{TE}_{X\to Y \mid W} = I(X_{past}; Y_0 \mid Y_{past}, W_{past})$, adds the history of a third process to the conditioning set. It measures how much of X's apparent influence on Y remains once W's history is controlled for. When W removes most of it, the dependence likely passes through W.

**MI rate**, $I(X_{all}(L); Y_0 \mid Y_{past}(h))$, is the two-sided, per-step form of the information rate between X and Y ([Gelfand and Yaglom, 1959](https://doi.org/10.1090/trans2/012/09)). It measures how much X in a symmetric window around the present tells about Y's present once enough of Y's past is controlled for. The quantity is the joint limit $L \to \infty$ and $h \to \infty$. Too narrow an $L$ leaves signal out and always gives a value that is too low, since observing fewer variables never raises mutual information. The history can bias the value either way. For $f(h) = I(X_{-L:L}; Y_0 \mid Y_{-h:-1})$, the chain rule gives

$$
f(h) - f(h+1) = I(X_{-L:L}; Y_{-h-1} \mid Y_{-h:-1}) - I(X_{-L:L}; Y_{-h-1} \mid Y_{-h:0}),
$$

where both terms on the right are non-negative and either can be the larger. A history that is too short gives a value that is too high when Y's memory comes from what it shares with X. It can give a value that is too low when Y carries private memory that its own past would cancel. For example, with $Y = X + U$ and $U$ a slow noise independent of X, the value at $h = 0$ lies below the rate. A curve that has flattened along one window can therefore look converged at a wrong value that the other window sets. The estimate converges to the rate as both windows grow, so sweep one window, fix it past its knee and then sweep the other.

$X_{all}$ is two-sided because the MI rate is the chain-rule decomposition of the symmetric block MI. Its term at time $t$ conditions on the whole of X before and after $t$. Truncating X to its past gives the directed information rate below. The difference between the two is the reverse transfer entropy.

**Instantaneous exchange**, $I(X_0; Y_0 \mid X_{past}(k), Y_{past}(k))$, measures how much X and Y share at the same instant beyond what their separate pasts explain. It is the term that completes transfer entropy in the decomposition of directed information ([Amblard and Michel, 2009](https://arxiv.org/abs/0911.2873); [Amblard and Michel, 2014](https://arxiv.org/abs/1203.5572)). For Gaussian processes, it corresponds to the instantaneous linear feedback of [Geweke (1982)](https://doi.org/10.1080/01621459.1982.10477803), as [Amblard and Michel (2009)](https://arxiv.org/abs/0911.2873) show. Zero-lag coupling can be a nuisance, as with volume conduction in EEG. When a shared driver acts on both processes within one time step, however, the zero-lag coupling is the dependence itself. Which case holds is a property of the system. Instantaneous exchange is a difference of two estimates, so it inherits their [amplification](#amplification) when it is small.

**Directed information rate**, $I(X_{past}(k), X_0; Y_0 \mid Y_{past}(k))$, is everything that X's past and present together tell about Y's present beyond Y's own past. With unlimited pasts, it is the per-step term of the directed information of [Massey (1990)](https://www.isiweb.ee.ethz.ch/archive/massey_pub/pdf/BI532.pdf). One application of the chain rule to the $A$ group splits it exactly:

$$
I(X_{past}, X_0; Y_0 \mid Y_{past}) = I(X_{past}; Y_0 \mid Y_{past}) + I(X_0; Y_0 \mid Y_{past}, X_{past}).
$$

Adding the two estimated parts would carry the small, high-variance residual of transfer entropy into a better-behaved quantity. `directed_information_rate` therefore estimates the quantity from its own $A$, $B$ and $C$ and uses the decomposition only to check the result.

The MI rate, instantaneous exchange and the directed information rate have $A$ and $C$ groups of different lengths. Concatenating them would require zero-padding the shorter group and leave the network to learn to ignore the padding. The two groups instead enter the joint term as a pair, with one branch for each ([the encoder of a difference](#the-encoder-of-a-difference)).

#### Identities the catalogue satisfies

The chain rule splits what both histories tell about the next step of X into storage ([Lizier et al., 2012](https://doi.org/10.1016/j.ins.2012.04.016)) and transfer:

$$
I(X_{past}, Y_{past}; X_0) = \mathrm{AIS}_X + \mathrm{TE}_{Y \to X}
$$

Directed information splits into a lagged and an instantaneous part:

$$
\text{DI rate} = \mathrm{TE}_{X \to Y} + \text{instantaneous exchange}
$$

Both identities follow from the chain rule with matched conditioning and hold at any finite history, so a deviation from them points to a problem in the estimation.

Massey's conservation law ([Massey and Massey, 2005](https://doi.org/10.1109/ISIT.2005.1523313)) is stated for whole sequences. Taken per step, it becomes

$$
\text{MI rate} = \text{DI rate}(X \to Y) + \mathrm{TE}_{Y \to X}
$$

The per-step form is exact in the limit, once $L$ and $h$ both exceed the dependence timescale. At small windows, the gap between the two sides is a property of the truncation. The symmetric and the directed quantity differ by the reverse transfer entropy, so they agree only without feedback. A shared latent creates feedback in Massey's sense even with no causal path between the processes. The MI rate then needs the two-sided window on X that the directed rate does without.

:::{admonition} References
:class: note

- Thomas Schreiber. Measuring information transfer. *Physical Review Letters* 85, 461, 2000. [doi.org/10.1103/PhysRevLett.85.461](https://doi.org/10.1103/PhysRevLett.85.461)
- Joseph T. Lizier, Mikhail Prokopenko and Albert Y. Zomaya. Local measures of information storage in complex distributed computation. *Information Sciences* 208, 39-54, 2012. [doi.org/10.1016/j.ins.2012.04.016](https://doi.org/10.1016/j.ins.2012.04.016)
- William Bialek, Ilya Nemenman and Naftali Tishby. Predictability, complexity, and learning. *Neural Computation* 13, 2409-2463, 2001. [direct.mit.edu](https://direct.mit.edu/neco/article/13/11/2409/6472/Predictability-Complexity-and-Learning)
- Stephanie E. Palmer, Olivier Marre, Michael J. Berry II and William Bialek. Predictive information in a sensory population. *Proceedings of the National Academy of Sciences* 112, 6908-6913, 2015. [doi.org/10.1073/pnas.1506855112](https://doi.org/10.1073/pnas.1506855112)
- James P. Crutchfield and David P. Feldman. Regularities unseen, randomness observed: levels of entropy convergence. *Chaos* 13, 25-54, 2003. [pubs.aip.org](https://pubs.aip.org/aip/cha/article/13/1/25/510735/Regularities-unseen-randomness-observed-Levels-of)
- Lionel Barnett, Adam B. Barrett and Anil K. Seth. Granger causality and transfer entropy are equivalent for Gaussian variables. *Physical Review Letters* 103, 238701, 2009. [doi.org/10.1103/PhysRevLett.103.238701](https://doi.org/10.1103/PhysRevLett.103.238701)
- Ryan G. James, Nix Barnett and James P. Crutchfield. Information flows? A critique of transfer entropies. *Physical Review Letters* 116, 238701, 2016. [doi.org/10.1103/PhysRevLett.116.238701](https://doi.org/10.1103/PhysRevLett.116.238701)
- I. M. Gelfand and A. M. Yaglom. Calculation of the amount of information about a random function contained in another such function. *American Mathematical Society Translations*, Series 2, 12, 199-246, 1959. [doi.org/10.1090/trans2/012/09](https://doi.org/10.1090/trans2/012/09)
- Pierre-Olivier Amblard and Olivier J. J. Michel. Relating Granger causality to directed information theory for networks of stochastic processes. arXiv:0911.2873, 2009. [arxiv.org/abs/0911.2873](https://arxiv.org/abs/0911.2873)
- Pierre-Olivier Amblard and Olivier J. J. Michel. Causal conditioning and instantaneous coupling in causality graphs. *Information Sciences* 264, 279-290, 2014. [arxiv.org/abs/1203.5572](https://arxiv.org/abs/1203.5572)
- John Geweke. Measurement of linear dependence and feedback between multiple time series. *Journal of the American Statistical Association* 77, 304-313, 1982. [doi.org/10.1080/01621459.1982.10477803](https://doi.org/10.1080/01621459.1982.10477803)
- James L. Massey. Causality, feedback and directed information. *Proceedings of the 1990 International Symposium on Information Theory and its Applications*, 1990. [isiweb.ee.ethz.ch](https://www.isiweb.ee.ethz.ch/archive/massey_pub/pdf/BI532.pdf)
- James L. Massey and Peter C. Massey. Conservation of mutual and directed information. *Proceedings of the 2005 IEEE International Symposium on Information Theory*, 157-158, 2005. [doi.org/10.1109/ISIT.2005.1523313](https://doi.org/10.1109/ISIT.2005.1523313)
:::

### Interaction information

Interaction information is the one quantity here that is not a single $I(A;B \mid C)$. It measures how the information that X and Y share changes once a third variable W is also observed:

$$
II = I(X, W; Y) - I(X; Y) - I(W; Y)
$$

The library estimates it from three separate MI estimates. The identity $I(X,W;Y) - I(W;Y) = I(X;Y \mid W)$ turns it into the gap between a conditional and an unconditional MI: $II = I(X;Y \mid W) - I(X;Y)$.

Each sign of interaction information has a standard interpretation. When $II < 0$, X and W carry overlapping information about Y, so observing both tells less than the sum of observing each. The common cause is a shared upstream driver. X and W are then partial proxies for it, so knowing one reduces what the other can add. When $II > 0$, X and W together reveal something about Y that neither reveals alone. The standard example is an XOR-like dependence of Y on X and W.

Interaction information is a net measure in which synergy and redundancy enter with opposite signs. A system with 0.5 bits of each gives $II = 0$, as does a system with no interaction. A value near zero therefore does not separate "nothing is happening" from "two things are happening and cancelling". Separating the two takes the partial information decomposition of [Williams and Beer (2010)](https://arxiv.org/abs/1004.2515) into four terms (redundancy, two unique terms and synergy). Classical information theory supplies only three equations for these four terms, so every decomposition needs an extra axiom ([Bertschinger et al., 2014](https://doi.org/10.3390/e16042161)). Different reasonable axioms give different answers on the same data ([Bertschinger et al., 2014](https://doi.org/10.3390/e16042161)), so the library implements none of them.

Papers differ in the sign convention of this quantity and in the order of its subtraction. Interaction information goes back to [McGill (1954)](https://doi.org/10.1007/BF02289159). For three variables, the co-information of [Bell (2003)](https://www.kecl.ntt.co.jp/icl/signal/ica2003/cdrom/data/0187.pdf) has the opposite sign to the convention above. Under that convention, positive means net synergy and negative means net redundancy. Comparing a value from the literature therefore requires its formula as well as its name.

Interaction information combines three estimates and is usually small compared with them, so its [amplification](#amplification) is often large. Any report should therefore give the three terms beside it.

:::{admonition} References
:class: note

- William J. McGill. Multivariate information transmission. *Psychometrika* 19, 97-116, 1954. [doi.org/10.1007/BF02289159](https://doi.org/10.1007/BF02289159)
- Anthony J. Bell. The co-information lattice. *Proceedings of the 4th International Symposium on Independent Component Analysis and Blind Signal Separation (ICA 2003)*, 921-926, 2003. [PDF](https://www.kecl.ntt.co.jp/icl/signal/ica2003/cdrom/data/0187.pdf)
- Paul L. Williams and Randall D. Beer. Nonnegative decomposition of multivariate information. arXiv:1004.2515, 2010. [arxiv.org/abs/1004.2515](https://arxiv.org/abs/1004.2515)
- Nils Bertschinger, Johannes Rauh, Eckehard Olbrich, Jürgen Jost and Nihat Ay. Quantifying unique information. *Entropy* 16, 2161-2183, 2014. [doi.org/10.3390/e16042161](https://doi.org/10.3390/e16042161)
:::

---

## The dimension that carries the shared information

`dimensionality()` estimates how many embedding dimensions carry the information that two views share. It sweeps the MI over a series of embedding sizes $k$ and reports the size at which the curve of MI against $k$ saturates. [Gulati et al. (2026)](https://proceedings.mlr.press/v326/gulati26a.html) proposed this sweep. They showed analytically and experimentally that a separable critic systematically overstates the dimension in this sweep, so the function uses a hybrid critic of their design.

At a small $k$, a fit can stall below the MI that its embedding can carry and leave a step in the curve. Gulati et al. drew a fresh batch of data at every training step. In these runs, the estimate at a large $k$ varied less between runs and reached the full MI. A fit at a large $k$ gives the MI but not the dimension, so Gulati et al. estimate the dimension in one shot from such a fit, as the participation ratio of the cross-covariance spectrum of its two embeddings.

This ratio usually tracks the true dimension. It can mislead, however, so the library does not rely on it. When a nonlinear encoder has more embedding dimensions than the latent factors that two views share, it can build combinations of those factors (products and higher-order mixtures) that look like extra factors in the spectrum of its trained embeddings. Measures that are computed from one such spectrum cannot separate these constructed directions from true factors. The participation ratio, the eigengap and the singular-value profile all count them.

The library therefore takes the dimension from the curve rather than from the spectrum. It still trains networks at a large reference size first (64 dimensions unless you set `reference_dim`). The largest value of any fit (including the reference) is the plateau that the curve must approach. The function reports the smallest $k$ at which the curve reaches a set fraction of this plateau.

### The curve and the reported dimension

Unless you set `critic`, the critic is the hybrid critic. It embeds each view on its own into $k$ dimensions and scores the pair with a small network on the concatenation of the two embeddings. A separable critic scores the pair by the dot product of the two embeddings, so it can need more dimensions than the shared structure has. Unless you set `Model(norm_layer=...)`, the hybrid critic of this function applies layer normalisation in its encoders and in the head that scores the pair, because fits at small $k$ tend to stall during training. Layer normalisation divides out the overall scale of each sample's hidden activations, so it can lower the curve when that scale carries information. The reported dimension is measured against the curve's own plateau, so the precise value of the MI matters less than how the curve behaves.

Layer normalisation does not prevent every stall. A stalled fit settles with fewer directions than its embedding allows, so a fit at the true dimension can end up at the value of a smaller embedding. At each $k$, the function therefore repeats the fit `n_restarts` times (4) and keeps the best value $\max_r I_r(k)$ over these restarts. A larger embedding can represent any solution of a smaller one, so the curve is the running maximum

$$
\hat I(k) = \max_{k' \le k} \max_r I_r(k').
$$

Its plateau $\hat I_\infty$ is the largest value over every fitted $k$, including the reference fit. With $\rho$ the `plateau_fraction` (0.95), the reported dimension is

$$
k^\ast = \min \{ k : \hat I(k) \ge \rho \, \hat I_\infty \}.
$$

A curve has no reported dimension when it stays at zero or when every reference network has the diagnosis `'not_resolved'`. The held-out value of such a network does not lie clearly above zero, given the noise of its curve and the number of its held-out rows. The values of the curve can then differ by the noise of the fits alone.

When every restart at the true dimension stalls, $k^\ast$ moves up to the next size at which a restart does not stall, so the reported dimension still bounds the true one from above. The function warns when the restarts below $k^\ast$ disagree by more than `warn_restart_spread_above` of the plateau, but not when every restart stalls at the same value. It also warns when the next `confirm_steps` − 1 values on the grid do not confirm $k^\ast$. Either one of them falls below the threshold, so that a single restart that came out too high may have set $k^\ast$, or the grid ends before them. Where the curve shows a step, check the training and held-out curves of the fits. The held-out curve of every fit is kept in `repeats` (`test_mi_history`). The training value of each fit is taken at the epoch that the library picks from this curve ([The reported number](#the-reported-number)). `result.animate(channel_split_id=..., embedding_dim=..., repeat_id=...)` shows the held-out curve of one fit, with its training curve when the fit ran with `Output(track_train_mi=True)`.

### The reported dimension as an upper bound

A direction that the encoder constructs from the true factors is a function of them. By the data-processing inequality, it carries no information about the other view beyond what the factors carry, so it cannot raise the curve. An embedding large enough to represent the true factors already reaches the plateau. The reported dimension is therefore an upper bound on the number of dimensions that an embedding needs to carry the fraction $\rho$ of the shared information.

Without `y`, each half of the channels has an encoder of its own. `Model(use_shared_encoder=True)` gives both halves one encoder. The same network then has to find the factors in either half. When the two halves mix the factors with different weights, its embedding can need more dimensions than there are factors, so the bound is less tight. In a test, 8 channels read one, two or three factors with random weights. With an encoder for each half the reported dimension was the number of factors in all 6 recordings. With one encoder it was the number of factors in 4 of them and one more in the other 2. The lagged split compares the same channels at two times. Both views then mix the factors with the same weights, so one encoder reads both by default.

A factor that carries less than $1 - \rho$ of the information can fall below the threshold and go uncounted. The bound also requires that the fits converge and that the plateau comes from the data rather than from a ceiling. When the ceiling $\log N$ ([InfoNCE](#infonce)) caps the plateau, small embeddings reach the threshold early, so the reported dimension can fall below the true one. An encoder could in principle pack two factors into one dimension with a space-filling map. The reported dimension would then be lower, but it would still bound the number of dimensions that the network needed.

### Choosing the grid

The reference runs first. Two participation ratios describe how spread out the cross-covariance spectrum of each reference network is:

$$
\mathrm{PR}_{\text{singular}} = \frac{\left(\sum_i \sigma_i\right)^2}{\sum_i \sigma_i^2}, \qquad \mathrm{PR}_{\text{eig}} = \frac{\left(\sum_i \sigma_i^2\right)^2}{\sum_i \sigma_i^4},
$$

where $\sigma_i$ are the singular values of the cross-covariance matrix of its two embeddings. By default (`embedding_whitening_method='std'`), the library first scales each embedding dimension to unit variance. The function reports the median of each ratio over the reference networks of every split. Only the median of $\mathrm{PR}_{\text{singular}}$ chooses which embedding sizes are fitted, because this ratio is the less conservative of the two. It is never smaller than $\mathrm{PR}_{\text{eig}}$, so the grid reaches further.

The default grid ends at twice $\mathrm{PR}_{\text{singular}}$. When this end is at least 75% of the reference's embedding size, the reference is first fitted again once at 4 times $\mathrm{PR}_{\text{singular}}$, unless you set `reference_dim`. The new reference is larger than the first one, because 4 times 0.75 is more than 2. It replaces the first one and its fits. Its ratio then sets the grid. When the grid ends at 10 or below, it is every value from 1 to 10. When it ends above 10 and at 20 or below, it is every value from 1 to 20. When it ends above 20, it is at most 10 values on a log scale from 1 to its end.

The grid is fitted `confirm_steps` values at a time. Each split stops once that many values in a row reach the threshold. Where one split stops does not change the fits of another one. When the curve of a split is still short of the threshold at the end of the grid, the grid of that split is extended once, by at most 10 values on a log scale between the last grid value and the reference. The extension stops early in the same way. A split without a reported dimension keeps its grid. With `embedding_dims`, the function fits every value given instead of the grid. Each value must lie below the reference's embedding size. The reference fit still runs first. [PARAMETERS.md](PARAMETERS.md#dimensionality) gives the default of each setting.

### Splits and their spread

Without `y`, the function splits X into two views. With the default `channel_split_method='random'`, the channels are divided at random into two halves, one for each view (Y gets the extra channel when their number is odd). The function draws `n_channel_splits` (5) such assignments and never the same division twice. When the channels allow fewer divisions, the function runs each of them once. Each assignment gives its own curve, plateau and reported dimension. The function reports the median of these dimensions as `dimension_at_most` and their sample standard deviation as `dimension_at_most_std`. A split without a reported dimension is left out of both. The other split methods give one split. With `y`, the two views are X and Y, so the restarts are the only repeats. All fits of a configuration share one division of the rows into a training set and a held-out set.

:::{admonition} References
:class: note

- Paarth Gulati, Eslam Abdelaleem, Audrey Sederberg and Ilya Nemenman. Mutual information and task-relevant latent dimensionality. *Proceedings of GRaM: the Second Edition of the Workshop on Geometry-grounded Representation Learning and Generative Modeling*, PMLR 326:262-293, 2026. [proceedings.mlr.press/v326/gulati26a](https://proceedings.mlr.press/v326/gulati26a.html)
- Ege Altan, Sara A. Solla, Lee E. Miller and Eric J. Perreault. Estimating the dimensionality of the manifold underlying multi-electrode neural recordings. *PLoS Computational Biology* 17, e1008591, 2021. [doi.org/10.1371/journal.pcbi.1008591](https://doi.org/10.1371/journal.pcbi.1008591)
:::

---

## Spike-timing precision

Many neural codes rely on spike timing at the millisecond scale. The precision at which a representation carries information shows in how the information falls as the timing is made coarser ([Tang et al., 2014](https://doi.org/10.1371/journal.pbio.1002018)) or perturbed ([Ortega et al., 2023](https://doi.org/10.1371/journal.pcbi.1011170)). `coding_precision()` trains once and evaluates the frozen network at every level of corruption.

The function first trains a critic on the uncorrupted data and records its baseline MI. It then freezes the network and corrupts the data over a grid of levels $\tau$. Rounding (the default) moves every value to the centre of its bin of width $\tau$,

$$
\tilde{X} = \tau \left( \left\lfloor \frac{X}{\tau} \right\rfloor + \frac{1}{2} \right),
$$

and needs one evaluation per level. Noise adds a draw from $U(-\tau/2, \tau/2)$ and is averaged over `n_noise_draws` draws. Both set the timing resolution to $\tau$.

The corruption changes only entries that hold a measurement. A spike window stores its spike times in a fixed number of slots. The unused slots carry an empty value (zero by default). A used slot holds the time of its spike since the start of the window, plus a pad of `start_pad_fraction` of the window when the signal sets one. The corruption degrades the time without the pad. Jittering those slots would give the frozen critic spikes that never happened. Rounding to bin centres never moves a spike onto an empty value of zero either. A spike whose bin has its centre at another empty value is stored next to it. Under both methods the number of spikes therefore stays fixed and only their timing degrades.

The coding precision is the smallest $\tau$ at which the corrupted MI falls below a fraction $\rho$ of the baseline:

$$
\tau^* = \min \{\tau : I(\tilde{X}^{\tau}; Y) < \rho \, I(X; Y)\}
$$

With the default $\rho = 0.9$, $\tau^*$ is the finest corruption that has already cost more than 10% of the information. Several ratios at once, such as `threshold_fraction=[0.9, 0.75, 0.5]`, trace the whole profile from the onset of the loss to its collapse.

The frozen critic was trained on clean inputs. On inputs unlike its training data, the value of the estimator can fall arbitrarily far below zero, so past the threshold the curve measures how badly the estimate has broken. The reported precision is the crossing of the threshold. Points below zero are reported as 0 and keep their measured values in `estimate_raw`.

:::{admonition} References
:class: note

- Claire Tang, Diala Chehayeb, Kyle Srivastava, Ilya Nemenman and Samuel J. Sober. Millisecond-scale motor encoding in a cortical vocal area. *PLoS Biology* 12, e1002018, 2014. [doi.org/10.1371/journal.pbio.1002018](https://doi.org/10.1371/journal.pbio.1002018)
- Joy Ortega, Tobias Niebur, Leo Wood, Rachel Conn and Simon Sponberg. An information theoretic method to resolve millisecond-scale spike timing precision in a comprehensive motor program. *PLoS Computational Biology* 19, e1011170, 2023. [doi.org/10.1371/journal.pcbi.1011170](https://doi.org/10.1371/journal.pcbi.1011170)
:::

---

## Regularised objectives

The standard objective trains the critic to maximise the MI alone: $\mathcal{L} = -\hat{I}(Z_X; Z_Y)$. A variational encoder and a reconstruction decoder can be added as regularisers. Together they give the deep variational symmetric information bottleneck ([Abdelaleem et al., 2025b](http://jmlr.org/papers/v26/24-0204.html)).

### Variational encoders

A variational encoder learns a Gaussian distribution $q(z \mid x)$ over embeddings in place of a single embedding per input. Its mean and variance are $(\mu_x, \sigma_x)$. A KL term pulls each distribution toward a standard normal prior:

$$
\mathcal{L} = D_{\text{KL}}(q(z_x \mid x) \,\|\, p(z_x)) + D_{\text{KL}}(q(z_y \mid y) \,\|\, p(z_y)) - \beta \, \hat{I}(Z_X; Z_Y)
$$

`Model(use_variational=True)` places a wrapper on top of any encoder. The encoder maps the input to a deterministic embedding. The wrapper adds linear heads for $\mu$ and $\log \sigma^2$ and samples with the reparameterisation trick. Averaging the KL term per sample gives $\beta$ the same meaning at any batch size. The default $\beta = 1024$ lets the MI term dominate while the KL term still penalises degenerate distributions. A smaller $\beta$ strengthens the pull toward the prior. At $\beta \ll 1$, the embeddings can collapse onto the prior and so lower the estimated MI.

The concat critic has one network that scores each pair and no separate embedding of X or Y. Its variational layer acts on the output of that network and turns each score into a draw from a Gaussian with a mean and a variance produced by the network. The KL term then regularises the critic by pulling every score toward the prior. The interpretation as an information bottleneck requires the separable or the hybrid critic.

### Reconstruction decoders

`Model(use_decoder=True)` adds decoders $d_X$ and $d_Y$ that map each embedding back to its input and train together with the critic:

$$
\mathcal{L} = -\Big[\hat{I}(Z_X; Z_Y) - \lambda_X \, \mathcal{L}_\text{rec}(X,\hat{X}) - \lambda_Y \, \mathcal{L}_\text{rec}(Y,\hat{Y})\Big]
$$

with $\hat{X} = d_X(Z_X)$ and $\hat{Y} = d_Y(Z_Y)$. $\lambda_X$ and $\lambda_Y$ (`reconstruction_weight_x`, `reconstruction_weight_y`) set how much reconstruction error counts against one nat of shared information. Both default to the small value 0.001. The reconstruction loss depends on the output activation of the decoder:

| output activation | data | loss |
|---|---|---|
| `'linear'` (default) | continuous | mean squared error |
| `'sigmoid'` | binary, such as spike presence | mean squared error |
| `'softmax'` | categorical, one-hot over channels | $-\sum_c y_c \log p_c$, the cross-entropy |

A decoder with a linear output rebuilds the values that the encoder reads. With the default `use_input_scaling=True` these are the values of the signal in units of its own spread, so the loss and the estimate do not depend on the unit of the signal. In a test with an exact value of 2.00 bits, the estimate with decoders was 1.91 bits for a signal and for the same signal multiplied by 1000. The other two outputs lie between 0 and 1, so such a decoder rebuilds the values of the signal themselves.

### Both together

The loss with both regularisers switched on is

$$
\mathcal{L} = \overline{D}_\text{KL}(Z_X) + \overline{D}_\text{KL}(Z_Y) - \beta\Big[\hat{I}(Z_X; Z_Y) - \lambda_X \, \mathcal{L}_\text{rec}(X,\hat{X}) - \lambda_Y \, \mathcal{L}_\text{rec}(Y,\hat{Y})\Big].
$$

$\beta$ scales everything that the objective is asked to preserve (the MI term and both reconstructions), so the effective weight on a reconstruction is $\beta\lambda$. A third constant on the MI term would be redundant, because scaling all three terms by $c$ and $\beta$ by $1/c$ leaves the objective unchanged. The KL terms pull the embeddings toward the prior, while the decoders make each embedding keep enough to rebuild its own input. The objective therefore favours embeddings that are informative about the other variable, regular in distribution and faithful to their own input. With $\lambda_X = \lambda_Y = 1$, this objective is the deep variational symmetric information bottleneck of [Abdelaleem et al. (2025b)](http://jmlr.org/papers/v26/24-0204.html). The deep variational symmetric information bottleneck is in turn an instance of the multivariate information bottleneck ([Friedman et al., 2001](https://arxiv.org/abs/1301.2270)).

:::{admonition} References
:class: note

- Eslam Abdelaleem, Ilya Nemenman and K. Michael Martini. Deep variational multivariate information bottleneck: a framework for variational losses. *Journal of Machine Learning Research* 26, 2025. [jmlr.org/papers/v26/24-0204](http://jmlr.org/papers/v26/24-0204.html)
- Nir Friedman, Ori Mosenzon, Noam Slonim and Naftali Tishby. Multivariate information bottleneck. *Proceedings of the 17th Conference on Uncertainty in Artificial Intelligence*, 152-161, 2001. [arxiv.org/abs/1301.2270](https://arxiv.org/abs/1301.2270)
:::
