"""Does the exact value of a generator belong to its data for every value of its arguments?

The script follows four entries of plan/part2/7_audit_before_release.md, R99 to R102, and two that the step F-84 found,
R191 and R192. All of them are about neural_mi.generators. Its functions make data with a known answer.

- Part 1 calls generate_xor_pair() with a noise from 1e-8 to 1. It prints the reported mutual information beside a
  second computation, an adaptive integral over the noise of a sample. It also prints a digest of the data (R99).
- Part 2 computes the information between a process and itself on LatentGaussian.shared(), with mi_rate(), block_mi(),
  affine_fit(), exact() and storage_transfer(). The true rate of a process with itself is infinite. Calls on two
  groups without a common channel stand beside them (R100). The part then prints the rate of three models beside the
  slope of block_mi(), and beside the information of one step where the steps are independent (R191).
- Part 3 passes values of the arguments. The first calls are the ones of the entry. The values of the next calls need a
  check or another formula (R101 and R192). The part then calls generate_spike_pair() with three codings whose windows
  do not always show their level. It prints the mutual information of 100000 windows beside the reported one. A window
  is read as one symbol, so the number for the wide bursts is a lower bound. The last calls pass values of another type
  than the docstring gives (R101).
- Part 4 lists the arguments that the docstring of each generator does not describe (R102).
- Part 5 calls each generator with values that the tests, the tutorials and the pages use. It prints the reported
  value and a digest of the data. Only the rate of generate_shared_latent_gaussian() changes with the step (R191).

Each line gives a call and what it returns or the error that stops it. A line "warns" below it gives a message of the
call. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/the_values_of_the_generators.py

A copy of the script in a worktree of an earlier commit prints the lines of that commit. The line on the stream of MPS
needs a Mac with an MPS device.

OUTPUT_BEFORE (commit f838baf, before step F-84)
PART 1. The mutual information of generate_xor_pair() (R99)
  the integral: 1 bit minus the mean of log2(1 + exp(-(0.5 / noise + z) / noise)) over a standard normal z
  generate_xor_pair(100, noise=1e-08)                                             exact 25.0505009483 bits, the integral 1.0000000000, data a0bd7ef444ae
  generate_xor_pair(100, noise=1e-06)                                             exact 17.9098786521 bits, the integral 1.0000000000, data 129abdd8c9d8
  generate_xor_pair(100, noise=1e-05)                                             exact -1.8608340012 bits, the integral 1.0000000000, data c51647362714
  generate_xor_pair(100, noise=2e-05)                                             exact 2.1756515591 bits, the integral 1.0000000000, data 70bb3a81904c
  generate_xor_pair(100, noise=3e-05)                                             exact 1.0298121818 bits, the integral 1.0000000000, data 737022088e5a
  generate_xor_pair(100, noise=5e-05)                                             exact 0.9999997398 bits, the integral 1.0000000000, data 9bb803b20121
  generate_xor_pair(100, noise=0.01)                                              exact 0.9999999772 bits, the integral 1.0000000000, data 10a9155059b3
  generate_xor_pair(100, noise=0.05)                                              exact 0.9999999750 bits, the integral 1.0000000000, data c3bde6248890
  generate_xor_pair(100, noise=0.1)                                               exact 0.9999987287 bits, the integral 0.9999987547, data 7866569c2c3f
  generate_xor_pair(100, noise=0.3)                                               exact 0.8239973173 bits, the integral 0.8239973449, data b13449b687e8
  generate_xor_pair(100, noise=0.6)                                               exact 0.3751711516 bits, the integral 0.3751711802, data 9069ae8617ec
  generate_xor_pair(100, noise=1)                                                 exact 0.1607471905 bits, the integral 0.1607472198, data 3f333cdc43ad
  generate_xor_pair(100, noise=nan)                                               exact nan bits, data 4f13f633d0b3
  generate_xor_pair(100, noise=0.0)                                               ValueError: noise must be positive and is 0.0. At exactly zero Y is discrete and this differential-entropy calculation does not apply. The limiting value is 1 bit.

PART 2. The information between a process and itself (R100)
  o = LatentGaussian.shared(), x on the channels 0 to 7 and y on the channels 8 to 15
  o.mi_rate()                                                                     1.197600616 bits
  o.mi_rate(a='y')                                                                1.13535573 bits
  o.mi_rate(b='x')                                                                1.415981431 bits
  o.mi_rate([0], 'y')                                                             0.0433777713 bits
  o.mi_rate([0, 0], 'y')                                                          0.07276655842 bits
  o.block_mi(2)                                                                   3.853722822 bits
  o.block_mi(2, a='y')                                                            LinAlgError: Covariance block is not positive definite (slogdet sign=0.0). This usually means a process was given zero observation noise or the same (process, offset) pair appears twice in one spec.
  o.affine_fit(2, 4)                                                              1.204330159, 1.446800775 bits
  o.affine_fit(2, 4, a='y')                                                       LinAlgError: Covariance block is not positive definite (slogdet sign=0.0). This usually means a process was given zero observation noise or the same (process, offset) pair appears twice in one spec.
  o.exact([('x', 0)], [('y', 0)])                                                 2.550990422 bits
  o.exact([('x', 0)], [('x', 0)])                                                 LinAlgError: Covariance block is not positive definite (slogdet sign=0.0). This usually means a process was given zero observation noise or the same (process, offset) pair appears twice in one spec.
  o.exact([('x', -1)], [('x', 0)])                                                1.621147548 bits
  o.storage_transfer('y', 'x')                                                    1.636903959, 0.1219773027 bits
  o.storage_transfer('y', 'y')                                                    1.636903959, 0.1055150569 bits
  o.storage_transfer('y', 'y', k=2)                                               LinAlgError: Covariance block is not positive definite (slogdet sign=0.0). This usually means a process was given zero observation noise or the same (process, offset) pair appears twice in one spec.
  the rate beside the slope of block_mi() and beside the information of one step of a latent without memory
  LatentGaussian.shared(phi=0.9).mi_rate()                                        1.197600615576 bits, the slope 1.197658076412
  LatentGaussian.shared(phi=0.5).mi_rate()                                        0.973293783144 bits, the slope 0.973392666647
  LatentGaussian.shared(phi=0.0).mi_rate()                                        0.876820331299 bits, the slope 0.877034451038, one step 0.877034451038

PART 3. The values of the arguments (R101)
  generate_correlated_gaussians(10, 2, -1.0)                                      LinAlgError: SVD did not converge
      warns: invalid value encountered in sqrt
  generate_nonlinear_from_latent(5, 3, 2, 1.0, seed=None)                         TypeError: int() argument must be a string, a bytes-like object or a real number, not 'NoneType'
  LatentGaussian(..., Q=diag(1, 0)).sample(3)                                     LinAlgError: Matrix is not positive definite
  generate_spike_pair(10, burst_sd=9, count_range=(100, 101))                     exact 1.15241532 bits
  the next draw on MPS after generate_nonlinear_from_latent(seed=7)               is the one without the call: NO
  values that need a check or another formula
  generate_windowed_oscillatory(3, snr=0)                                         ZeroDivisionError: float division by zero
  generate_windowed_oscillatory(3, f_carrier_hz=nan)                              exact nan bits
  generate_windowed_oscillatory(3, latent_mi=20, snr=inf)                         exact 12.78771238 bits
  generate_windowed_multichannel(3, n_channels=1, f_max_hz=nan)                   exact nan bits
  generate_spike_pair(10, window_size=0)                                          exact 1.15241532 bits
  generate_spike_pair(10, lag_windows=1.5)                                        exact 1.15241532 bits
  generate_spike_pair(10, counts=[1.5, 2, 3, 4])                                  exact 1.15241532 bits
  generate_spike_pair(10, coding='timing', counts=[1])                            exact 1.15241532 bits
  generate_spike_pair(10, coding='timing', count_range=(5, 5))                    ValueError: low >= high
  generate_categorical_pair(10, n_categories=0)                                   ZeroDivisionError: float division by zero
  generate_categorical_pair(10, stay_probability=2)                               exact 1.164936499 bits
  generate_lagged_pair(-1)                                                        x (0, 1), y (28, 1)
  generate_lagged_pair(10, noise=0.0)                                             exact 26.2138307 bits
  generate_lagged_pair(10, noise=1e-8)                                            exact 26.2138307 bits
  generate_lagged_pair(10, noise=1e39)                                            exact 0 bits
      warns: overflow encountered in cast
  pmf_mi_bits([[1.0, 1.0], [1.0, 1.0]])                                           -8 bits
  LatentGaussian(..., Q=[[1, 0.9], [0, 1]]).exact([('x', -1)], [('y', 0)])        0.1228567478 bits
  LatentGaussian(..., Q=-eye(2)).exact([('x', -1)], [('y', 0)])                   -1.584962501 bits
  LatentGaussian(..., Q=eye(3)).exact([('x', -1)], [('y', 0)])                    ValueError: incompatible shapes: a1.shape=(4, 4) and b1.shape=(9, 1)
  LatentGaussian(..., noise=nan).mi_rate()                                        nan bits
  LatentGaussian(..., noise={'x': 1, 'y': 1, 'q': 1}).dims                        {'x': 2, 'y': 2}
  LatentGaussian.shared(noise=0.0).exact([('x', 0)], [('y', 0)])                  49.98634772 bits
  LatentGaussian.shared({'x': 3, 'y': 3}, noise=1e-9).storage_transfer('y', 'x')  3.83677012, -0.8013658292 bits
  LatentGaussian.shared().exact([(1.7, 0)], [('y', 0)])                           0.4651640266 bits
  LatentGaussian.shared().sample(3, burn=-1)                                      x (3, 8), y (3, 8)
  codings whose windows do not always show their level, with the information of 100000 windows
  generate_spike_pair(100000, n_channels=1, counts=[3, 3, 6, 6])                  exact 1.1524 bits, the windows 0.5263 bits
  generate_spike_pair(100000, n_channels=1, coding='timing', count_range=(0, 2))  exact 1.1524 bits, the windows 0.2877 bits
  generate_spike_pair(100000, n_channels=1, coding='timing', burst_sd=0.2)        exact 1.1524 bits, the windows 0.5727 bits
  values of another type than the docstring gives
  generate_xor_pair(100.0)                                                        TypeError: expected a sequence of integers or a single integer, got '100.0'
  generate_xor_pair(100, noise=True)                                              exact 0.1607471905 bits, data 3f333cdc43ad
  generate_correlated_gaussians(10, 2, np.array([1.0]))                           TypeError: only 0-dimensional arrays can be converted to Python scalars

PART 4. The arguments that a docstring does not describe (R102)
  generate_correlated_gaussians    seed
  generate_windowed_oscillatory    seed
  generate_windowed_multichannel   seed
  generate_nonlinear_from_latent   seed
  generate_spike_pair              none
  generate_categorical_pair        none
  generate_xor_pair                none
  generate_lagged_pair             none
  the noise in the docstring of generate_windowed_oscillatory(): where v is the carrier template norm and σ = amplitude_std / snr.

PART 5. Values that the tests, the tutorials and the pages use
  generate_correlated_gaussians(200, 2, 1.0)                                      exact 1 bits, data 7fb3ba58a92c
  generate_nonlinear_from_latent(200, 4, 2, 1.0)                                  exact 1 bits, data cefbb30e1e12
  generate_windowed_oscillatory(50)                                               exact 0.9962575927 bits, data a74c85e9f7c5
  generate_windowed_multichannel(50)                                              exact 3.987085831 bits, data 7fd92f3c4a5a
  generate_windowed_multichannel(10, n_channels=1, f_min_hz=4.0, f_max_hz=4.0)    exact 0.4983193395 bits, data 3faf2ee981c8
  generate_spike_pair(100)                                                        exact 1.15241532 bits, data 6875220f5a25
  generate_spike_pair(100, coding='timing')                                       exact 1.15241532 bits, data cb3974f9ccfe
  generate_categorical_pair(200)                                                  exact 1.164936499 bits, data 312db13a9602
  generate_lagged_pair(500)                                                       exact 0.969053577 bits, data 761a67597fb9
  generate_lagged_pair(500, phi=0.0)                                              exact 0.1087475262 bits, data 0a1680efcb32
  generate_shared_latent_gaussian(200)                                            mi_rate 1.197600616 bits, data b5449f649c4a
  LatentGaussian.shared(noise=0.0).snr('x')                                       [inf inf inf inf inf inf inf inf]

80 calls, 14 of them stop.

OUTPUT_AFTER (step F-84)
PART 1. The mutual information of generate_xor_pair() (R99)
  the integral: 1 bit minus the mean of log2(1 + exp(-(0.5 / noise + z) / noise)) over a standard normal z
  generate_xor_pair(100, noise=1e-08)                                             exact 1.0000000000 bits, the integral 1.0000000000, data a0bd7ef444ae
  generate_xor_pair(100, noise=1e-06)                                             exact 1.0000000000 bits, the integral 1.0000000000, data 129abdd8c9d8
  generate_xor_pair(100, noise=1e-05)                                             exact 1.0000000000 bits, the integral 1.0000000000, data c51647362714
  generate_xor_pair(100, noise=2e-05)                                             exact 1.0000000000 bits, the integral 1.0000000000, data 70bb3a81904c
  generate_xor_pair(100, noise=3e-05)                                             exact 1.0000000000 bits, the integral 1.0000000000, data 737022088e5a
  generate_xor_pair(100, noise=5e-05)                                             exact 1.0000000000 bits, the integral 1.0000000000, data 9bb803b20121
  generate_xor_pair(100, noise=0.01)                                              exact 1.0000000000 bits, the integral 1.0000000000, data 10a9155059b3
  generate_xor_pair(100, noise=0.05)                                              exact 1.0000000000 bits, the integral 1.0000000000, data c3bde6248890
  generate_xor_pair(100, noise=0.1)                                               exact 0.9999987547 bits, the integral 0.9999987547, data 7866569c2c3f
  generate_xor_pair(100, noise=0.3)                                               exact 0.8239973449 bits, the integral 0.8239973449, data b13449b687e8
  generate_xor_pair(100, noise=0.6)                                               exact 0.3751711802 bits, the integral 0.3751711802, data 9069ae8617ec
  generate_xor_pair(100, noise=1)                                                 exact 0.1607472198 bits, the integral 0.1607472198, data 3f333cdc43ad
  generate_xor_pair(100, noise=nan)                                               ValueError: generate_xor_pair(noise=...) must be a finite number. It is nan.
  generate_xor_pair(100, noise=0.0)                                               ValueError: noise must be positive and is 0.0. At exactly zero Y is discrete and has no noise to average over. The limiting value is 1 bit.

PART 2. The information between a process and itself (R100)
  o = LatentGaussian.shared(), x on the channels 0 to 7 and y on the channels 8 to 15
  o.mi_rate()                                                                     1.197658076 bits
  o.mi_rate(a='y')                                                                ValueError: LatentGaussian.mi_rate() reads a='y' and b='y'. The first process stands for `a` and the second for `b` where a call leaves them out. Channel 8 of the stacked processes is in `a` and in `b`. The information between a channel and itself is infinite.
  o.mi_rate(b='x')                                                                ValueError: LatentGaussian.mi_rate() reads a='x' and b='x'. The first process stands for `a` and the second for `b` where a call leaves them out. Channel 0 of the stacked processes is in `a` and in `b`. The information between a channel and itself is infinite.
  o.mi_rate([0], 'y')                                                             0.0433779947 bits
  o.mi_rate([0, 0], 'y')                                                          ValueError: LatentGaussian.mi_rate() reads a=[0, 0] and b='y'. Channel 0 of the stacked processes is twice in `a`. The covariance of a channel and its copy is singular, so its log-determinant gives no value.
  o.block_mi(2)                                                                   3.853722822 bits
  o.block_mi(2, a='y')                                                            ValueError: LatentGaussian.block_mi() reads a='y' and b='y'. The first process stands for `a` and the second for `b` where a call leaves them out. Channel 8 of the stacked processes is in `a` and in `b`. The information between a channel and itself is infinite.
  o.affine_fit(2, 4)                                                              1.204330159, 1.446800775 bits
  o.affine_fit(2, 4, a='y')                                                       ValueError: LatentGaussian.affine_fit() reads a='y' and b='y'. The first process stands for `a` and the second for `b` where a call leaves them out. Channel 8 of the stacked processes is in `a` and in `b`. The information between a channel and itself is infinite.
  o.exact([('x', 0)], [('y', 0)])                                                 2.550990422 bits
  o.exact([('x', 0)], [('x', 0)])                                                 ValueError: LatentGaussian.exact() reads one channel twice at one offset. Channel 0 of the stacked processes is at offset 0 in `A` and in `B`. The information between a channel and itself is infinite.
  o.exact([('x', -1)], [('x', 0)])                                                1.621147548 bits
  o.storage_transfer('y', 'x')                                                    1.636903959, 0.1219773027 bits
  o.storage_transfer('y', 'y')                                                    ValueError: LatentGaussian.storage_transfer() reads target='y' and sources='y'. Channel 8 of the stacked processes is in `target` and in `sources`. The covariance of a channel and its copy is singular, so its log-determinant gives no value.
  o.storage_transfer('y', 'y', k=2)                                               ValueError: LatentGaussian.storage_transfer() reads target='y' and sources='y'. Channel 8 of the stacked processes is in `target` and in `sources`. The covariance of a channel and its copy is singular, so its log-determinant gives no value.
  the rate beside the slope of block_mi() and beside the information of one step of a latent without memory
  LatentGaussian.shared(phi=0.9).mi_rate()                                        1.197658076412 bits, the slope 1.197658076412
  LatentGaussian.shared(phi=0.5).mi_rate()                                        0.973392666647 bits, the slope 0.973392666647
  LatentGaussian.shared(phi=0.0).mi_rate()                                        0.877034451038 bits, the slope 0.877034451038, one step 0.877034451038

PART 3. The values of the arguments (R101)
  generate_correlated_gaussians(10, 2, -1.0)                                      ValueError: generate_correlated_gaussians(mi=...) must be a number of at least 0.0. It is -1.0.
  generate_nonlinear_from_latent(5, 3, 2, 1.0, seed=None)                         two calls differ: yes
  LatentGaussian(..., Q=diag(1, 0)).sample(3)                                     x (3, 2), y (3, 2)
  generate_spike_pair(10, burst_sd=9, count_range=(100, 101))                     exact 1.15241532 bits
      warns: These settings have no effect in this call and are ignored: generate_spike_pair(count_range=...) and generate_spike_pair(burst_sd=...) (generate_spike_pair(coding='timing') only).
  the next draw on MPS after generate_nonlinear_from_latent(seed=7)               is the one without the call: yes
  values that need a check or another formula
  generate_windowed_oscillatory(3, snr=0)                                         ValueError: generate_windowed_oscillatory(snr=...) must be a number with an absolute value of at least 1e-37. It is 0. The noise of the windows has the standard deviation 1 / snr.
  generate_windowed_oscillatory(3, f_carrier_hz=nan)                              ValueError: generate_windowed_oscillatory(f_carrier_hz=...) must be a finite number. It is nan.
  generate_windowed_oscillatory(3, latent_mi=20, snr=inf)                         exact 20 bits
  generate_windowed_multichannel(3, n_channels=1, f_max_hz=nan)                   exact 0.4983193395 bits
      warns: These settings have no effect in this call and are ignored: generate_windowed_multichannel(f_max_hz=...) (two or more channels only).
  generate_spike_pair(10, window_size=0)                                          ValueError: generate_spike_pair(window_size=...) must be a number above 0.0. It is 0.
  generate_spike_pair(10, lag_windows=1.5)                                        TypeError: generate_spike_pair(lag_windows=...) must be a whole number. It is 1.5.
  generate_spike_pair(10, counts=[1.5, 2, 3, 4])                                  ValueError: generate_spike_pair(counts=...) must be a list or a tuple of whole numbers of at least 0. It is [1.5, 2, 3, 4].
  generate_spike_pair(10, coding='timing', counts=[1])                            exact 1.15241532 bits
      warns: These settings have no effect in this call and are ignored: generate_spike_pair(counts=...) (generate_spike_pair(coding='count') only).
  generate_spike_pair(10, coding='timing', count_range=(5, 5))                    ValueError: generate_spike_pair(count_range=...) must be two whole numbers, the first below the second. It is (5, 5).
  generate_categorical_pair(10, n_categories=0)                                   ValueError: generate_categorical_pair(n_categories=...) must be a whole number of at least 1. It is 0.
  generate_categorical_pair(10, stay_probability=2)                               ValueError: generate_categorical_pair(stay_probability=...) must be a number of at least 0.0 and at most 1.0. It is 2.
  generate_lagged_pair(-1)                                                        ValueError: generate_lagged_pair(n_samples=...) must be a whole number of at least 0. It is -1.
  generate_lagged_pair(10, noise=0.0)                                             exact inf bits
  generate_lagged_pair(10, noise=1e-8)                                            exact 26.38281181 bits
  generate_lagged_pair(10, noise=1e39)                                            ValueError: generate_lagged_pair(coupling=..., noise=...) must be numbers that keep the data within the range of float32. It is (3.0, 1e+39).
  pmf_mi_bits([[1.0, 1.0], [1.0, 1.0]])                                           ValueError: pmf_mi_bits(p=...) must be a matrix of probabilities that sum to 1. It is [[1.0, 1.0], [1.0, 1.0]].
  LatentGaussian(..., Q=[[1, 0.9], [0, 1]]).exact([('x', -1)], [('y', 0)])        ValueError: LatentGaussian(Q=...) must be a symmetric matrix of finite numbers of shape (2, 2) without a negative eigenvalue. It is [[1.0, 0.9], [0.0, 1.0]].
  LatentGaussian(..., Q=-eye(2)).exact([('x', -1)], [('y', 0)])                   ValueError: LatentGaussian(Q=...) must be a symmetric matrix of finite numbers of shape (2, 2) without a negative eigenvalue. It is array([[-1., -0.], [-0., -1.]]).
  LatentGaussian(..., Q=eye(3)).exact([('x', -1)], [('y', 0)])                    ValueError: LatentGaussian(Q=...) must be a symmetric matrix of finite numbers of shape (2, 2) without a negative eigenvalue. It is array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]).
  LatentGaussian(..., noise=nan).mi_rate()                                        ValueError: LatentGaussian(noise=...) for 'x' must be a number with a finite square or an array of such numbers of shape (2,). It is nan.
  LatentGaussian(..., noise={'x': 1, 'y': 1, 'q': 1}).dims                        TypeError: LatentGaussian(noise=...) has no process `q`. No other part of the library has it. The processes are 'x' and 'y'.
  LatentGaussian.shared(noise=0.0).exact([('x', 0)], [('y', 0)])                  LinAlgError: The covariance of these channels is not positive definite, so its log-determinant gives no value. This usually means that channels without observation noise, or with noise far below their signal, are combinations of one another. A larger noise gives each channel a part of its own.
  LatentGaussian.shared({'x': 3, 'y': 3}, noise=1e-9).storage_transfer('y', 'x')  LinAlgError: The covariance of these channels is not positive definite, so its log-determinant gives no value. This usually means that channels without observation noise, or with noise far below their signal, are combinations of one another. A larger noise gives each channel a part of its own.
  LatentGaussian.shared().exact([(1.7, 0)], [('y', 0)])                           TypeError: A channel of LatentGaussian must be a whole number of at least -16 and at most 15. It is 1.7. The processes stack 16 channels.
  LatentGaussian.shared().sample(3, burn=-1)                                      ValueError: LatentGaussian.sample(burn=...) must be a whole number of at least 0. It is -1.
  codings whose windows do not always show their level, with the information of 100000 windows
  generate_spike_pair(100000, n_channels=1, counts=[3, 3, 6, 6])                  exact 0.5310 bits, the windows 0.5263 bits
  generate_spike_pair(100000, n_channels=1, coding='timing', count_range=(0, 2))  exact 0.2881 bits, the windows 0.2877 bits
  generate_spike_pair(100000, n_channels=1, coding='timing', burst_sd=0.2)        exact 1.1524 bits, the windows 0.5727 bits
  values of another type than the docstring gives
  generate_xor_pair(100.0)                                                        exact 0.9999987547 bits, data 7866569c2c3f
  generate_xor_pair(100, noise=True)                                              TypeError: generate_xor_pair(noise=...) must be a number. It is True.
  generate_correlated_gaussians(10, 2, np.array([1.0]))                           exact 1 bits, data d73e90df831f

PART 4. The arguments that a docstring does not describe (R102)
  generate_correlated_gaussians    none
  generate_windowed_oscillatory    none
  generate_windowed_multichannel   none
  generate_nonlinear_from_latent   none
  generate_spike_pair              none
  generate_categorical_pair        none
  generate_xor_pair                none
  generate_lagged_pair             none
  the noise in the docstring of generate_windowed_oscillatory(): where v is the norm of the carrier and σ = 1 / snr is the standard deviation of the noise.

PART 5. Values that the tests, the tutorials and the pages use
  generate_correlated_gaussians(200, 2, 1.0)                                      exact 1 bits, data 7fb3ba58a92c
  generate_nonlinear_from_latent(200, 4, 2, 1.0)                                  exact 1 bits, data cefbb30e1e12
  generate_windowed_oscillatory(50)                                               exact 0.9962575927 bits, data a74c85e9f7c5
  generate_windowed_multichannel(50)                                              exact 3.987085831 bits, data 7fd92f3c4a5a
  generate_windowed_multichannel(10, n_channels=1, f_min_hz=4.0, f_max_hz=4.0)    exact 0.4983193395 bits, data 3faf2ee981c8
  generate_spike_pair(100)                                                        exact 1.15241532 bits, data 6875220f5a25
  generate_spike_pair(100, coding='timing')                                       exact 1.15241532 bits, data cb3974f9ccfe
  generate_categorical_pair(200)                                                  exact 1.164936499 bits, data 312db13a9602
  generate_lagged_pair(500)                                                       exact 0.969053577 bits, data 761a67597fb9
  generate_lagged_pair(500, phi=0.0)                                              exact 0.1087475262 bits, data 0a1680efcb32
  generate_shared_latent_gaussian(200)                                            mi_rate 1.197658076 bits, data b5449f649c4a
  LatentGaussian.shared(noise=0.0).snr('x')                                       [inf inf inf inf inf inf inf inf]

80 calls, 32 of them stop.
"""

import builtins
import hashlib
import inspect
import re
import warnings

import numpy as np
import torch
from scipy.integrate import quad

from neural_mi import generators
from neural_mi.generators import (
    LatentGaussian, generate_categorical_pair, generate_correlated_gaussians, generate_lagged_pair,
    generate_nonlinear_from_latent, generate_shared_latent_gaussian, generate_spike_pair,
    generate_windowed_multichannel, generate_windowed_oscillatory, generate_xor_pair, pmf_mi_bits)

TOTALS = {'calls': 0, 'stops': 0}


def print(line: str = '') -> None:  # noqa: A001
    """Print a line without the spaces at its end."""
    builtins.print(line.rstrip())


def digest(*sides) -> str:
    """A short digest of the numbers of the data."""
    flat = [np.asarray(part) for side in sides for part in (side if isinstance(side, list) else [side])]
    return hashlib.sha256(b''.join(part.tobytes() for part in flat)).hexdigest()[:12]


def exact(result) -> str:
    """The mutual information that a generator of a pair reports."""
    return f"exact {result[2]:.10g} bits"


def pair(result) -> str:
    """The mutual information that a generator of a pair reports and a digest of its data."""
    return f"{exact(result)}, data {digest(result[0], result[1])}"


def numbers(result) -> str:
    """One number of an oracle, or its two numbers."""
    return ', '.join(f"{value:.10g}" for value in np.atleast_1d(result)) + " bits"


def run(label, call, value=exact, width=79):
    """Print what ``call`` returns or the error that stops it, with its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            outcome = value(call())
        except Exception as error:  # the probe prints every outcome
            outcome = f"{type(error).__name__}: {' '.join(str(error).split())}"
            TOTALS['stops'] += 1
    TOTALS['calls'] += 1
    print(f"  {label:{width}s} {outcome}")
    for text in dict.fromkeys(' '.join(str(w.message).split()) for w in caught):
        print(f"      warns: {text}")


def windows_bits(trains_x, trains_y, n_windows, symbol):
    """The mutual information in bits of the symbols of the windows of two populations, from a table of counts and
    without its bias. ``symbol`` gives the symbol of a window from its number of spikes and their mean position."""
    labels = []
    for trains in (trains_x, trains_y):
        spikes = np.concatenate([trains[0][1:], *trains[1:]])           # without the spike at t = 0
        window = np.floor(spikes).astype(int)
        number = np.bincount(window, minlength=n_windows)
        mean = np.bincount(window, spikes - window, minlength=n_windows) / np.maximum(number, 1)
        labels.append(np.unique(symbol(number, mean), return_inverse=True)[1])
    table = np.zeros((labels[0].max() + 1, labels[1].max() + 1))
    np.add.at(table, tuple(labels), 1)
    bias = (np.sum(table > 0) - sum(table.shape) + 1) / (2 * n_windows * np.log(2))
    return pmf_mi_bits(table / n_windows) - bias


def part_1():
    print("PART 1. The mutual information of generate_xor_pair() (R99)")
    print("  the integral: 1 bit minus the mean of log2(1 + exp(-(0.5 / noise + z) / noise)) over a standard normal z")

    def integral(noise):
        def lost(z):
            return np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi) * np.logaddexp(0.0, -(0.5 / noise + z) / noise) / np.log(2)
        turn = -0.5 / noise                                             # the sign of the exponent changes here
        points = sorted({p for p in (turn - 5 * noise, turn, turn + 5 * noise, 0.0) if -39 < p < 39})
        return 1 - quad(lost, -39, 39, points=points, limit=500, epsabs=1e-13)[0]

    for noise in (1e-8, 1e-6, 1e-5, 2e-5, 3e-5, 5e-5, 0.01, 0.05, 0.1, 0.3, 0.6, 1.0):
        run(f"generate_xor_pair(100, noise={noise:g})", lambda: generate_xor_pair(100, noise=noise),
            lambda result: f"exact {result[2]:.10f} bits, the integral {integral(noise):.10f}, data "
                           f"{digest(result[0], result[1])}")
    run("generate_xor_pair(100, noise=nan)", lambda: generate_xor_pair(100, noise=np.nan), pair)
    run("generate_xor_pair(100, noise=0.0)", lambda: generate_xor_pair(100, noise=0.0), pair)


def part_2():
    print("PART 2. The information between a process and itself (R100)")
    print("  o = LatentGaussian.shared(), x on the channels 0 to 7 and y on the channels 8 to 15")
    o = LatentGaussian.shared()
    for label, call in {
        "o.mi_rate()": lambda: o.mi_rate(),
        "o.mi_rate(a='y')": lambda: o.mi_rate(a='y'),
        "o.mi_rate(b='x')": lambda: o.mi_rate(b='x'),
        "o.mi_rate([0], 'y')": lambda: o.mi_rate([0], 'y'),
        "o.mi_rate([0, 0], 'y')": lambda: o.mi_rate([0, 0], 'y'),
        "o.block_mi(2)": lambda: o.block_mi(2),
        "o.block_mi(2, a='y')": lambda: o.block_mi(2, a='y'),
        "o.affine_fit(2, 4)": lambda: o.affine_fit(2, 4),
        "o.affine_fit(2, 4, a='y')": lambda: o.affine_fit(2, 4, a='y'),
        "o.exact([('x', 0)], [('y', 0)])": lambda: o.exact([('x', 0)], [('y', 0)]),
        "o.exact([('x', 0)], [('x', 0)])": lambda: o.exact([('x', 0)], [('x', 0)]),
        "o.exact([('x', -1)], [('x', 0)])": lambda: o.exact([('x', -1)], [('x', 0)]),
        "o.storage_transfer('y', 'x')": lambda: o.storage_transfer('y', 'x'),
        "o.storage_transfer('y', 'y')": lambda: o.storage_transfer('y', 'y'),
        "o.storage_transfer('y', 'y', k=2)": lambda: o.storage_transfer('y', 'y', k=2),
    }.items():
        run(label, call, numbers)
    print("  the rate beside the slope of block_mi() and beside the information of one step of a latent without memory")
    for phi in (0.9, 0.5, 0.0):
        model = LatentGaussian.shared(phi=phi)
        run(f"LatentGaussian.shared(phi={phi}).mi_rate()", model.mi_rate,
            lambda rate: f"{rate:.12f} bits, the slope {model.affine_fit(20, 40)[0]:.12f}"
                         + (f", one step {model.exact([('x', 0)], [('y', 0)]):.12f}" if phi == 0.0 else ''))


def part_3():
    print("PART 3. The values of the arguments (R101)")
    nan, inf = np.nan, np.inf
    eye = np.eye(2)

    def oracle(**given):
        return LatentGaussian(**{'Phi': eye / 2, 'proj': {'x': eye, 'y': eye}, **given})

    def differ(call):
        return f"two calls differ: {'yes' if digest(call()[0]) != digest(call()[0]) else 'no'}"

    def shapes(sample):
        return ', '.join(f"{name} {side.shape}" for name, side in sample.items())

    run("generate_correlated_gaussians(10, 2, -1.0)", lambda: generate_correlated_gaussians(10, 2, -1.0))
    run("generate_nonlinear_from_latent(5, 3, 2, 1.0, seed=None)",
        lambda: differ(lambda: generate_nonlinear_from_latent(5, 3, 2, 1.0, seed=None)), str)
    run("LatentGaussian(..., Q=diag(1, 0)).sample(3)", lambda: oracle(Q=np.diag([1.0, 0.0])).sample(3), shapes)
    run("generate_spike_pair(10, burst_sd=9, count_range=(100, 101))",
        lambda: generate_spike_pair(10, burst_sd=9, count_range=(100, 101)))
    if torch.backends.mps.is_available():
        def next_draw(call):
            torch.mps.manual_seed(1)
            call()
            return torch.randn(3, device='mps').tolist()
        run("the next draw on MPS after generate_nonlinear_from_latent(seed=7)",
            lambda: next_draw(lambda: generate_nonlinear_from_latent(5, 3, 2, 1.0, seed=7)) == next_draw(lambda: None),
            lambda same: f"is the one without the call: {'yes' if same else 'NO'}")
    print("  values that need a check or another formula")
    run("generate_windowed_oscillatory(3, snr=0)", lambda: generate_windowed_oscillatory(3, snr=0))
    run("generate_windowed_oscillatory(3, f_carrier_hz=nan)",
        lambda: generate_windowed_oscillatory(3, f_carrier_hz=nan))
    run("generate_windowed_oscillatory(3, latent_mi=20, snr=inf)",
        lambda: generate_windowed_oscillatory(3, latent_mi=20, snr=inf))
    run("generate_windowed_multichannel(3, n_channels=1, f_max_hz=nan)",
        lambda: generate_windowed_multichannel(3, n_channels=1, f_max_hz=nan))
    run("generate_spike_pair(10, window_size=0)", lambda: generate_spike_pair(10, window_size=0))
    run("generate_spike_pair(10, lag_windows=1.5)", lambda: generate_spike_pair(10, lag_windows=1.5))
    run("generate_spike_pair(10, counts=[1.5, 2, 3, 4])", lambda: generate_spike_pair(10, counts=[1.5, 2, 3, 4]))
    run("generate_spike_pair(10, coding='timing', counts=[1])",
        lambda: generate_spike_pair(10, coding='timing', counts=[1]))
    run("generate_spike_pair(10, coding='timing', count_range=(5, 5))",
        lambda: generate_spike_pair(10, coding='timing', count_range=(5, 5)))
    run("generate_categorical_pair(10, n_categories=0)", lambda: generate_categorical_pair(10, n_categories=0))
    run("generate_categorical_pair(10, stay_probability=2)", lambda: generate_categorical_pair(10, stay_probability=2))
    run("generate_lagged_pair(-1)", lambda: generate_lagged_pair(-1), lambda r: f"x {r[0].shape}, y {r[1].shape}")
    run("generate_lagged_pair(10, noise=0.0)", lambda: generate_lagged_pair(10, noise=0.0))
    run("generate_lagged_pair(10, noise=1e-8)", lambda: generate_lagged_pair(10, noise=1e-8))
    run("generate_lagged_pair(10, noise=1e39)", lambda: generate_lagged_pair(10, noise=1e39))
    run("pmf_mi_bits([[1.0, 1.0], [1.0, 1.0]])", lambda: pmf_mi_bits([[1.0, 1.0], [1.0, 1.0]]), numbers)
    for label, Q in {'[[1, 0.9], [0, 1]]': [[1.0, 0.9], [0.0, 1.0]], '-eye(2)': -eye, 'eye(3)': np.eye(3)}.items():
        run(f"LatentGaussian(..., Q={label}).exact([('x', -1)], [('y', 0)])",
            lambda: oracle(Q=Q).exact([('x', -1)], [('y', 0)]), numbers)
    run("LatentGaussian(..., noise=nan).mi_rate()", lambda: oracle(noise=nan).mi_rate(), numbers)
    run("LatentGaussian(..., noise={'x': 1, 'y': 1, 'q': 1}).dims", lambda: oracle(noise={'x': 1, 'y': 1, 'q': 1}).n_channels,
        lambda dims: str(dict(dims)))
    run("LatentGaussian.shared(noise=0.0).exact([('x', 0)], [('y', 0)])",
        lambda: LatentGaussian.shared(noise=0.0).exact([('x', 0)], [('y', 0)]), numbers)
    run("LatentGaussian.shared({'x': 3, 'y': 3}, noise=1e-9).storage_transfer('y', 'x')",
        lambda: LatentGaussian.shared({'x': 3, 'y': 3}, noise=1e-9).storage_transfer('y', 'x'), numbers)
    run("LatentGaussian.shared().exact([(1.7, 0)], [('y', 0)])",
        lambda: LatentGaussian.shared().exact([(1.7, 0)], [('y', 0)]), numbers)
    run("LatentGaussian.shared().sample(3, burn=-1)", lambda: LatentGaussian.shared().sample(3, burn=-1), shapes)
    print("  codings whose windows do not always show their level, with the information of 100000 windows")
    for label, given, symbol in (
            ("counts=[3, 3, 6, 6]", dict(counts=[3, 3, 6, 6]), lambda number, mean: number),
            ("coding='timing', count_range=(0, 2)", dict(coding='timing', count_range=(0, 2)),
             lambda number, mean: np.where(number > 0, np.floor(4 * mean), -1)),
            ("coding='timing', burst_sd=0.2", dict(coding='timing', burst_sd=0.2),
             lambda number, mean: np.floor(4 * mean))):
        run(f"generate_spike_pair(100000, n_channels=1, {label})",
            lambda: generate_spike_pair(100000, n_channels=1, **given),
            lambda r: f"exact {r[2]:.4f} bits, the windows {windows_bits(r[0], r[1], 100000, symbol):.4f} bits")
    print("  values of another type than the docstring gives")
    run("generate_xor_pair(100.0)", lambda: generate_xor_pair(100.0), pair)
    run("generate_xor_pair(100, noise=True)", lambda: generate_xor_pair(100, noise=True), pair)
    run("generate_correlated_gaussians(10, 2, np.array([1.0]))",
        lambda: generate_correlated_gaussians(10, 2, np.array([1.0])), pair)


def part_4():
    print("PART 4. The arguments that a docstring does not describe (R102)")
    for name in generators.__all__:
        function = getattr(generators, name)
        doc = inspect.getdoc(function)
        if not name.startswith('generate_') or 'Every other parameter is passed' in ' '.join(doc.split()):
            continue
        described = {word for line in re.findall(r'^(\w+(?:, \w+)*) : ', doc, re.M) for word in line.split(', ')}
        missing = [word for word in inspect.signature(function).parameters if word not in described]
        print(f"  {name:32s} {', '.join(missing) if missing else 'none'}")
    formula = next(line.strip() for line in generate_windowed_oscillatory.__doc__.splitlines() if 'σ = ' in line)
    print(f"  the noise in the docstring of generate_windowed_oscillatory(): {formula}")


def part_5():
    print("PART 5. Values that the tests, the tutorials and the pages use")
    for label, call in {
        "generate_correlated_gaussians(200, 2, 1.0)": lambda: generate_correlated_gaussians(200, 2, 1.0),
        "generate_nonlinear_from_latent(200, 4, 2, 1.0)": lambda: generate_nonlinear_from_latent(200, 4, 2, 1.0),
        "generate_windowed_oscillatory(50)": lambda: generate_windowed_oscillatory(50),
        "generate_windowed_multichannel(50)": lambda: generate_windowed_multichannel(50),
        "generate_windowed_multichannel(10, n_channels=1, f_min_hz=4.0, f_max_hz=4.0)":
            lambda: generate_windowed_multichannel(10, n_channels=1, f_min_hz=4.0, f_max_hz=4.0),
        "generate_spike_pair(100)": lambda: generate_spike_pair(100),
        "generate_spike_pair(100, coding='timing')": lambda: generate_spike_pair(100, coding='timing'),
        "generate_categorical_pair(200)": lambda: generate_categorical_pair(200),
        "generate_lagged_pair(500)": lambda: generate_lagged_pair(500),
        "generate_lagged_pair(500, phi=0.0)": lambda: generate_lagged_pair(500, phi=0.0),
    }.items():
        run(label, call, pair)
    run("generate_shared_latent_gaussian(200)", lambda: generate_shared_latent_gaussian(200),
        lambda r: f"mi_rate {r[1].mi_rate():.10g} bits, data {digest(*r[0].values())}")
    run("LatentGaussian.shared(noise=0.0).snr('x')", lambda: LatentGaussian.shared(noise=0.0).snr('x'), str)


if __name__ == '__main__':
    for number, part in enumerate((part_1, part_2, part_3, part_4, part_5)):
        if number:
            print()
        part()
    print()
    print(f"{TOTALS['calls']} calls, {TOTALS['stops']} of them stop.")
