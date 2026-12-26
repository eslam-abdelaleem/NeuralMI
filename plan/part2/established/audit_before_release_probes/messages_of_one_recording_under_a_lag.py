"""What does a call say about one recording when its pairs read the recording under a lag?

The entry R154 of plan/part2/7_audit_before_release.md says that a call of the pairs of the channels of one recording
describes the recording twice under a lag. Under a lag the pairs read the recording as X and, the lag later, as Y
(engine._run_preparation_grid). This script runs the four functions that take `pairwise` on one recording without a
lag and with one, for every kind of signal, and beside them the same channels as two signals. For each call it prints

- "returns": the number of the rows of the result and the estimate of each row, or the stop of the call,
- "warns" and "logs": every warning and every line of the log that names a signal or counts dropped windows,
- "one signal named twice": how many of these messages and of the stops describe one signal twice (`_twice`),
- "the setting of the message keeps": the number of the windows (or rows) that the message gives for the setting that
  fills the most frequent pause, and beside it the number that the same call keeps with that setting.

A call groups the repeats of a warning. It shows the warning once and says how often it was raised
(neural_mi/repeats.py). The plan of the call raises a warning of the row plan at each lag. So does the plan of each
pair of a function that cuts windows. The script therefore counts such a line only when it gives more raises than the
call has such plans.

Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/messages_of_one_recording_under_a_lag.py

OUTPUT_BEFORE (commit 1bfdfde, before step F-80)
PART 1. mi on one recording of two channels with a pause (the times 0 to 299 and 700 to 999), window_size=5

mi(x, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.5498
  warns: Only 119 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 80 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199 of the 199 windows.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 80 of 199 windows were dropped (40%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199 of the 199 windows.
  one signal named twice: 0
  the setting of the message keeps: 199 of the 199 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199

mi(x, pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 0.1058 0.0000
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  one signal named twice: 2
  the setting of the message keeps: 118 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198

mi(x, pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 0.5902 0.2989
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 117 of the 198 windows. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  logs: At lag=2 the window of `x` at the time t pairs with the window of `x` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 117 of the 198 windows. The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 81 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  one signal named twice: 1
  the setting of the message keeps: 117 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198
  the setting of the message keeps: 118 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198

mi(x, pairwise=True, window_size=5, lag=-5)
  returns: 2 rows of the result | 0.0000 0.1058
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  logs: At lag=-5 the window of `x` at the time t pairs with the window of `x` at the time t - 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  one signal named twice: 2
  the setting of the message keeps: 118 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198

mi(x, pairwise=True, window_size=5, lag=[0, 5])
  returns: 3 rows of the result | 0.5498 0.1058 0.0000
  warns: Only 119 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 80 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199 of the 199 windows.
  logs: At lag=0 the window of `x` at the time t pairs with the window of `x` at the time t + 0. The lag is in the unit of the window of each signal.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 80 of 199 windows were dropped (40%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199 of the 199 windows.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  one signal named twice: 2
  the setting of the message keeps: 118 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198
  the setting of the message keeps: 199 of the 199 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199

mi(x, pairwise=True, window_size=5, step_size=1, lag=0)
  returns: 1 rows of the result | 0.8175
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 404 of 996 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 404 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 996 of the 996 windows.
  one signal named twice: 0
  the setting of the message keeps: 996 of the 996 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps [(995, 995)]

mi(x, pairwise=True, window_size=5, step_size=1, lag=3)
  returns: 2 rows of the result | 0.5886 0.1698
  logs: At lag=3 the window of `x` at the time t pairs with the window of `x` at the time t + 3. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 407 of 993 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 404 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 589 of the 993 windows. The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 404 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 589 of the 993 windows.
  one signal named twice: 2
  the setting of the message keeps: 589 of the 993 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps [(992, 992)]

mi(x, pairwise=True, window_size=5, step_size=1, training=nmi.Training(use_random_window_offset=False))
  returns: 1 rows of the result | 0.8175
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 404 of 996 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 404 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 996 of the 996 windows.
  one signal named twice: 0
  the setting of the message keeps: 996 of the 996 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 996

mi(x, pairwise=True, window_size=5, lag=5, estimator=nmi.Estimator('gaussian'))
  returns: 2 rows of the result | 0.4298 0.1401
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  one signal named twice: 2
  the setting of the message keeps: 118 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198

PART 2. The same recording with the setting that fills the pause, and with a gap_factor above the pause

mi(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 2.0607
  warns: 80 of the 199 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: '80 of the 199 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fr...' was raised 3 times in this call and shown once.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 199 windows. 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples.
  one signal named twice: 1

mi(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 1.7257 1.6909
  warns: 80 of the 198 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: '80 of the 198 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fr...' was raised 6 times in this call and shown once.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 198 windows. 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples.
  one signal named twice: 3

mi(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 2.0498 1.8765
  warns: 80 of the 198 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: '80 of the 198 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fr...' was raised 6 times in this call and shown once.
  logs: At lag=2 the window of `x` at the time t pairs with the window of `x` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 198 windows. 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples.
  one signal named twice: 3

mi(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, window_size=5, lag=2.5)
  returns: 2 rows of the result | 1.7863 1.8072
  warns: 80 of the 198 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: '80 of the 198 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fr...' was raised 6 times in this call and shown once.
  logs: At lag=2.5 the window of `x` at the time t pairs with the window of `x` at the time t + 2.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 198 windows. 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. 990 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples.
  one signal named twice: 2

mi(x with gap_factor=500, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.9870
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 199 windows. 44 kept windows of the signal `x` reach across a missing sample, because gap_factor=500 lets them. Their later values are one slot early.
  one signal named twice: 0

mi(x with gap_factor=500, pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 0.6838 0.6940
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 198 windows. 44 kept windows of the signal `x` reach across a missing sample, because gap_factor=500 lets them. Their later values are one slot early. 44 kept windows of the signal `x` reach across a missing sample, because gap_factor=500 lets them. Their later values are one slot early.
  one signal named twice: 2

mi(x with gap_factor=500, pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 0.8778 0.8116
  logs: At lag=2 the window of `x` at the time t pairs with the window of `x` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 198 windows. 44 kept windows of the signal `x` reach across a missing sample, because gap_factor=500 lets them. Their later values are one slot early. 45 kept windows of the signal `x` reach across a missing sample, because gap_factor=500 lets them. Their later values are one slot early.
  one signal named twice: 1

PART 3. conditional_mi on the recording with a third signal that has the same pause

conditional_mi(x, given=w, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 1.5440
  warns: Only 119 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 80 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119 of the 199 windows. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119 of the 199 windows.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 80 of 199 windows were dropped (40%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119 of the 199 windows. The signal `given` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119 of the 199 windows.
  one signal named twice: 0
  the setting of the message keeps: 119 of the 199 windows | the call with given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119
  the setting of the message keeps: 119 of the 199 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119

conditional_mi(x, given=w, pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 0.4417 0.1535
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 117 of the 198 windows. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 117 of the 198 windows.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `given` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. The signal `given` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 117 of the 198 windows. The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 117 of the 198 windows.
  one signal named twice: 2
  the setting of the message keeps: 117 of the 198 windows | the call with given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 117
  the setting of the message keeps: 117 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118
  the setting of the message keeps: 118 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118

PART 4. Spike times of two neurons, window_size=1

mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag=0)
  returns: 1 rows of the result | 0.0000
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  one signal named twice: 0

mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag=1.0)
  returns: 2 rows of the result | 0.0000 0.0000
  logs: At lag=1 the window of `x` at the time t pairs with the window of `x` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds; `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x` and 2 of the 600 spikes of `x`.
  one signal named twice: 1

mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag=0.5)
  returns: 2 rows of the result | 0.1934 0.0000
  warns: Only 98 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 1 window was dropped before it reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: At lag=0.5 the window of `x` at the time t pairs with the window of `x` at the time t + 0.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds; `x`: the rows that nmi.Spikes() builds.
  logs: 1 of 99 windows was dropped (1%). The signal `x` has no spike in 1 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  one signal named twice: 1

mi(nmi.Spikes(trains, duration=90), pairwise=True, window_size=1, lag=0)
  returns: 1 rows of the result | 0.0000
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: nmi.Spikes(duration=90) ends the signal `x` at 90. The windows leave out 57 of its 600 spikes, because these come after that time.
  one signal named twice: 0

mi(nmi.Spikes(trains, duration=90), pairwise=True, window_size=1, lag=1.0)
  returns: 2 rows of the result | 0.0000 0.1153
  logs: At lag=1 the window of `x` at the time t pairs with the window of `x` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds; `x`: the rows that nmi.Spikes() builds.
  logs: nmi.Spikes(duration=90) ends the signal `x` at 90. The windows leave out 57 of its 600 spikes, because these come after that time.
  logs: nmi.Spikes(duration=90) ends the signal `x` at 90. The windows leave out 57 of its 600 spikes, because these come after that time.
  one signal named twice: 2

mi(nmi.Spikes(sparse trains), pairwise=True, window_size=1, lag=0)
  returns: 1 rows of the result | 0.2198
  warns: 48 of 95 windows were dropped (51%). The signal `x` has no spike in 48 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
  warns: 1 of the 79 spikes of the signal `x` (1.3%) are exactly at the start of their window, more than nmi.Spikes(warn_window_start_spike_fraction_above=0.01) of them. A window stores such a spike as 0, the value of an empty slot, so the estimate reads it as no spike. x=nmi.Spikes(data, start_pad_fraction=0.05) stores every spike 5% of a window later, so that no spike is stored as 0.
  warns: Only 47 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 48 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 0

mi(nmi.Spikes(sparse trains), pairwise=True, window_size=1, lag=1.0)
  returns: 2 rows of the result | 0.2725 0.1966
  warns: 72 of 94 windows were dropped (77%). The signal `x` has no spike in 48 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. The signal `x` has no spike in 48 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
  warns: Only 22 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 72 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: At lag=1 the window of `x` at the time t pairs with the window of `x` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds; `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0.337829 to 95.921 that every signal covers, so they leave out 1 of the 80 spikes of `x`.
  one signal named twice: 2

mi(nmi.Spikes(sparse trains), pairwise=True, window_size=1, lag=0.5)
  returns: 2 rows of the result | 0.1349 0.3082
  warns: 61 of 95 windows were dropped (64%). The signal `x` has no spike in 48 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. The signal `x` has no spike in 48 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
  warns: 1 of the 63 spikes of the signal `x` (1.6%) are exactly at the start of their window, more than nmi.Spikes(warn_window_start_spike_fraction_above=0.01) of them. A window stores such a spike as 0, the value of an empty slot, so the estimate reads it as no spike. x=nmi.Spikes(data, start_pad_fraction=0.05) stores every spike 5% of a window later, so that no spike is stored as 0.
  warns: Only 34 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 61 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: At lag=0.5 the window of `x` at the time t pairs with the window of `x` at the time t + 0.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds; `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 2

mi(nmi.Spikes(sparse trains, warn_window_start_spike_fraction_above=0.0001), pairwise=True, window_size=1, lag=0)
  returns: 1 rows of the result | 0.2198
  warns: 48 of 95 windows were dropped (51%). The signal `x` has no spike in 48 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
  warns: 1 of the 79 spikes of the signal `x` (1.3%) are exactly at the start of their window, more than nmi.Spikes(warn_window_start_spike_fraction_above=0.0001) of them. A window stores such a spike as 0, the value of an empty slot, so the estimate reads it as no spike. x=nmi.Spikes(data, start_pad_fraction=0.05) stores every spike 5% of a window later, so that no spike is stored as 0.
  warns: Only 47 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 48 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 0

mi(nmi.Spikes(sparse trains, warn_window_start_spike_fraction_above=0.0001), pairwise=True, window_size=1, lag=0.5)
  returns: 2 rows of the result | 0.1349 0.3082
  warns: 61 of 95 windows were dropped (64%). The signal `x` has no spike in 48 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. The signal `x` has no spike in 48 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
  warns: 1 of the 63 spikes of the signal `x` (1.6%) are exactly at the start of their window, more than nmi.Spikes(warn_window_start_spike_fraction_above=0.0001) of them. A window stores such a spike as 0, the value of an empty slot, so the estimate reads it as no spike. x=nmi.Spikes(data, start_pad_fraction=0.05) stores every spike 5% of a window later, so that no spike is stored as 0.
  warns: Only 34 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 61 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: At lag=0.5 the window of `x` at the time t pairs with the window of `x` at the time t + 0.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds; `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 2

mi(nmi.Spikes(trains, max_spikes_per_window=2), pairwise=True, window_size=1, lag=0)
  returns: 1 rows of the result | 0.0070
  warns: The fullest window of the signal `x` needs 10 slots, more than the 2 that nmi.Spikes(max_spikes_per_window=2) keeps. The cap drops 250 of the 594 spikes in the windows of the signal (42.1%).
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  one signal named twice: 0

mi(nmi.Spikes(trains, max_spikes_per_window=2), pairwise=True, window_size=1, lag=1.0)
  returns: 2 rows of the result | 0.0000 0.0000
  warns: The fullest window of the signal `x` needs 10 slots, more than the 2 that nmi.Spikes(max_spikes_per_window=2) keeps. The cap drops 249 of the 589 spikes in the windows of the signal (42.3%).
  warns: 'The fullest window of the signal `x` needs 10 slots, more than the 2 that nmi.Spikes(max_s...' was raised 2 times in this call and shown once.
  logs: At lag=1 the window of `x` at the time t pairs with the window of `x` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds; `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x` and 2 of the 600 spikes of `x`.
  one signal named twice: 2

mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag=0, estimator=nmi.Estimator('gaussian'))
  returns: 1 rows of the result | 0.4714
  warns: nmi.Estimator('gaussian') reads the covariance of the rows. The rows of `x` hold spike times padded to a common length, so their covariance has no meaning. Give the spikes a bin_size, as in nmi.Spikes(data, bin_size=...), so that the rows hold counts.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  one signal named twice: 0

mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag=1.0, estimator=nmi.Estimator('gaussian'))
  returns: 2 rows of the result | 0.4532 0.5936
  warns: nmi.Estimator('gaussian') reads the covariance of the rows. The rows of `x` and `x` hold spike times padded to a common length, so their covariance has no meaning. Give the spikes a bin_size, as in nmi.Spikes(data, bin_size=...), so that the rows hold counts.
  logs: At lag=1 the window of `x` at the time t pairs with the window of `x` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds; `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x` and 2 of the 600 spikes of `x`.
  one signal named twice: 2

PART 5. Labels of two channels with the pause, and labels with time stamps off the clock

mi(nmi.Categorical(labels, timestamps=t), pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.0000
  warns: Only 119 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 80 windows were dropped before they reached the estimator.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds.
  logs: 80 of 199 windows were dropped (40%). The signal `x` has no label in 80 of them.
  one signal named twice: 0

mi(nmi.Categorical(labels, timestamps=t), pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 0.0328 0.0000
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds; `x`: the rows that nmi.Categorical() builds.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has no label in 80 of them. The signal `x` has no label in 80 of them.
  one signal named twice: 2

mi(nmi.Categorical(labels, timestamps=t off the clock), pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.0000
  warns: 85 of the 595 labels of the kept windows of the signal `x` are stamped far from the time of their slot (more than 0.8 slots before it or more than 0.7 slots after it). The call reads a categorical signal as samples on a clock. A label whose time stamp lies off that clock can then go into another window than the window that it is stamped in. x=nmi.Categorical(data, reading_method='timestamps') reads each label at its time stamp.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds.
  one signal named twice: 0

mi(nmi.Categorical(labels, timestamps=t off the clock), pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 0.0261 0.0000
  warns: 84 of the 590 labels of the kept windows of the signal `x` are stamped far from the time of their slot (more than 0.8 slots before it or more than 0.7 slots after it). The call reads a categorical signal as samples on a clock. A label whose time stamp lies off that clock can then go into another window than the window that it is stamped in. x=nmi.Categorical(data, reading_method='timestamps') reads each label at its time stamp.
  warns: '84 of the 590 labels of the kept windows of the signal `x` are stamped far from the time o...' was raised 6 times in this call and shown once.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds; `x`: the rows that nmi.Categorical() builds.
  one signal named twice: 2

mi(nmi.Categorical(labels, timestamps=t, min_coverage_fraction=0.9), pairwise=True, window_size=7, lag=0)
  returns: 1 rows of the result | 0.0000
  warns: Only 83 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 58 windows were dropped before they reached the estimator. A lower min_coverage_fraction, as in x=nmi.Categorical(data, min_coverage_fraction=...), keeps them.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds.
  logs: 58 of 141 windows were dropped (41%). The signal `x` has no label in 57 of them. The signal `x` has labels in fewer than 7 of the 7 slots of 1 of them (min_coverage_fraction=0.9). A lower min_coverage_fraction, as in x=nmi.Categorical(data, min_coverage_fraction=...), keeps them.
  one signal named twice: 0

mi(nmi.Categorical(labels, timestamps=t, min_coverage_fraction=0.9), pairwise=True, window_size=7, lag=7)
  returns: 2 rows of the result | 0.0428 0.0000
  warns: Only 81 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 59 windows were dropped before they reached the estimator. A lower min_coverage_fraction, as in x=nmi.Categorical(data, min_coverage_fraction=...), keeps them. A lower min_coverage_fraction, as in x=nmi.Categorical(data, min_coverage_fraction=...), keeps them.
  logs: At lag=7 the window of `x` at the time t pairs with the window of `x` at the time t + 7. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds; `x`: the rows that nmi.Categorical() builds.
  logs: 59 of 140 windows were dropped (42%). The signal `x` has no label in 57 of them. The signal `x` has labels in fewer than 7 of the 7 slots of 1 of them (min_coverage_fraction=0.9). A lower min_coverage_fraction, as in x=nmi.Categorical(data, min_coverage_fraction=...), keeps them. The signal `x` has no label in 57 of them. The signal `x` has labels in fewer than 7 of the 7 slots of 1 of them (min_coverage_fraction=0.9). A lower min_coverage_fraction, as in x=nmi.Categorical(data, min_coverage_fraction=...), keeps them.
  one signal named twice: 2

PART 6. A window and a lag that are no whole number of samples (sample_rate=10, and the recording with the pause)

mi(nmi.Continuous(values, sample_rate=10), pairwise=True, window_size=0.55, lag=0)
  returns: 1 rows of the result | 0.5315
  warns: In samples of the signal `x`, window_size=0.55 is 5.5. Each window takes 6 samples. The windows step by 6 samples.
  warns: In samples of the signals `x` and `x`, window_size=0.55 is 5.5. Each window takes 6 samples. The windows step by 6 samples.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 1

mi(nmi.Continuous(values, sample_rate=10), pairwise=True, window_size=0.55, lag=0.5)
  returns: 2 rows of the result | 0.3245 0.0077
  warns: In samples of the signals `x` and `x`, window_size=0.55 is 5.5. Each window takes 6 samples. The windows step by 6 samples.
  warns: 'In samples of the signals `x` and `x`, window_size=0.55 is 5.5' was raised 3 times in this call and shown once.
  logs: At lag=0.5 the window of `x` at the time t pairs with the window of `x` at the time t + 0.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 3

mi(nmi.Continuous(values, sample_rate=10), pairwise=True, window_size=0.55, lag=0.25)
  returns: 2 rows of the result | 0.5416 0.3967
  warns: In samples of the signal `x`, window_size=0.55 is 5.5. Each window takes 6 samples. The windows step by 6 samples.
  warns: In samples of the signal `x`, window_size=0.55 and lag=0.25 are 5.5 and 2.5. Each window takes 6 samples. The windows step by 6 samples. The call uses a lag of 2 samples (0.2).
  warns: 'In samples of the signal `x`, window_size=0.55 is 5.5' was raised 3 times in this call and shown once.
  warns: 'In samples of the signal `x`, window_size=0.55 and lag=0.25 are 5.5 and 2.5' was raised 3 times in this call and shown once.
  logs: At lag=0.25 the window of `x` at the time t pairs with the window of `x` at the time t + 0.25. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 1

mi(x, pairwise=True, window_size=5.5, lag=0)
  returns: 1 rows of the result | 0.5628
  warns: In samples of the signal `x`, window_size=5.5 is 5.5. Each window takes 6 samples. The windows start 5.5 apart in time. A window starts up to 0.5 away from the first sample that it reads. A step that is a multiple of 1 is a whole number of samples of every signal.
  warns: Only 106 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 74 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 180 of the 180 windows.
  warns: In samples of the signals `x` and `x`, window_size=5.5 is 5.5. Each window takes 6 samples. The windows start 5.5 apart in time. A window starts up to 0.5 away from the first sample that it reads. A step that is a multiple of 1 is a whole number of samples of every signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 74 of 180 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 74 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 180 of the 180 windows.
  one signal named twice: 1

mi(x, pairwise=True, window_size=5.5, lag=2.5)
  returns: 2 rows of the result | 0.2111 0.0000
  warns: In samples of the signal `x`, window_size=5.5 is 5.5. Each window takes 6 samples. The windows start 5.5 apart in time. A window starts up to 0.5 away from the first sample that it reads. A step that is a multiple of 1 is a whole number of samples of every signal.
  warns: In samples of the signal `x`, window_size=5.5 and lag=2.5 are 5.5 and 2.5. Each window takes 6 samples. The windows start 5.5 apart in time. A window starts up to 0.5 away from the first sample that it reads. A step that is a multiple of 1 is a whole number of samples of every signal. The call uses a lag of 2 samples.
  warns: Only 106 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 74 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 107 of the 180 windows. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 106 of the 180 windows.
  warns: 'In samples of the signal `x`, window_size=5.5 is 5.5' was raised 3 times in this call and shown once.
  warns: 'In samples of the signal `x`, window_size=5.5 and lag=2.5 are 5.5 and 2.5' was raised 3 times in this call and shown once.
  logs: At lag=2.5 the window of `x` at the time t pairs with the window of `x` at the time t + 2.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 74 of 180 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 74 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 107 of the 180 windows. The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 73 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 106 of the 180 windows.
  one signal named twice: 1

PART 7. The data check on a recording with a constant channel and a channel of the scale 1000

mi(x, pairwise=True, window_size=5, lag=0, model=nmi.Model(use_input_scaling=False))
  returns: 3 rows of the result | 0.1641 0.5498 0.0000
  warns: The signal `x` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
  warns: The channels of the signal `x` have a typical scale of 494, more than a factor of Preprocessing(warn_scale_factor_above=10) from unit scale. The networks start from weights sized for inputs near unit scale, so the estimate depends on the units. The same dependence can give an estimate close to its value at unit scale and close to 0 far from it. Model(use_input_scaling=True), the default, centres and scales each channel of a continuous signal inside the network. Preprocessing(channel_transform='std') does so before the rows are built. Both leave every quantity unchanged.
  warns: The standard deviations of the channels of the signal `x` span a factor of 788, more than Preprocessing(warn_scale_spread_above=10). The encoders leave the channels as they are. The loudest channels then dominate what the networks receive, so the estimate can miss information that the quiet ones carry. Model(use_input_scaling=True), the default, scales each channel to unit scale inside the network and so gives every channel the same weight. That is right when the scales differ only by units. When a channel is quiet because it carries little, scaling lifts its noise to the level of the signal, so the network needs more rows to learn to ignore it.
  logs: Data check for pairwise=True: `x`: 3 channels, scale 1.25 to 987.
  one signal named twice: 0

mi(x, pairwise=True, window_size=5, lag=5, model=nmi.Model(use_input_scaling=False))
  returns: 6 rows of the result | 0.0415 0.1224 0.0000 0.0109 0.0000 0.0306
  warns: The signal `x` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
  warns: The channels of the signal `x` have a typical scale of 494, more than a factor of Preprocessing(warn_scale_factor_above=10) from unit scale. The networks start from weights sized for inputs near unit scale, so the estimate depends on the units. The same dependence can give an estimate close to its value at unit scale and close to 0 far from it. Model(use_input_scaling=True), the default, centres and scales each channel of a continuous signal inside the network. Preprocessing(channel_transform='std') does so before the rows are built. Both leave every quantity unchanged.
  warns: The standard deviations of the channels of the signal `x` span a factor of 788, more than Preprocessing(warn_scale_spread_above=10). The encoders leave the channels as they are. The loudest channels then dominate what the networks receive, so the estimate can miss information that the quiet ones carry. Model(use_input_scaling=True), the default, scales each channel to unit scale inside the network and so gives every channel the same weight. That is right when the scales differ only by units. When a channel is quiet because it carries little, scaling lifts its noise to the level of the signal, so the network needs more rows to learn to ignore it.
  warns: 'The signal `x` has constant channel(s) [1]' was raised 2 times in this call and shown once.
  warns: 'The channels of the signal `x` have a typical scale of 494, more than a factor of Preproce...' was raised 2 times in this call and shown once.
  warns: 'The standard deviations of the channels of the signal `x` span a factor of 788, more than...' was raised 2 times in this call and shown once.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 3 channels, scale 1.25 to 987; `x`: 3 channels, scale 1.25 to 987.
  one signal named twice: 4

PART 8. The quantities over time on one recording, history_window=3

transfer_entropy(x, pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.2607
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 403 of 997 rows were dropped (40%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 403 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 997 of the 997 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0
  the setting of the message keeps: 997 of the 997 rows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 997

transfer_entropy(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.1890
  warns: 400 of the 1000 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: Channel 0 of the signal `x` has heavy tails. In it, the standard deviation exceeds Preprocessing(warn_heavy_tail_above=1.5) interquartile ranges. Scaling divides by the standard deviation. The extreme values set it, so most values of such a channel end up close together. Preprocessing(channel_transform='copula') maps each channel through its ranks to a normal distribution before the rows are built. That leaves every quantity unchanged.
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.772 to 1.06, centred and scaled channel by channel by its encoder, own past predicts up to 13.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 997 rows. 400 values of the kept rows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0

transfer_entropy(nmi.Spikes(trains, bin_size=1), pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.0266
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  logs: Data check for transfer_entropy(): `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 0

transfer_entropy(an array, pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.2582
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_transfer_entropy(x, given=w, pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.3258
  logs: Data check for conditional_transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 403 of 997 rows were dropped (40%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 403 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 595 of the 997 rows. The signal `given` has a pause longer than 1.5 sample periods (gap_factor) inside 402 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 594 of the 997 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0
  the setting of the message keeps: 594 of the 997 rows | the call with given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 594
  the setting of the message keeps: 595 of the 997 rows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 595

transfer_entropy(x, pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0049
  logs: At lag=2 step t of `x` pairs with step t + 2 of `x`. The lag counts steps of the grid of the function.
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 405 of 995 rows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 405 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 995 of the 995 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 1
  the setting of the message keeps: 995 of the 995 rows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 995

transfer_entropy(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0000
  warns: 400 of the 1000 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: Channel 0 of the signal `x` has heavy tails. In it, the standard deviation exceeds Preprocessing(warn_heavy_tail_above=1.5) interquartile ranges. Scaling divides by the standard deviation. The extreme values set it, so most values of such a channel end up close together. Preprocessing(channel_transform='copula') maps each channel through its ranks to a normal distribution before the rows are built. That leaves every quantity unchanged.
  warns: '400 of the 1000 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_...' was raised 2 times in this call and shown once.
  warns: 'Channel 0 of the signal `x` has heavy tails' was raised 2 times in this call and shown once.
  logs: At lag=2 step t of `x` pairs with step t + 2 of `x`. The lag counts steps of the grid of the function.
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.772 to 1.06, centred and scaled channel by channel by its encoder, own past predicts up to 13.0% of a channel's variance; `x`: 2 channels, scale 0.772 to 1.06, centred and scaled channel by channel by its encoder, own past predicts up to 13.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 995 rows. 400 values of the kept rows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 3

transfer_entropy(nmi.Spikes(trains, bin_size=1), pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0180
  logs: At lag=2 step t of `x` pairs with step t + 2 of `x`. The lag counts steps of the grid of the function.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x` and 2 of the 600 spikes of `x`.
  logs: Data check for transfer_entropy(): `x`: the rows that nmi.Spikes() builds; `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 1

transfer_entropy(an array, pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0003
  logs: At lag=2 step t of `x` pairs with step t + 2 of `x`. The lag counts steps of the grid of the function.
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 1

conditional_transfer_entropy(x, given=w, pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0006
  logs: At lag=2 step t of `x` pairs with step t + 2 of `given`. The lag counts steps of the grid of the function.
  logs: Data check for conditional_transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 405 of 995 rows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 405 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593 of the 995 rows. The signal `given` has a pause longer than 1.5 sample periods (gap_factor) inside 402 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 590 of the 995 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 1
  the setting of the message keeps: 590 of the 995 rows | the call with given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 590
  the setting of the message keeps: 593 of the 995 rows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593

PART 9. Rows that are built already and an array without a clock

mi(rows of the shape (119, 2, 5), pairwise=True, lag=0)
  returns: 1 rows of the result | 0.5498
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(an array, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.5498
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(nmi.Continuous(values, gap_factor=3), pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.5498
  warns: Settings of nmi.Continuous() of the signal `x` given but not used: gap_factor. gap_factor sets which pause between two time stamps is a hole. The signal has no time stamps. Remove it from the record.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_mi(an array, given=an array of 500 samples, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 1.5580
  warns: The signals `x` and `given` have no clock and differ in length. `x` has 600 samples and `given` has 500. The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x`. Signals of different length can have different sample rates. A record with its rate, as in nmi.Continuous(data, sample_rate=...), puts each signal on a clock of its own.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(rows of the shape (119, 2, 5), pairwise=True, lag=2)
  returns: 2 rows of the result | 0.0000 0.0249
  logs: At lag=2 row i of `x` pairs with row i + 2 of `x`.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 1

mi(an array, pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 0.5759 0.3359
  logs: At lag=2 the window of `x` at the time t pairs with the window of `x` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 1

mi(nmi.Continuous(values, gap_factor=3), pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 0.5759 0.3359
  warns: Settings of nmi.Continuous() of the signal `x` given but not used: gap_factor. gap_factor sets which pause between two time stamps is a hole. The signal has no time stamps. Remove it from the record.
  warns: 'Settings of nmi.Continuous() of the signal `x` given but not used: gap_factor' was raised 2 times in this call and shown once.
  logs: At lag=2 the window of `x` at the time t pairs with the window of `x` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 2

conditional_mi(an array, given=an array of 500 samples, pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 1.6079 0.9283
  warns: The signals `x`, `given` and `x` have no clock and differ in length. `x` has 600 samples, `given` has 500 and `x` has 600. The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x` and the last 100 samples of `x`. Signals of different length can have different sample rates. A record with its rate, as in nmi.Continuous(data, sample_rate=...), puts each signal on a clock of its own.
  logs: At lag=2 the window of `x` at the time t pairs with the window of `given` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 2

PART 10. Calls that stop

mi(x of 40 samples, pairwise=True, window_size=5, lag=60)
  returns: ValueError: The signals hold no window of 5 with a step of 5 with lag=60. At this lag the windows of `x` start at its sample 60. The signal holds 40 samples.
  logs: At lag=60 the window of `x` at the time t pairs with the window of `x` at the time t + 60. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 1

mi(x of 40 samples, pairwise=True, window_size=50, lag=5)
  returns: ValueError: The signals hold no window of 50 with a step of 50 with lag=5. At this lag the windows of `x` start at its sample 5. The signal holds 40 samples.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 1

mi(x of 40 samples with a pause, pairwise=True, window_size=50, lag=0)
  returns: ValueError: The signals hold no window of 50 with a step of 50. A window takes 50 samples of the signal `x` at its sample period of 1. The signal holds 40 samples.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(x of 40 samples with a pause, pairwise=True, window_size=50, lag=5)
  returns: ValueError: The signals hold no window of 50 with a step of 50 with lag=5. A window takes 50 samples of the signal `x` at its sample period of 1. The signal holds 40 samples. A window takes 50 samples of the signal `x` at its sample period of 1. The signal holds 40 samples.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 2

mi(x with a pause after every sample, pairwise=True, window_size=5, lag=5)
  returns: ValueError: nmi.Continuous() of `x` gives its period twice: 1 by sample_rate=1 and 3 by its timestamps. The two periods differ by 66.7% of the period of the timestamps. They may differ by 1 % at most. Pass the timestamps alone, or a sample_rate that agrees with them.
  one signal named twice: 0

mi(an array of 40 samples, pairwise=True, window_size=5, lag=60)
  returns: ValueError: The signals hold no window of 5 with a step of 5 with lag=60. At this lag the windows of `x` start at its sample 60. The signal holds 40 samples.
  logs: At lag=60 the window of `x` at the time t pairs with the window of `x` at the time t + 60. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 1

mi(rows that are built already, pairwise=True, lag=500)
  returns: ValueError: The signals hold no row with lag=500. A lag of rows given pairs row i of `x` with row i + 500 of `x`. The signals hold 119 rows.
  logs: At lag=500 row i of `x` pairs with row i + 500 of `x`.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 1

conditional_mi(rows that are built already, given=rows, pairwise=True, lag=500)
  returns: ValueError: The signals hold no row with lag=500. A lag of rows given pairs row i of `x` with row i + 500 of `given` and `x`. The signals hold 119 rows.
  logs: At lag=500 row i of `x` pairs with row i + 500 of `given`.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.965 to 0.965, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 1

PART 11. Messages and stops that list the signals: a third signal of another length

conditional_transfer_entropy(an array, given=an array of 500 samples, pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.3338
  warns: The signals `x` and `given` have no clock and differ in length. `x` has 600 samples and `given` has 500. The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x`. Signals of different length can have different sample rates. A record with its rate, as in nmi.Continuous(data, sample_rate=...), puts each signal on a clock of its own.
  logs: Data check for conditional_transfer_entropy(): `x`: 2 channels, scale 1 to 1.27, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_mi(rows of the shape (119, 2, 5), given=100 rows, pairwise=True, lag=0)
  returns: DataShapeError: The signals given as rows built already differ in their number of rows. `x` has 119 and `given` has 100. Rows built before the call must come one per row of every other signal. Pass the signals raw, as records or with a window of the call, to put them on one grid.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_mi(rows of the shape (119, 2, 5), given=nmi.Continuous(w, sample_rate=1), pairwise=True, window_size=5, lag=0)
  returns: ValueError: A signal given as rows built already cannot share a call with a signal that a window cuts. The signal `x` is built already. The signal `given` is cut by a window. Rows built already have no time axis to align windows against. Pass every signal so that the window of the call cuts it, or build the rows of every signal (create_dataset builds them on one grid) and pass them all as rows.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_transfer_entropy(an array, given=an array of 500 samples, pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0021
  warns: The signals `x`, `given` and `x` have no clock and differ in length. `x` has 600 samples, `given` has 500 and `x` has 600. The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x` and the last 100 samples of `x`. Signals of different length can have different sample rates. A record with its rate, as in nmi.Continuous(data, sample_rate=...), puts each signal on a clock of its own.
  logs: At lag=2 step t of `x` pairs with step t + 2 of `given`. The lag counts steps of the grid of the function.
  logs: Data check for conditional_transfer_entropy(): `x`: 2 channels, scale 1 to 1.27, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `x`: 2 channels, scale 1 to 1.27, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 2

conditional_mi(rows of the shape (119, 2, 5), given=100 rows, pairwise=True, lag=2)
  returns: DataShapeError: The signals given as rows built already differ in their number of rows. `x` has 119, `given` has 100 and `x` has 119. Rows built before the call must come one per row of every other signal. Pass the signals raw, as records or with a window of the call, to put them on one grid.
  logs: At lag=2 row i of `x` pairs with row i + 2 of `given`.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 2

conditional_mi(rows of the shape (119, 2, 5), given=nmi.Continuous(w, sample_rate=1), pairwise=True, window_size=5, lag=2)
  returns: ValueError: A signal given as rows built already cannot share a call with a signal that a window cuts. The signals `x` and `x` are built already. The signal `given` is cut by a window. Rows built already have no time axis to align windows against. Pass every signal so that the window of the call cuts it, or build the rows of every signal (create_dataset builds them on one grid) and pass them all as rows.
  logs: At lag=2 the window of `x` at the time t pairs with the window of `given` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 2

PART 12. The same channels as two signals, and the recording as both signals

mi(x0, x1, window_size=5, lag=5)
  returns: 1 rows of the result | 0.1058
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. An interpolation fills the most frequent of them. y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `y` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for mi(): `x`: 1 channel, scale 0.987 to 0.987, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.25 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. The signal `y` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  one signal named twice: 0
  the setting of the message keeps: 118 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118
  the setting of the message keeps: 118 of the 198 windows | the call with y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118

mi(x, x, pairwise=[(0, 1)], window_size=5, lag=5)
  returns: 1 rows of the result | 0.1058
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. An interpolation fills the most frequent of them. y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `y` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `y`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. The signal `y` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  one signal named twice: 0
  the setting of the message keeps: 118 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118
  the setting of the message keeps: 118 of the 198 windows | the call with y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118

transfer_entropy(source=x0, target=x1, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0049
  logs: At lag=2 step t of `source` pairs with step t + 2 of `target`. The lag counts steps of the grid of the function.
  logs: Data check for transfer_entropy(): `source`: 1 channel, scale 0.987 to 0.987, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `target`: 1 channel, scale 1.25 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 405 of 995 rows were dropped (41%). The signal `source` has a pause longer than 1.5 sample periods (gap_factor) inside 402 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. source=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 592 of the 995 rows. The signal `target` has a pause longer than 1.5 sample periods (gap_factor) inside 403 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. target=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593 of the 995 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0
  the setting of the message keeps: 592 of the 995 rows | the call with source=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 592
  the setting of the message keeps: 593 of the 995 rows | the call with target=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593

transfer_entropy(source=x, target=x, pairwise=[(0, 1)], history_window=3, lag=2)
  returns: 1 rows of the result | 0.0049
  logs: At lag=2 step t of `source` pairs with step t + 2 of `target`. The lag counts steps of the grid of the function.
  logs: Data check for transfer_entropy(): `source`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `target`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 405 of 995 rows were dropped (41%). The signal `source` has a pause longer than 1.5 sample periods (gap_factor) inside 402 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. source=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 592 of the 995 rows. The signal `target` has a pause longer than 1.5 sample periods (gap_factor) inside 403 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. target=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593 of the 995 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0
  the setting of the message keeps: 592 of the 995 rows | the call with source=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 592
  the setting of the message keeps: 593 of the 995 rows | the call with target=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593

mi(nmi.Spikes(train 0), nmi.Spikes(train 1), window_size=1, lag=1.0)
  returns: 1 rows of the result | 0.0000
  warns: Only 85 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 13 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. y=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: At lag=1 the window of `x` at the time t pairs with the window of `y` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for mi(): `x`: the rows that nmi.Spikes() builds; `y`: the rows that nmi.Spikes() builds.
  logs: 13 of 98 windows were dropped (13%). The signal `x` has no spike in 10 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. The signal `y` has no spike in 4 of them. y=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 1 of the 300 spikes of `x` and 1 of the 300 spikes of `y`.
  one signal named twice: 0

TOTALS. 82 calls. 82 messages name one signal twice. 9 of the 30 settings that a message names keep another number of windows or rows than the message gives.

OUTPUT_AFTER (step F-80)
PART 1. mi on one recording of two channels with a pause (the times 0 to 299 and 700 to 999), window_size=5

mi(x, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.5498
  warns: Only 119 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 80 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199 of the 199 windows.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 80 of 199 windows were dropped (40%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199 of the 199 windows.
  one signal named twice: 0
  the setting of the message keeps: 199 of the 199 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199

mi(x, pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 0.1058 0.0000
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198 of the 198 windows.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 81 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198 of the 198 windows.
  one signal named twice: 0
  the setting of the message keeps: 198 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198

mi(x, pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 0.5902 0.2989
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198 of the 198 windows.
  logs: At lag=2 the window of `x` at the time t pairs with the window of `x` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 81 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198 of the 198 windows.
  one signal named twice: 0
  the setting of the message keeps: 198 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198

mi(x, pairwise=True, window_size=5, lag=-5)
  returns: 2 rows of the result | 0.0000 0.1058
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198 of the 198 windows.
  logs: At lag=-5 the window of `x` at the time t pairs with the window of `x` at the time t - 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 81 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198 of the 198 windows.
  one signal named twice: 0
  the setting of the message keeps: 198 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198

mi(x, pairwise=True, window_size=5, lag=[0, 5])
  returns: 3 rows of the result | 0.5498 0.1058 0.0000
  warns: Only 119 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 80 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199 of the 199 windows.
  logs: At lag=0 the window of `x` at the time t pairs with the window of `x` at the time t + 0. The lag is in the unit of the window of each signal.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 80 of 199 windows were dropped (40%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199 of the 199 windows.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 81 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198 of the 198 windows.
  one signal named twice: 0
  the setting of the message keeps: 198 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198
  the setting of the message keeps: 199 of the 199 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 199

mi(x, pairwise=True, window_size=5, step_size=1, lag=0)
  returns: 1 rows of the result | 0.8175
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 404 of 996 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 404 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 996 of the 996 windows.
  one signal named twice: 0
  the setting of the message keeps: 996 of the 996 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps [(995, 995)]

mi(x, pairwise=True, window_size=5, step_size=1, lag=3)
  returns: 2 rows of the result | 0.5886 0.1698
  logs: At lag=3 the window of `x` at the time t pairs with the window of `x` at the time t + 3. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 407 of 993 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 407 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 993 of the 993 windows.
  one signal named twice: 0
  the setting of the message keeps: 993 of the 993 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps [(992, 992)]

mi(x, pairwise=True, window_size=5, step_size=1, training=nmi.Training(use_random_window_offset=False))
  returns: 1 rows of the result | 0.8175
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 404 of 996 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 404 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 996 of the 996 windows.
  one signal named twice: 0
  the setting of the message keeps: 996 of the 996 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 996

mi(x, pairwise=True, window_size=5, lag=5, estimator=nmi.Estimator('gaussian'))
  returns: 2 rows of the result | 0.4298 0.1401
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198 of the 198 windows.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 81 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198 of the 198 windows.
  one signal named twice: 0
  the setting of the message keeps: 198 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 198

PART 2. The same recording with the setting that fills the pause, and with a gap_factor above the pause

mi(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 2.0607
  warns: 80 of the 199 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: '80 of the 199 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fr...' was raised 2 times in this call and shown once.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 199 windows. 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples.
  one signal named twice: 0

mi(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 1.7257 1.6909
  warns: 80 of the 199 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: '80 of the 199 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fr...' was raised 3 times in this call and shown once.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 198 windows. 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples.
  one signal named twice: 0

mi(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 2.0498 1.8765
  warns: 161 of the 396 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 159 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: '161 of the 396 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_f...' was raised 3 times in this call and shown once.
  logs: At lag=2 the window of `x` at the time t pairs with the window of `x` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 198 windows. 800 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples.
  one signal named twice: 0

mi(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, window_size=5, lag=2.5)
  returns: 2 rows of the result | 1.7863 1.8072
  warns: 161 of the 396 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 278 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: '161 of the 396 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_f...' was raised 3 times in this call and shown once.
  logs: At lag=2.5 the window of `x` at the time t pairs with the window of `x` at the time t + 2.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 198 windows. 1390 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples.
  one signal named twice: 0

mi(x with gap_factor=500, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.9870
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 199 windows. 44 kept windows of the signal `x` reach across a missing sample, because gap_factor=500 lets them. Their later values are one slot early.
  one signal named twice: 0

mi(x with gap_factor=500, pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 0.6838 0.6940
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 198 windows. 44 kept windows of the signal `x` reach across a missing sample, because gap_factor=500 lets them. Their later values are one slot early.
  one signal named twice: 0

mi(x with gap_factor=500, pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 0.8778 0.8116
  logs: At lag=2 the window of `x` at the time t pairs with the window of `x` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 198 windows. 89 kept windows of the signal `x` reach across a missing sample, because gap_factor=500 lets them. Their later values are one slot early.
  one signal named twice: 0

PART 3. conditional_mi on the recording with a third signal that has the same pause

conditional_mi(x, given=w, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 1.5440
  warns: Only 119 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 80 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119 of the 199 windows. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119 of the 199 windows.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 80 of 199 windows were dropped (40%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119 of the 199 windows. The signal `given` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119 of the 199 windows.
  one signal named twice: 0
  the setting of the message keeps: 119 of the 199 windows | the call with given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119
  the setting of the message keeps: 119 of the 199 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 119

conditional_mi(x, given=w, pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 0.4417 0.1535
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 117 of the 198 windows.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `given` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 81 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. The signal `given` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 117 of the 198 windows.
  one signal named twice: 0
  the setting of the message keeps: 117 of the 198 windows | the call with given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 117
  the setting of the message keeps: 118 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118

PART 4. Spike times of two neurons, window_size=1

mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag=0)
  returns: 1 rows of the result | 0.0000
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  one signal named twice: 0

mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag=1.0)
  returns: 2 rows of the result | 0.0000 0.0000
  logs: At lag=1 the window of `x` at the time t pairs with the window of `x` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  one signal named twice: 0

mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag=0.5)
  returns: 2 rows of the result | 0.1934 0.0000
  warns: Only 98 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 1 window was dropped before it reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: At lag=0.5 the window of `x` at the time t pairs with the window of `x` at the time t + 0.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: 1 of 99 windows was dropped (1%). The signal `x` has no spike in 1 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  one signal named twice: 0

mi(nmi.Spikes(trains, duration=90), pairwise=True, window_size=1, lag=0)
  returns: 1 rows of the result | 0.0000
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: nmi.Spikes(duration=90) ends the signal `x` at 90. The windows leave out 57 of its 600 spikes, because these come after that time.
  one signal named twice: 0

mi(nmi.Spikes(trains, duration=90), pairwise=True, window_size=1, lag=1.0)
  returns: 2 rows of the result | 0.0000 0.1153
  logs: At lag=1 the window of `x` at the time t pairs with the window of `x` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: nmi.Spikes(duration=90) ends the signal `x` at 90. The windows leave out 57 of its 600 spikes, because these come after that time.
  one signal named twice: 0

mi(nmi.Spikes(sparse trains), pairwise=True, window_size=1, lag=0)
  returns: 1 rows of the result | 0.2198
  warns: 48 of 95 windows were dropped (51%). The signal `x` has no spike in 48 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
  warns: 1 of the 79 spikes of the signal `x` (1.3%) are exactly at the start of their window, more than nmi.Spikes(warn_window_start_spike_fraction_above=0.01) of them. A window stores such a spike as 0, the value of an empty slot, so the estimate reads it as no spike. x=nmi.Spikes(data, start_pad_fraction=0.05) stores every spike 5% of a window later, so that no spike is stored as 0.
  warns: Only 47 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 48 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 0

mi(nmi.Spikes(sparse trains), pairwise=True, window_size=1, lag=1.0)
  returns: 2 rows of the result | 0.2725 0.1966
  warns: 72 of 94 windows were dropped (77%). The signal `x` has no spike in 72 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
  warns: Only 22 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 72 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: At lag=1 the window of `x` at the time t pairs with the window of `x` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 0

mi(nmi.Spikes(sparse trains), pairwise=True, window_size=1, lag=0.5)
  returns: 2 rows of the result | 0.1349 0.3082
  warns: 61 of 95 windows were dropped (64%). The signal `x` has no spike in 61 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
  warns: Only 34 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 61 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: At lag=0.5 the window of `x` at the time t pairs with the window of `x` at the time t + 0.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 0

mi(nmi.Spikes(sparse trains, warn_window_start_spike_fraction_above=0.0001), pairwise=True, window_size=1, lag=0)
  returns: 1 rows of the result | 0.2198
  warns: 48 of 95 windows were dropped (51%). The signal `x` has no spike in 48 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
  warns: 1 of the 79 spikes of the signal `x` (1.3%) are exactly at the start of their window, more than nmi.Spikes(warn_window_start_spike_fraction_above=0.0001) of them. A window stores such a spike as 0, the value of an empty slot, so the estimate reads it as no spike. x=nmi.Spikes(data, start_pad_fraction=0.05) stores every spike 5% of a window later, so that no spike is stored as 0.
  warns: Only 47 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 48 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 0

mi(nmi.Spikes(sparse trains, warn_window_start_spike_fraction_above=0.0001), pairwise=True, window_size=1, lag=0.5)
  returns: 2 rows of the result | 0.1349 0.3082
  warns: 61 of 95 windows were dropped (64%). The signal `x` has no spike in 61 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...).
  warns: 1 of the 125 spikes of the signal `x` (0.8%) are exactly at the start of their window, more than nmi.Spikes(warn_window_start_spike_fraction_above=0.0001) of them. A window stores such a spike as 0, the value of an empty slot, so the estimate reads it as no spike. x=nmi.Spikes(data, start_pad_fraction=0.05) stores every spike 5% of a window later, so that no spike is stored as 0.
  warns: Only 34 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 61 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: At lag=0.5 the window of `x` at the time t pairs with the window of `x` at the time t + 0.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 0

mi(nmi.Spikes(trains, max_spikes_per_window=2), pairwise=True, window_size=1, lag=0)
  returns: 1 rows of the result | 0.0070
  warns: The fullest window of the signal `x` needs 10 slots, more than the 2 that nmi.Spikes(max_spikes_per_window=2) keeps. The cap drops 250 of the 594 spikes in the windows of the signal (42.1%).
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  one signal named twice: 0

mi(nmi.Spikes(trains, max_spikes_per_window=2), pairwise=True, window_size=1, lag=1.0)
  returns: 2 rows of the result | 0.0000 0.0000
  warns: The fullest window of the signal `x` needs 10 slots, more than the 2 that nmi.Spikes(max_spikes_per_window=2) keeps. The cap drops 250 of the 594 spikes in the windows of the signal (42.1%).
  logs: At lag=1 the window of `x` at the time t pairs with the window of `x` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  one signal named twice: 0

mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag=0, estimator=nmi.Estimator('gaussian'))
  returns: 1 rows of the result | 0.4714
  warns: nmi.Estimator('gaussian') reads the covariance of the rows. The rows of `x` hold spike times padded to a common length, so their covariance has no meaning. Give the spikes a bin_size, as in nmi.Spikes(data, bin_size=...), so that the rows hold counts.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  one signal named twice: 0

mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag=1.0, estimator=nmi.Estimator('gaussian'))
  returns: 2 rows of the result | 0.4532 0.5936
  warns: nmi.Estimator('gaussian') reads the covariance of the rows. The rows of `x` hold spike times padded to a common length, so their covariance has no meaning. Give the spikes a bin_size, as in nmi.Spikes(data, bin_size=...), so that the rows hold counts.
  logs: At lag=1 the window of `x` at the time t pairs with the window of `x` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Spikes() builds.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  one signal named twice: 0

PART 5. Labels of two channels with the pause, and labels with time stamps off the clock

mi(nmi.Categorical(labels, timestamps=t), pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.0000
  warns: Only 119 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 80 windows were dropped before they reached the estimator.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds.
  logs: 80 of 199 windows were dropped (40%). The signal `x` has no label in 80 of them.
  one signal named twice: 0

mi(nmi.Categorical(labels, timestamps=t), pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 0.0328 0.0000
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has no label in 81 of them.
  one signal named twice: 0

mi(nmi.Categorical(labels, timestamps=t off the clock), pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.0000
  warns: 85 of the 595 labels of the kept windows of the signal `x` are stamped far from the time of their slot (more than 0.8 slots before it or more than 0.7 slots after it). The call reads a categorical signal as samples on a clock. A label whose time stamp lies off that clock can then go into another window than the window that it is stamped in. x=nmi.Categorical(data, reading_method='timestamps') reads each label at its time stamp.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds.
  one signal named twice: 0

mi(nmi.Categorical(labels, timestamps=t off the clock), pairwise=True, window_size=5, lag=5)
  returns: 2 rows of the result | 0.0261 0.0000
  warns: 85 of the 595 labels of the kept windows of the signal `x` are stamped far from the time of their slot (more than 0.8 slots before it or more than 0.7 slots after it). The call reads a categorical signal as samples on a clock. A label whose time stamp lies off that clock can then go into another window than the window that it is stamped in. x=nmi.Categorical(data, reading_method='timestamps') reads each label at its time stamp.
  warns: '85 of the 595 labels of the kept windows of the signal `x` are stamped far from the time o...' was raised 3 times in this call and shown once.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds.
  one signal named twice: 0

mi(nmi.Categorical(labels, timestamps=t, min_coverage_fraction=0.9), pairwise=True, window_size=7, lag=0)
  returns: 1 rows of the result | 0.0000
  warns: Only 83 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 58 windows were dropped before they reached the estimator. A lower min_coverage_fraction, as in x=nmi.Categorical(data, min_coverage_fraction=...), keeps them.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds.
  logs: 58 of 141 windows were dropped (41%). The signal `x` has no label in 57 of them. The signal `x` has labels in fewer than 7 of the 7 slots of 1 of them (min_coverage_fraction=0.9). A lower min_coverage_fraction, as in x=nmi.Categorical(data, min_coverage_fraction=...), keeps them.
  one signal named twice: 0

mi(nmi.Categorical(labels, timestamps=t, min_coverage_fraction=0.9), pairwise=True, window_size=7, lag=7)
  returns: 2 rows of the result | 0.0428 0.0000
  warns: Only 81 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 59 windows were dropped before they reached the estimator. A lower min_coverage_fraction, as in x=nmi.Categorical(data, min_coverage_fraction=...), keeps them.
  logs: At lag=7 the window of `x` at the time t pairs with the window of `x` at the time t + 7. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: the rows that nmi.Categorical() builds.
  logs: 59 of 140 windows were dropped (42%). The signal `x` has no label in 58 of them. The signal `x` has labels in fewer than 7 of the 7 slots of 2 of them (min_coverage_fraction=0.9). A lower min_coverage_fraction, as in x=nmi.Categorical(data, min_coverage_fraction=...), keeps them.
  one signal named twice: 0

PART 6. A window and a lag that are no whole number of samples (sample_rate=10, and the recording with the pause)

mi(nmi.Continuous(values, sample_rate=10), pairwise=True, window_size=0.55, lag=0)
  returns: 1 rows of the result | 0.5315
  warns: In samples of the signal `x`, window_size=0.55 is 5.5. Each window takes 6 samples. The windows step by 6 samples.
  warns: 'In samples of the signal `x`, window_size=0.55 is 5.5' was raised 2 times in this call and shown once.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(nmi.Continuous(values, sample_rate=10), pairwise=True, window_size=0.55, lag=0.5)
  returns: 2 rows of the result | 0.3245 0.0077
  warns: In samples of the signal `x`, window_size=0.55 is 5.5. Each window takes 6 samples. The windows step by 6 samples.
  warns: 'In samples of the signal `x`, window_size=0.55 is 5.5' was raised 3 times in this call and shown once.
  logs: At lag=0.5 the window of `x` at the time t pairs with the window of `x` at the time t + 0.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(nmi.Continuous(values, sample_rate=10), pairwise=True, window_size=0.55, lag=0.25)
  returns: 2 rows of the result | 0.5416 0.3967
  warns: In samples of the signal `x`, window_size=0.55 and lag=0.25 are 5.5 and 2.5. Each window takes 6 samples. The windows step by 6 samples. The call uses a lag of 2 samples (0.2).
  warns: 'In samples of the signal `x`, window_size=0.55 and lag=0.25 are 5.5 and 2.5' was raised 3 times in this call and shown once.
  logs: At lag=0.25 the window of `x` at the time t pairs with the window of `x` at the time t + 0.25. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(x, pairwise=True, window_size=5.5, lag=0)
  returns: 1 rows of the result | 0.5628
  warns: In samples of the signal `x`, window_size=5.5 is 5.5. Each window takes 6 samples. The windows start 5.5 apart in time. A window starts up to 0.5 away from the first sample that it reads. A step that is a multiple of 1 is a whole number of samples of every signal.
  warns: Only 106 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 74 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 180 of the 180 windows.
  warns: 'In samples of the signal `x`, window_size=5.5 is 5.5' was raised 2 times in this call and shown once.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 74 of 180 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 74 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 180 of the 180 windows.
  one signal named twice: 0

mi(x, pairwise=True, window_size=5.5, lag=2.5)
  returns: 2 rows of the result | 0.2111 0.0000
  warns: In samples of the signal `x`, window_size=5.5 and lag=2.5 are 5.5 and 2.5. Each window takes 6 samples. The windows start 5.5 apart in time. A window starts up to 0.5 away from the first sample that it reads. A step that is a multiple of 1 is a whole number of samples of every signal. The call uses a lag of 2 samples.
  warns: Only 106 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 74 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 180 of the 180 windows.
  warns: 'In samples of the signal `x`, window_size=5.5 and lag=2.5 are 5.5 and 2.5' was raised 3 times in this call and shown once.
  logs: At lag=2.5 the window of `x` at the time t pairs with the window of `x` at the time t + 2.5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 74 of 180 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 74 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 180 of the 180 windows.
  one signal named twice: 0

PART 7. The data check on a recording with a constant channel and a channel of the scale 1000

mi(x, pairwise=True, window_size=5, lag=0, model=nmi.Model(use_input_scaling=False))
  returns: 3 rows of the result | 0.1641 0.5498 0.0000
  warns: The signal `x` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
  warns: The channels of the signal `x` have a typical scale of 494, more than a factor of Preprocessing(warn_scale_factor_above=10) from unit scale. The networks start from weights sized for inputs near unit scale, so the estimate depends on the units. The same dependence can give an estimate close to its value at unit scale and close to 0 far from it. Model(use_input_scaling=True), the default, centres and scales each channel of a continuous signal inside the network. Preprocessing(channel_transform='std') does so before the rows are built. Both leave every quantity unchanged.
  warns: The standard deviations of the channels of the signal `x` span a factor of 788, more than Preprocessing(warn_scale_spread_above=10). The encoders leave the channels as they are. The loudest channels then dominate what the networks receive, so the estimate can miss information that the quiet ones carry. Model(use_input_scaling=True), the default, scales each channel to unit scale inside the network and so gives every channel the same weight. That is right when the scales differ only by units. When a channel is quiet because it carries little, scaling lifts its noise to the level of the signal, so the network needs more rows to learn to ignore it.
  logs: Data check for pairwise=True: `x`: 3 channels, scale 1.25 to 987.
  one signal named twice: 0

mi(x, pairwise=True, window_size=5, lag=5, model=nmi.Model(use_input_scaling=False))
  returns: 6 rows of the result | 0.0415 0.1224 0.0000 0.0109 0.0000 0.0306
  warns: The signal `x` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
  warns: The channels of the signal `x` have a typical scale of 494, more than a factor of Preprocessing(warn_scale_factor_above=10) from unit scale. The networks start from weights sized for inputs near unit scale, so the estimate depends on the units. The same dependence can give an estimate close to its value at unit scale and close to 0 far from it. Model(use_input_scaling=True), the default, centres and scales each channel of a continuous signal inside the network. Preprocessing(channel_transform='std') does so before the rows are built. Both leave every quantity unchanged.
  warns: The standard deviations of the channels of the signal `x` span a factor of 788, more than Preprocessing(warn_scale_spread_above=10). The encoders leave the channels as they are. The loudest channels then dominate what the networks receive, so the estimate can miss information that the quiet ones carry. Model(use_input_scaling=True), the default, scales each channel to unit scale inside the network and so gives every channel the same weight. That is right when the scales differ only by units. When a channel is quiet because it carries little, scaling lifts its noise to the level of the signal, so the network needs more rows to learn to ignore it.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 3 channels, scale 1.25 to 987.
  one signal named twice: 0

PART 8. The quantities over time on one recording, history_window=3

transfer_entropy(x, pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.2607
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 403 of 997 rows were dropped (40%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 403 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 997 of the 997 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0
  the setting of the message keeps: 997 of the 997 rows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 997

transfer_entropy(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.1890
  warns: 400 of the 1000 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: Channel 0 of the signal `x` has heavy tails. In it, the standard deviation exceeds Preprocessing(warn_heavy_tail_above=1.5) interquartile ranges. Scaling divides by the standard deviation. The extreme values set it, so most values of such a channel end up close together. Preprocessing(channel_transform='copula') maps each channel through its ranks to a normal distribution before the rows are built. That leaves every quantity unchanged.
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.772 to 1.06, centred and scaled channel by channel by its encoder, own past predicts up to 13.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 997 rows. 400 values of the kept rows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0

transfer_entropy(nmi.Spikes(trains, bin_size=1), pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.0266
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  logs: Data check for transfer_entropy(): `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 0

transfer_entropy(an array, pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.2582
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_transfer_entropy(x, given=w, pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.3258
  logs: Data check for conditional_transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 403 of 997 rows were dropped (40%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 403 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 595 of the 997 rows. The signal `given` has a pause longer than 1.5 sample periods (gap_factor) inside 402 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 594 of the 997 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0
  the setting of the message keeps: 594 of the 997 rows | the call with given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 594
  the setting of the message keeps: 595 of the 997 rows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 595

transfer_entropy(x, pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0049
  logs: At lag=2 step t of `x` pairs with step t + 2 of `x`. The lag counts steps of the grid of the function.
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 405 of 995 rows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 405 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 995 of the 995 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0
  the setting of the message keeps: 995 of the 995 rows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 995

transfer_entropy(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0000
  warns: 400 of the 1000 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value. nmi.Continuous(interpolation_method='linear') fills every pause of up to nmi.Continuous(gap_factor=401.5) periods. A gap_factor that is shorter than a window keeps windows that consist of filled values out.
  warns: Channel 0 of the signal `x` has heavy tails. In it, the standard deviation exceeds Preprocessing(warn_heavy_tail_above=1.5) interquartile ranges. Scaling divides by the standard deviation. The extreme values set it, so most values of such a channel end up close together. Preprocessing(channel_transform='copula') maps each channel through its ranks to a normal distribution before the rows are built. That leaves every quantity unchanged.
  logs: At lag=2 step t of `x` pairs with step t + 2 of `x`. The lag counts steps of the grid of the function.
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.772 to 1.06, centred and scaled channel by channel by its encoder, own past predicts up to 13.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: The call keeps all 995 rows. 400 values of the kept rows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0

transfer_entropy(nmi.Spikes(trains, bin_size=1), pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0180
  logs: At lag=2 step t of `x` pairs with step t + 2 of `x`. The lag counts steps of the grid of the function.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
  logs: Data check for transfer_entropy(): `x`: the rows that nmi.Spikes() builds.
  one signal named twice: 0

transfer_entropy(an array, pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0003
  logs: At lag=2 step t of `x` pairs with step t + 2 of `x`. The lag counts steps of the grid of the function.
  logs: Data check for transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_transfer_entropy(x, given=w, pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0006
  logs: At lag=2 step t of `x` pairs with step t + 2 of `given`. The lag counts steps of the grid of the function.
  logs: Data check for conditional_transfer_entropy(): `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 405 of 995 rows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 405 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593 of the 995 rows. The signal `given` has a pause longer than 1.5 sample periods (gap_factor) inside 402 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 590 of the 995 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0
  the setting of the message keeps: 590 of the 995 rows | the call with given=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 590
  the setting of the message keeps: 593 of the 995 rows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593

PART 9. Rows that are built already and an array without a clock

mi(rows of the shape (119, 2, 5), pairwise=True, lag=0)
  returns: 1 rows of the result | 0.5498
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(an array, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.5498
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(nmi.Continuous(values, gap_factor=3), pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 0.5498
  warns: Settings of nmi.Continuous() of the signal `x` given but not used: gap_factor. gap_factor sets which pause between two time stamps is a hole. The signal has no time stamps. Remove it from the record.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_mi(an array, given=an array of 500 samples, pairwise=True, window_size=5, lag=0)
  returns: 1 rows of the result | 1.5580
  warns: The signals `x` and `given` have no clock and differ in length. `x` has 600 samples and `given` has 500. The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x`. Signals of different length can have different sample rates. A record with its rate, as in nmi.Continuous(data, sample_rate=...), puts each signal on a clock of its own.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(rows of the shape (119, 2, 5), pairwise=True, lag=2)
  returns: 2 rows of the result | 0.0000 0.0249
  logs: At lag=2 row i of `x` pairs with row i + 2 of `x`.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(an array, pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 0.5759 0.3359
  logs: At lag=2 the window of `x` at the time t pairs with the window of `x` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(nmi.Continuous(values, gap_factor=3), pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 0.5759 0.3359
  warns: Settings of nmi.Continuous() of the signal `x` given but not used: gap_factor. gap_factor sets which pause between two time stamps is a hole. The signal has no time stamps. Remove it from the record.
  logs: At lag=2 the window of `x` at the time t pairs with the window of `x` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_mi(an array, given=an array of 500 samples, pairwise=True, window_size=5, lag=2)
  returns: 2 rows of the result | 1.6079 0.9283
  warns: The signals `x` and `given` have no clock and differ in length. `x` has 600 samples and `given` has 500. The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x`. Signals of different length can have different sample rates. A record with its rate, as in nmi.Continuous(data, sample_rate=...), puts each signal on a clock of its own.
  logs: At lag=2 the window of `x` at the time t pairs with the window of `given` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

PART 10. Calls that stop

mi(x of 40 samples, pairwise=True, window_size=5, lag=60)
  returns: ValueError: The signals hold no window of 5 with a step of 5 with lag=60. At this lag the windows of `x` start at its sample 60. The signal holds 40 samples.
  logs: At lag=60 the window of `x` at the time t pairs with the window of `x` at the time t + 60. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(x of 40 samples, pairwise=True, window_size=50, lag=5)
  returns: ValueError: The signals hold no window of 50 with a step of 50 with lag=5. At this lag the windows of `x` start at its sample 5. The signal holds 40 samples.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(x of 40 samples with a pause, pairwise=True, window_size=50, lag=0)
  returns: ValueError: The signals hold no window of 50 with a step of 50. A window takes 50 samples of the signal `x` at its sample period of 1. The signal holds 40 samples.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(x of 40 samples with a pause, pairwise=True, window_size=50, lag=5)
  returns: ValueError: The signals hold no window of 50 with a step of 50 with lag=5. A window takes 50 samples of the signal `x` at its sample period of 1. The signal holds 40 samples.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(x with a pause after every sample, pairwise=True, window_size=5, lag=5)
  returns: ValueError: nmi.Continuous() of `x` gives its period twice: 1 by sample_rate=1 and 3 by its timestamps. The two periods differ by 66.7% of the period of the timestamps. They may differ by 1 % at most. Pass the timestamps alone, or a sample_rate that agrees with them.
  one signal named twice: 0

mi(an array of 40 samples, pairwise=True, window_size=5, lag=60)
  returns: ValueError: The signals hold no window of 5 with a step of 5 with lag=60. At this lag the windows of `x` start at its sample 60. The signal holds 40 samples.
  logs: At lag=60 the window of `x` at the time t pairs with the window of `x` at the time t + 60. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 1.09 to 1.32, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

mi(rows that are built already, pairwise=True, lag=500)
  returns: ValueError: The signals hold no row with lag=500. A lag of rows given pairs row i of `x` with row i + 500 of `x`. The signals hold 119 rows.
  logs: At lag=500 row i of `x` pairs with row i + 500 of `x`.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_mi(rows that are built already, given=rows, pairwise=True, lag=500)
  returns: ValueError: The signals hold no row with lag=500. A lag of rows given pairs row i of `x` with row i + 500 of `given` and `x`. The signals hold 119 rows.
  logs: At lag=500 row i of `x` pairs with row i + 500 of `given`.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.965 to 0.965, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

PART 11. Messages and stops that list the signals: a third signal of another length

conditional_transfer_entropy(an array, given=an array of 500 samples, pairwise=True, history_window=3, lag=0)
  returns: 1 rows of the result | 0.3338
  warns: The signals `x` and `given` have no clock and differ in length. `x` has 600 samples and `given` has 500. The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x`. Signals of different length can have different sample rates. A record with its rate, as in nmi.Continuous(data, sample_rate=...), puts each signal on a clock of its own.
  logs: Data check for conditional_transfer_entropy(): `x`: 2 channels, scale 1 to 1.27, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_mi(rows of the shape (119, 2, 5), given=100 rows, pairwise=True, lag=0)
  returns: DataShapeError: The signals given as rows built already differ in their number of rows. `x` has 119 and `given` has 100. Rows built before the call must come one per row of every other signal. Pass the signals raw, as records or with a window of the call, to put them on one grid.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_mi(rows of the shape (119, 2, 5), given=nmi.Continuous(w, sample_rate=1), pairwise=True, window_size=5, lag=0)
  returns: ValueError: A signal given as rows built already cannot share a call with a signal that a window cuts. The signal `x` is built already. The signal `given` is cut by a window. Rows built already have no time axis to align windows against. Pass every signal so that the window of the call cuts it, or build the rows of every signal (create_dataset builds them on one grid) and pass them all as rows.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_transfer_entropy(an array, given=an array of 500 samples, pairwise=True, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0021
  warns: The signals `x` and `given` have no clock and differ in length. `x` has 600 samples and `given` has 500. The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x`. Signals of different length can have different sample rates. A record with its rate, as in nmi.Continuous(data, sample_rate=...), puts each signal on a clock of its own.
  logs: At lag=2 step t of `x` pairs with step t + 2 of `given`. The lag counts steps of the grid of the function.
  logs: Data check for conditional_transfer_entropy(): `x`: 2 channels, scale 1 to 1.27, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_mi(rows of the shape (119, 2, 5), given=100 rows, pairwise=True, lag=2)
  returns: DataShapeError: The signals given as rows built already differ in their number of rows. `x` has 119 and `given` has 100. Rows built before the call must come one per row of every other signal. Pass the signals raw, as records or with a window of the call, to put them on one grid.
  logs: At lag=2 row i of `x` pairs with row i + 2 of `given`.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.966 to 0.966, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

conditional_mi(rows of the shape (119, 2, 5), given=nmi.Continuous(w, sample_rate=1), pairwise=True, window_size=5, lag=2)
  returns: ValueError: A signal given as rows built already cannot share a call with a signal that a window cuts. The signal `x` is built already. The signal `given` is cut by a window. Rows built already have no time axis to align windows against. Pass every signal so that the window of the call cuts it, or build the rows of every signal (create_dataset builds them on one grid) and pass them all as rows.
  logs: At lag=2 the window of `x` at the time t pairs with the window of `given` at the time t + 2. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.988 to 1.25, centred and scaled channel by channel by its encoder; `given`: 1 channel, scale 0.969 to 0.969, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  one signal named twice: 0

PART 12. The same channels as two signals, and the recording as both signals

mi(x0, x1, window_size=5, lag=5)
  returns: 1 rows of the result | 0.1058
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. An interpolation fills the most frequent of them. y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `y` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for mi(): `x`: 1 channel, scale 0.987 to 0.987, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.25 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. The signal `y` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  one signal named twice: 0
  the setting of the message keeps: 118 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118
  the setting of the message keeps: 118 of the 198 windows | the call with y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118

mi(x, x, pairwise=[(0, 1)], window_size=5, lag=5)
  returns: 1 rows of the result | 0.1058
  warns: Only 117 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 81 windows were dropped before they reached the estimator. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. An interpolation fills the most frequent of them. y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  logs: At lag=5 the window of `x` at the time t pairs with the window of `y` at the time t + 5. The lag is in the unit of the window of each signal.
  logs: Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `y`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 81 of 198 windows were dropped (41%). The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows. The signal `y` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118 of the 198 windows.
  one signal named twice: 0
  the setting of the message keeps: 118 of the 198 windows | the call with x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118
  the setting of the message keeps: 118 of the 198 windows | the call with y=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 118

transfer_entropy(source=x0, target=x1, history_window=3, lag=2)
  returns: 1 rows of the result | 0.0049
  logs: At lag=2 step t of `source` pairs with step t + 2 of `target`. The lag counts steps of the grid of the function.
  logs: Data check for transfer_entropy(): `source`: 1 channel, scale 0.987 to 0.987, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `target`: 1 channel, scale 1.25 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 405 of 995 rows were dropped (41%). The signal `source` has a pause longer than 1.5 sample periods (gap_factor) inside 402 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. source=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 592 of the 995 rows. The signal `target` has a pause longer than 1.5 sample periods (gap_factor) inside 403 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. target=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593 of the 995 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0
  the setting of the message keeps: 592 of the 995 rows | the call with source=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 592
  the setting of the message keeps: 593 of the 995 rows | the call with target=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593

transfer_entropy(source=x, target=x, pairwise=[(0, 1)], history_window=3, lag=2)
  returns: 1 rows of the result | 0.0049
  logs: At lag=2 step t of `source` pairs with step t + 2 of `target`. The lag counts steps of the grid of the function.
  logs: Data check for transfer_entropy(): `source`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `target`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance. Model(use_input_scaling=False) turns the encoders' scaling off.
  logs: 405 of 995 rows were dropped (41%). The signal `source` has a pause longer than 1.5 sample periods (gap_factor) inside 402 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. source=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 592 of the 995 rows. The signal `target` has a pause longer than 1.5 sample periods (gap_factor) inside 403 of them. Most such pauses are 401 periods long. The longest pause is 401 periods. An interpolation fills the most frequent of them. target=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593 of the 995 rows. A filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %.
  one signal named twice: 0
  the setting of the message keeps: 592 of the 995 rows | the call with source=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 592
  the setting of the message keeps: 593 of the 995 rows | the call with target=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 593

mi(nmi.Spikes(train 0), nmi.Spikes(train 1), window_size=1, lag=1.0)
  returns: 1 rows of the result | 0.0000
  warns: Only 85 windows reach the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shared information and I is the information itself. Neither is known before estimating. A few latent dimensions that carry several bits need few samples. Many dimensions or little information need far more. rigorous=True tests whether the estimate still moves with the sample size. 13 windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. y=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: At lag=1 the window of `x` at the time t pairs with the window of `y` at the time t + 1. The lag is in the unit of the window of each signal.
  logs: Data check for mi(): `x`: the rows that nmi.Spikes() builds; `y`: the rows that nmi.Spikes() builds.
  logs: 13 of 98 windows were dropped (13%). The signal `x` has no spike in 10 of them. x=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity. The signal `y` has no spike in 4 of them. y=nmi.Spikes(data, drop_empty_windows=False) keeps silent windows and estimates the unrestricted quantity.
  logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 1 of the 300 spikes of `x` and 1 of the 300 spikes of `y`.
  one signal named twice: 0

TOTALS. 82 calls. 0 messages name one signal twice. 2 of the 28 settings that a message names keep another number of windows or rows than the message gives.
"""
import logging
import re
import warnings

import numpy as np

import neural_mi as nmi

KSG = nmi.Estimator('ksg', exclusion_window=0)
GAUSSIAN = nmi.Estimator('gaussian')
NAMED = re.compile(r"`\w+`")
SETTING = re.compile(r"(\w+)=nmi\.Continuous\(data, interpolation_method='linear', gap_factor=([0-9.]+)\) keeps "
                     r"(?:about )?(\d+) of the (\d+) (windows|rows)")
# The warnings that the row plan raises (neural_mi/data/plan.py), as the line about their repeats quotes them.
ROW_PLAN = re.compile(r"^'(In (samples|bins) of the signal|\d+ of the \d+ (kept windows|labels of the kept windows) "
                      r"of the signal)")
WINDOWED = (nmi.mi, nmi.conditional_mi)
TOTALS = {'calls': 0, 'named twice': 0, 'settings': 0, 'settings that keep another number': 0}


def _messages(function, kwargs):
    """What the call returns, its warnings and the lines of its log."""
    logger, lines = logging.getLogger('neural_mi'), []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(' '.join(record.getMessage().split()))
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                result = function(show_progress=False, seed=1, **kwargs)
                estimates = ' '.join(f"{value:.4f}" for value in result.dataframe['estimate_mean'])
                returns = f"{len(result.dataframe)} rows of the result | {estimates}"
            except Exception as error:
                returns = f"{type(error).__name__}: {' '.join(str(error).split())}"
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return returns, [' '.join(str(w.message).split()) for w in caught], lines


def _twice(texts, n_lags, n_plans):
    """How many of the messages ``texts`` describe one signal twice. A message does so when it repeats a sentence that
    names a signal, when it lists one signal twice (in a list of names, in the parts of the data check or in a list of
    counts), when the call says it more often than it has lags, or when it gives more raises of a warning than the
    call has parts that raise the warning. The row plan raises its warnings in each of the ``n_plans`` plans of the
    call. The call raises every other warning about a signal once for each of its ``n_lags`` lags."""
    count = 0
    for at, text in enumerate(texts):
        sentences = [s for s in re.split(r"(?<=[.]) ", text) if NAMED.search(s)]
        repeated = len(sentences) != len(set(sentences))
        lists = [NAMED.findall(found) for found in re.findall(r"`\w+`(?:, `\w+`)* and `\w+`", text)]
        lists += [re.findall(r"(`\w+`): ", text), re.findall(r"(`\w+`) has \d+", text)]
        listed = any(len(names) != len(set(names)) for names in lists)
        again = texts[:at].count(text) >= n_lags
        raised = re.search(r"was raised (\d+) times in this call", text)
        more = (raised is not None and 'signal `' in text
                and int(raised.group(1)) > (n_plans if ROW_PLAN.search(text) else n_lags))
        count += bool(repeated or listed or again or more)
    return count


def _kept(texts):
    """The number of the windows (or rows) that a call keeps, by the number that it built, from its messages. A call
    with a list of lags has one message for each lag."""
    kept = {}
    for text in texts:
        found = re.search(r"The call keeps all (\d+) (?:windows|rows)", text)
        if found:
            kept[int(found.group(1))] = int(found.group(1))
        found = re.search(r"(\d+) of (\d+) (?:windows|rows) (?:was|were) dropped", text)
        if found:
            kept[int(found.group(2))] = int(found.group(2)) - int(found.group(1))
    return kept


def run(label, function, raw=None, **kwargs):
    """Run one call and print what it returns and what it says about its signals. ``raw`` gives the values and the
    time stamps of each argument that a setting of the message can fill."""
    returns, warned, lines = _messages(function, kwargs)
    texts = [text for text in warned + lines if NAMED.search(text) or 'dropped' in text or 'keeps all' in text]
    lag = kwargs.get('lag', 0)
    n_lags = len(lag) if isinstance(lag, (list, tuple)) else 1
    n_rows = int(returns.split()[0]) if 'rows of the result' in returns else 0
    n_plans = n_lags + (n_rows if kwargs.get('pairwise') and function in WINDOWED else 0)
    twice = _twice(texts + ([] if n_rows else [returns]), n_lags, n_plans)
    TOTALS['calls'] += 1
    TOTALS['named twice'] += twice
    print(f"\n{label}\n  returns: {returns}")
    for text in warned:
        if text in texts:
            print(f"  warns: {text}")
    for text in lines:
        if text in texts:
            print(f"  logs: {text}")
    print(f"  one signal named twice: {twice}")
    settings = sorted({found.groups() for text in texts for found in SETTING.finditer(text)})
    for name, gap, keeps, built, unit in settings:
        if raw is None or name not in raw:
            continue
        values, stamps = raw[name]
        filled = nmi.Continuous(values, timestamps=stamps, interpolation_method='linear', gap_factor=float(gap))
        _, warned_with, lines_with = _messages(function, {**kwargs, name: filled})
        kept_with = _kept(warned_with + lines_with)
        with_it = kept_with.get(int(built), sorted(kept_with.items()))
        TOTALS['settings'] += 1
        TOTALS['settings that keep another number'] += int(with_it != int(keeps))
        print(f"  the setting of the message keeps: {keeps} of the {built} {unit} | the call with "
              f"{name}=nmi.Continuous(data, interpolation_method='linear', gap_factor={gap}) keeps {with_it}")


if __name__ == '__main__':
    rng = np.random.default_rng(3)
    values = rng.normal(size=(600, 2))
    values[1:, 1] += 0.8 * values[:-1, 0]
    stamps = np.concatenate([np.arange(0.0, 300.0), np.arange(700.0, 1000.0)])
    third = rng.normal(size=(600, 1))
    raw = {'x': (values, stamps), 'given': (third, stamps)}
    x = nmi.Continuous(values, timestamps=stamps)

    print("PART 1. mi on one recording of two channels with a pause (the times 0 to 299 and 700 to 999), window_size=5")
    for lag in (0, 5, 2, -5, [0, 5]):
        run(f"mi(x, pairwise=True, window_size=5, lag={lag})", nmi.mi, raw, x=x, pairwise=True, window_size=5,
            lag=lag, estimator=KSG)
    for lag in (0, 3):
        run(f"mi(x, pairwise=True, window_size=5, step_size=1, lag={lag})", nmi.mi, raw, x=x, pairwise=True,
            window_size=5, step_size=1, lag=lag, estimator=KSG)
    run("mi(x, pairwise=True, window_size=5, step_size=1, training=nmi.Training(use_random_window_offset=False))",
        nmi.mi, raw, x=x, pairwise=True, window_size=5, step_size=1, estimator=KSG,
        training=nmi.Training(use_random_window_offset=False))
    run("mi(x, pairwise=True, window_size=5, lag=5, estimator=nmi.Estimator('gaussian'))", nmi.mi, raw, x=x,
        pairwise=True, window_size=5, lag=5, estimator=GAUSSIAN)

    print("\nPART 2. The same recording with the setting that fills the pause, and with a gap_factor above the pause")
    filled = nmi.Continuous(values, timestamps=stamps, interpolation_method='linear', gap_factor=401.5)
    wide = nmi.Continuous(values, timestamps=stamps, gap_factor=500.0)
    for lag in (0, 5, 2, 2.5):
        run(f"mi(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, window_size=5, lag={lag})",
            nmi.mi, x=filled, pairwise=True, window_size=5, lag=lag, estimator=KSG)
    for lag in (0, 5, 2):
        run(f"mi(x with gap_factor=500, pairwise=True, window_size=5, lag={lag})", nmi.mi, x=wide, pairwise=True,
            window_size=5, lag=lag, estimator=KSG)

    print("\nPART 3. conditional_mi on the recording with a third signal that has the same pause")
    given = nmi.Continuous(third, timestamps=stamps)
    for lag in (0, 5):
        run(f"conditional_mi(x, given=w, pairwise=True, window_size=5, lag={lag})", nmi.conditional_mi, raw, x=x,
            given=given, pairwise=True, window_size=5, lag=lag, estimator=GAUSSIAN)

    print("\nPART 4. Spike times of two neurons, window_size=1")
    dense = [np.sort(np.concatenate([[0.0, 100.0], rng.uniform(0, 100, size=298)])) for _ in range(2)]
    sparse = [np.sort(rng.uniform(0, 100, size=40)) for _ in range(2)]
    for lag in (0, 1.0, 0.5):
        run(f"mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag={lag})", nmi.mi, x=nmi.Spikes(dense),
            pairwise=True, window_size=1.0, lag=lag, estimator=KSG)
    for lag in (0, 1.0):
        run(f"mi(nmi.Spikes(trains, duration=90), pairwise=True, window_size=1, lag={lag})", nmi.mi,
            x=nmi.Spikes(dense, duration=90.0), pairwise=True, window_size=1.0, lag=lag, estimator=KSG)
    for lag in (0, 1.0, 0.5):
        run(f"mi(nmi.Spikes(sparse trains), pairwise=True, window_size=1, lag={lag})", nmi.mi, x=nmi.Spikes(sparse),
            pairwise=True, window_size=1.0, lag=lag, estimator=KSG)
    for lag in (0, 0.5):
        run(f"mi(nmi.Spikes(sparse trains, warn_window_start_spike_fraction_above=0.0001), pairwise=True, "
            f"window_size=1, lag={lag})", nmi.mi,
            x=nmi.Spikes(sparse, warn_window_start_spike_fraction_above=0.0001), pairwise=True, window_size=1.0,
            lag=lag, estimator=KSG)
    for lag in (0, 1.0):
        run(f"mi(nmi.Spikes(trains, max_spikes_per_window=2), pairwise=True, window_size=1, lag={lag})", nmi.mi,
            x=nmi.Spikes(dense, max_spikes_per_window=2), pairwise=True, window_size=1.0, lag=lag, estimator=KSG)
    for lag in (0, 1.0):
        run(f"mi(nmi.Spikes(trains), pairwise=True, window_size=1, lag={lag}, estimator=nmi.Estimator('gaussian'))",
            nmi.mi, x=nmi.Spikes(dense), pairwise=True, window_size=1.0, lag=lag, estimator=GAUSSIAN)

    print("\nPART 5. Labels of two channels with the pause, and labels with time stamps off the clock")
    labels = rng.integers(0, 3, size=(600, 2)).astype(float)
    off = np.arange(600.0) + np.where(np.arange(600) % 7 == 3, 0.9, 0.0)
    for lag in (0, 5):
        run(f"mi(nmi.Categorical(labels, timestamps=t), pairwise=True, window_size=5, lag={lag})", nmi.mi,
            x=nmi.Categorical(labels, timestamps=stamps), pairwise=True, window_size=5, lag=lag, estimator=KSG)
    for lag in (0, 5):
        run(f"mi(nmi.Categorical(labels, timestamps=t off the clock), pairwise=True, window_size=5, lag={lag})",
            nmi.mi, x=nmi.Categorical(labels, timestamps=off), pairwise=True, window_size=5, lag=lag, estimator=KSG)
    for lag in (0, 7):
        run(f"mi(nmi.Categorical(labels, timestamps=t, min_coverage_fraction=0.9), pairwise=True, window_size=7, "
            f"lag={lag})", nmi.mi, x=nmi.Categorical(labels, timestamps=stamps, min_coverage_fraction=0.9),
            pairwise=True, window_size=7, lag=lag, estimator=KSG)

    print("\nPART 6. A window and a lag that are no whole number of samples (sample_rate=10, and the recording with "
          "the pause)")
    for lag in (0, 0.5, 0.25):
        run(f"mi(nmi.Continuous(values, sample_rate=10), pairwise=True, window_size=0.55, lag={lag})", nmi.mi,
            x=nmi.Continuous(values, sample_rate=10.0), pairwise=True, window_size=0.55, lag=lag, estimator=KSG)
    for lag in (0, 2.5):
        run(f"mi(x, pairwise=True, window_size=5.5, lag={lag})", nmi.mi, x=x, pairwise=True, window_size=5.5, lag=lag,
            estimator=KSG)

    print("\nPART 7. The data check on a recording with a constant channel and a channel of the scale 1000")
    loud = np.column_stack([1000.0 * values[:, 0], np.full(600, 3.0), values[:, 1]])
    for lag in (0, 5):
        run(f"mi(x, pairwise=True, window_size=5, lag={lag}, model=nmi.Model(use_input_scaling=False))", nmi.mi,
            x=loud, pairwise=True, window_size=5, lag=lag, estimator=KSG, model=nmi.Model(use_input_scaling=False))

    print("\nPART 8. The quantities over time on one recording, history_window=3")
    binned = nmi.Spikes(dense, bin_size=1.0)
    for lag in (0, 2):
        run(f"transfer_entropy(x, pairwise=True, history_window=3, lag={lag})", nmi.transfer_entropy, raw, x=x,
            pairwise=True, history_window=3, lag=lag, estimator=KSG)
        run(f"transfer_entropy(x with interpolation_method='linear' and gap_factor=401.5, pairwise=True, "
            f"history_window=3, lag={lag})", nmi.transfer_entropy, x=filled, pairwise=True, history_window=3, lag=lag,
            estimator=KSG)
        run(f"transfer_entropy(nmi.Spikes(trains, bin_size=1), pairwise=True, history_window=3, lag={lag})",
            nmi.transfer_entropy, x=binned, pairwise=True, history_window=3, lag=lag, estimator=KSG)
        run(f"transfer_entropy(an array, pairwise=True, history_window=3, lag={lag})", nmi.transfer_entropy, x=values,
            pairwise=True, history_window=3, lag=lag, estimator=KSG)
        run(f"conditional_transfer_entropy(x, given=w, pairwise=True, history_window=3, lag={lag})",
            nmi.conditional_transfer_entropy, raw, x=x, given=given, pairwise=True, history_window=3, lag=lag,
            estimator=GAUSSIAN)

    print("\nPART 9. Rows that are built already and an array without a clock")
    built = np.stack([values[i:i + 5].T for i in range(0, 595, 5)])
    rows_of_third = np.stack([third[i:i + 5].T for i in range(0, 595, 5)])
    for lag in (0, 2):
        run(f"mi(rows of the shape {built.shape}, pairwise=True, lag={lag})", nmi.mi, x=built, pairwise=True, lag=lag,
            estimator=KSG)
        run(f"mi(an array, pairwise=True, window_size=5, lag={lag})", nmi.mi, x=values, pairwise=True, window_size=5,
            lag=lag, estimator=KSG)
        run(f"mi(nmi.Continuous(values, gap_factor=3), pairwise=True, window_size=5, lag={lag})", nmi.mi,
            x=nmi.Continuous(values, gap_factor=3.0), pairwise=True, window_size=5, lag=lag, estimator=KSG)
        run(f"conditional_mi(an array, given=an array of 500 samples, pairwise=True, window_size=5, lag={lag})",
            nmi.conditional_mi, x=values, given=third[:500], pairwise=True, window_size=5, lag=lag,
            estimator=GAUSSIAN)

    print("\nPART 10. Calls that stop")
    short = nmi.Continuous(values[:40], timestamps=np.arange(40.0))
    run("mi(x of 40 samples, pairwise=True, window_size=5, lag=60)", nmi.mi, x=short, pairwise=True, window_size=5,
        lag=60, estimator=KSG)
    run("mi(x of 40 samples, pairwise=True, window_size=50, lag=5)", nmi.mi, x=short, pairwise=True, window_size=50,
        lag=5, estimator=KSG)
    paused = nmi.Continuous(values[:40], timestamps=np.concatenate([np.arange(20.0), np.arange(100.0, 120.0)]))
    for lag in (0, 5):
        run(f"mi(x of 40 samples with a pause, pairwise=True, window_size=50, lag={lag})", nmi.mi, x=paused,
            pairwise=True, window_size=50, lag=lag, estimator=KSG)
    holes = nmi.Continuous(values, timestamps=np.arange(600.0) * 3.0, sample_rate=1.0)
    run("mi(x with a pause after every sample, pairwise=True, window_size=5, lag=5)", nmi.mi, x=holes, pairwise=True,
        window_size=5, lag=5, estimator=KSG)
    run("mi(an array of 40 samples, pairwise=True, window_size=5, lag=60)", nmi.mi, x=values[:40], pairwise=True,
        window_size=5, lag=60, estimator=KSG)
    run("mi(rows that are built already, pairwise=True, lag=500)", nmi.mi, x=built, pairwise=True, lag=500,
        estimator=KSG)
    run("conditional_mi(rows that are built already, given=rows, pairwise=True, lag=500)", nmi.conditional_mi,
        x=built, given=rows_of_third, pairwise=True, lag=500, estimator=GAUSSIAN)

    print("\nPART 11. Messages and stops that list the signals: a third signal of another length")
    for lag in (0, 2):
        run(f"conditional_transfer_entropy(an array, given=an array of 500 samples, pairwise=True, history_window=3, "
            f"lag={lag})", nmi.conditional_transfer_entropy, x=values, given=third[:500], pairwise=True,
            history_window=3, lag=lag, estimator=GAUSSIAN)
        run(f"conditional_mi(rows of the shape {built.shape}, given=100 rows, pairwise=True, lag={lag})",
            nmi.conditional_mi, x=built, given=rows_of_third[:100], pairwise=True, lag=lag, estimator=GAUSSIAN)
        run(f"conditional_mi(rows of the shape {built.shape}, given=nmi.Continuous(w, sample_rate=1), pairwise=True, "
            f"window_size=5, lag={lag})", nmi.conditional_mi, x=built, given=nmi.Continuous(third, sample_rate=1.0),
            pairwise=True, window_size=5, lag=lag, estimator=GAUSSIAN)

    print("\nPART 12. The same channels as two signals, and the recording as both signals")
    first = nmi.Continuous(values[:, [0]], timestamps=stamps)
    second = nmi.Continuous(values[:, [1]], timestamps=stamps)
    two = {'x': (values[:, [0]], stamps), 'y': (values[:, [1]], stamps), 'source': (values[:, [0]], stamps),
           'target': (values[:, [1]], stamps)}
    run("mi(x0, x1, window_size=5, lag=5)", nmi.mi, two, x=first, y=second, window_size=5, lag=5, estimator=KSG)
    run("mi(x, x, pairwise=[(0, 1)], window_size=5, lag=5)", nmi.mi, {'x': raw['x'], 'y': raw['x']}, x=x, y=x,
        pairwise=[(0, 1)], window_size=5, lag=5, estimator=KSG)
    run("transfer_entropy(source=x0, target=x1, history_window=3, lag=2)", nmi.transfer_entropy, two, source=first,
        target=second, history_window=3, lag=2, estimator=KSG)
    run("transfer_entropy(source=x, target=x, pairwise=[(0, 1)], history_window=3, lag=2)", nmi.transfer_entropy,
        {'source': raw['x'], 'target': raw['x']}, source=x, target=x, pairwise=[(0, 1)], history_window=3, lag=2,
        estimator=KSG)
    run("mi(nmi.Spikes(train 0), nmi.Spikes(train 1), window_size=1, lag=1.0)", nmi.mi, x=nmi.Spikes([dense[0]]),
        y=nmi.Spikes([dense[1]]), window_size=1.0, lag=1.0, estimator=KSG)

    print(f"\nTOTALS. {TOTALS['calls']} calls. {TOTALS['named twice']} messages name one signal twice. "
          f"{TOTALS['settings that keep another number']} of the {TOTALS['settings']} settings that a message names "
          f"keep another number of windows or rows than the message gives.")
