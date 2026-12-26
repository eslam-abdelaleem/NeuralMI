"""How precisely does a quantity over time read its signals before its rows are built?

The script follows two entries of plan/part2/7_audit_before_release.md, R163 and R169. A quantity over time builds one
series for each signal, a tensor with one row for each step of time. It applies the preprocessing to the series,
checks them and builds its rows from them. The rows are floats of 32 bits. Before the step F-82 the series of an array
(R163) and the series of a record of a continuous signal (R169) were floats of 32 bits as well.

- Part 1 passes a signal of 64 bits far from zero in seven forms: an array, a tensor, an array of 32 bits, and a record
  nmi.Continuous() of an array with a rate, of an array with time stamps, of a tensor and of an array of 32 bits. Each
  form goes to mi() with a lag of one sample and to transfer_entropy(), without a preprocessing and under each channel
  transform. The exact value of both quantities is 0.5 bits. The line of the data check is printed for two forms.
- Part 2 passes such signals to each quantity over time and to the pairs of the channels, as arrays and as records.
- Part 3 passes records that a quantity over time reads on a grid in time: records with a pause, records with an
  interpolation, a record of spikes as the third signal and records of tensors with a pause.
- Part 4 passes signals near zero and prints nine digits of each estimate, for five forms of the signals, seven
  preprocessings and both estimators without a network. It also prints mi_rate(), signals that lie 1000 away from
  zero and a network of 20 epochs. A line of this part that differs between the two outputs is a change of the last
  digits of an estimate.
- Part 5 passes whole numbers. Whole numbers of 64 bits near 1e9 lie closer together than floats of 32 bits do there.
  Whole numbers of at most 16 bits, bools and floats of 16 bits are exact in 32 bits. A call on floats of 16 bits
  shows a warning of numpy (R170).
- Part 6 passes the arrays of the entry R127, arrays that torch does not take as they are. The step F-82 leaves
  these calls as they are.

Each line gives a call and what it returns or the error that stops it. A line "warns" or "logs" below it gives a
message of the call. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/the_precision_of_the_series_of_a_quantity_over_time.py

A copy of the script in a worktree of an earlier commit prints the lines of that commit.

OUTPUT_BEFORE (commit 76964f9, before step F-82)
PART 1. A signal far from zero in each form (R163 and R169)
  the signals: X is 1e6 + 0.001 * drive in 64 bits, with 4000 samples of one channel. Floats of 32 bits
  are 0.0625 apart at 1e6, so every sample of X is 1e6 there. Y follows the drive one step later. The
  exact value of both quantities is 0.5 bits.
  no preprocessing, the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
      logs: Data check for mi(): `x`: 1 channel, scale 0.00101 to 0.00101, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.41 to 1.41, centred and scaled channel by channel by its en
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
      logs: Data check for transfer_entropy(): `source`: 1 channel; `target`: 1 channel, scale 1.41 to 1.41, centred and scaled channel by channel by its encoder, own past predicts up to 0.3% of a channel's varia
  mi(x, y, lag=1, window_size=1), x and y as a tensor of 64 bits                                               returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  mi(x, y, lag=1, window_size=1), x and y as an array of 32 bits                                               returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
      logs: Data check for mi(): `x`: 1 channel, scale 0.00101 to 0.00101, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.41 to 1.41, centred and scaled channel by channel by its en
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
      logs: Data check for transfer_entropy(): `source`: 1 channel; `target`: 1 channel, scale 1.41 to 1.41, centred and scaled channel by channel by its encoder, own past predicts up to 0.3% of a channel's varia
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, timestamps=t)                    returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, timestamps=t)    returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(tensor of 64 bits, sample_rate=1)                  returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(tensor of 64 bits, sample_rate=1)  returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 32 bits, sample_rate=1)                   returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 32 bits, sample_rate=1)   returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  channel_transform='std', the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.5022 bits
      logs: Data check for mi(): `x`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_i
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
      logs: Data check for transfer_entropy(): `source`: 1 channel; `target`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder, own past predicts up to 0.3% of a channel's variance. M
  mi(x, y, lag=1, window_size=1), x and y as a tensor of 64 bits                                               returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.5020 bits
  mi(x, y, lag=1, window_size=1), x and y as an array of 32 bits                                               returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.5022 bits
      logs: Data check for mi(): `x`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_i
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
      logs: Data check for transfer_entropy(): `source`: 1 channel; `target`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder, own past predicts up to 0.3% of a channel's variance. M
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, timestamps=t)                    returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, timestamps=t)    returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(tensor of 64 bits, sample_rate=1)                  returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(tensor of 64 bits, sample_rate=1)  returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 32 bits, sample_rate=1)                   returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 32 bits, sample_rate=1)   returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  channel_transform='zca', the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  channel_transform='pca', the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  channel_transform='copula', the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.5012 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.0000 bits
      warns: TE(source→target) estimate is negative (... bits). The quantity cannot be negative. It is reported as 0 bits and the measured value is kept as estimat
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.5012 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.0000 bits
      warns: TE(source→target) estimate is negative (... bits). The quantity cannot be negative. It is reported as 0 bits and the measured value is kept as estimat
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  channel_transform='std', KSG
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.4903 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.0029 bits
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg', warn_tied_fraction_above=0.5).
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as a tensor of 64 bits                                               returns 0.4903 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.5271 bits
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.4903 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.0029 bits
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg', warn_tied_fraction_above=0.5).
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  the mean subtracted before the call, no preprocessing, the Gaussian estimator
  mi(x - x.mean(), y, lag=1, window_size=1), arrays of 64 bits                                                 returns 0.5022 bits
  transfer_entropy(source=x - x.mean(), target=y, history_window=1), arrays of 64 bits                         returns 0.5020 bits

PART 2. Each quantity over time on a signal far from zero
  the signals: X and Y as in part 1. S is 1e6 + 0.001 * s, and s follows its own last value with the
  weight 0.8, so one step of its past gives 0.737 bits about its next value. W is noise.
  channel_transform='std', arrays of 64 bits, the Gaussian estimator
  active_information_storage(s, history_window=1)                                                              returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  predictive_information(s, history_window=1, future_window=1)                                                 returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  cross_predictive_information(source=x, target=y, history_window=1, future_window=1)                          returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1)                                                       returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1, both_directions=True)                                 returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=2, stride=2)                                             returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  conditional_transfer_entropy(source=x, target=y, given=w, history_window=1)                                  returns 0.0000 bits
      warns: TE(source→target) estimate is negative (... bits). The quantity cannot be negative. It is reported as 0 bits and the measured value is kept as estimat
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi_rate(x, y, history_window=2, half_window_x=1)                                                             returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
      warns: mi_rate estimate is negative (... bits). The quantity cannot be negative. It is reported as 0 bits and the measured value is kept as estimate_raw in r
  instantaneous_exchange(x, y, history_window=1)                                                               returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  directed_information_rate(source=x, target=y, history_window=1)                                              returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]})                                       returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  channel_transform='std', records with sample_rate=1, the Gaussian estimator
  active_information_storage(s, history_window=1)                                                              returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  predictive_information(s, history_window=1, future_window=1)                                                 returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  cross_predictive_information(source=x, target=y, history_window=1, future_window=1)                          returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1)                                                       returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1, both_directions=True)                                 returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=2, stride=2)                                             returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  conditional_transfer_entropy(source=x, target=y, given=w, history_window=1)                                  returns 0.0000 bits
      warns: TE(source→target) estimate is negative (... bits). The quantity cannot be negative. It is reported as 0 bits and the measured value is kept as estimat
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi_rate(x, y, history_window=2, half_window_x=1)                                                             returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
      warns: mi_rate estimate is negative (... bits). The quantity cannot be negative. It is reported as 0 bits and the measured value is kept as estimate_raw in r
  instantaneous_exchange(x, y, history_window=1)                                                               returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  directed_information_rate(source=x, target=y, history_window=1)                                              returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]})                                       returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  no preprocessing, arrays of 64 bits, the Gaussian estimator
  active_information_storage(s, history_window=1)                                                              returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  predictive_information(s, history_window=1, future_window=1)                                                 returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  cross_predictive_information(source=x, target=y, history_window=1, future_window=1)                          returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1)                                                       returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1, both_directions=True)                                 returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=2, stride=2)                                             returns 0.0000 bits
      warns: TE(source→target) estimate is negative (... bits). The quantity cannot be negative. It is reported as 0 bits and the measured value is kept as estimat
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  conditional_transfer_entropy(source=x, target=y, given=w, history_window=1)                                  returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi_rate(x, y, history_window=2, half_window_x=1)                                                             returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  instantaneous_exchange(x, y, history_window=1)                                                               returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  directed_information_rate(source=x, target=y, history_window=1)                                              returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]})                                       returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  no preprocessing, records with sample_rate=1, the Gaussian estimator
  active_information_storage(s, history_window=1)                                                              returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  predictive_information(s, history_window=1, future_window=1)                                                 returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  cross_predictive_information(source=x, target=y, history_window=1, future_window=1)                          returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1)                                                       returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1, both_directions=True)                                 returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=2, stride=2)                                             returns 0.0000 bits
      warns: TE(source→target) estimate is negative (... bits). The quantity cannot be negative. It is reported as 0 bits and the measured value is kept as estimat
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  conditional_transfer_entropy(source=x, target=y, given=w, history_window=1)                                  returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi_rate(x, y, history_window=2, half_window_x=1)                                                             returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  instantaneous_exchange(x, y, history_window=1)                                                               returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  directed_information_rate(source=x, target=y, history_window=1)                                              returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]})                                       returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  the pairs of the channels, channel_transform='std', the Gaussian estimator
  transfer_entropy(source=[x, w], target=y, history_window=1, pairwise=True), as an array of 64 bits           returns 0.0000 0.0000 bits
      warns: The signal `source` has constant channel(s) [0, 1]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to spher
  transfer_entropy([x, y], history_window=1, pairwise=True), one recording as an array of 64 bits              returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0, 1]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Dr
  transfer_entropy(source=[x, w], target=y, history_window=1, pairwise=True), as a record with sample_rate=1   returns 0.0000 0.0000 bits
      warns: The signal `source` has constant channel(s) [0, 1]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to spher
  transfer_entropy([x, y], history_window=1, pairwise=True), one recording as a record with sample_rate=1      returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0, 1]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Dr

PART 3. Records that are read on the grid in time
  the signals: X and Y as in part 1. A record with a pause has 40 time steps without a sample after its
  sample 2000. The record of spikes has two neurons with 2000 spikes each.
  channel_transform='std', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), records with a pause                                 returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), records with a pause                                                         returns 0.5021 bits
  transfer_entropy(source=x, target=y, history_window=1), records with interpolation_method='linear'           returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1), records with interpolation_method='previous'         returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  conditional_transfer_entropy(source=x, target=y, given=nmi.Spikes(trains, bin_size=1), history_window=1)     returns 0.0000 bits
      warns: Preprocessing leaves w, a nmi.Spikes() signal, as it is. The settings of its record (its bin_size and convert_counts_to_rates) set the values of its r
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1), tensors of 64 bits in records with a pause           returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  no preprocessing, the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), records with a pause                                 returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), records with a pause                                                         returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), records with interpolation_method='linear'           returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1), records with interpolation_method='previous'         returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  conditional_transfer_entropy(source=x, target=y, given=nmi.Spikes(trains, bin_size=1), history_window=1)     returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  transfer_entropy(source=x, target=y, history_window=1), tensors of 64 bits in records with a pause           returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.

PART 4. Signals near zero, with nine digits of each estimate
  the signals: X has two channels of the scale 1 in 64 bits. Channel 0 is the drive of Y. Channel 1
  is half the drive plus noise.
  no preprocessing, the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.502058769 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.502058769 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.502058769 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.502058769 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.502058769 bits
  channel_transform='std', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.502058770 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.502058770 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.502058770 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.502058770 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.502058770 bits
  channel_transform='zca', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.502058773 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.502058774 bits
  channel_transform='pca', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.502058774 bits
  channel_transform='copula', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.501063432 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.501063432 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.501063432 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.501063432 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.501063432 bits
  time_transform='ar', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.500779229 bits
  channel_transform='std', time_transform='ar', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.500779229 bits
  no preprocessing, KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.493635864 bits
  channel_transform='std', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.493626479 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.493635864 bits
  channel_transform='zca', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.500198531 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.500198531 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.500204912 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.500198531 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.500198531 bits
  channel_transform='pca', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.488975232 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.488975232 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.488975232 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.488975232 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.488975232 bits
  channel_transform='copula', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.493635864 bits
  time_transform='ar', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.501002277 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.501002277 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.501014705 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.501002277 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.501002277 bits
  channel_transform='std', time_transform='ar', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.501014705 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.501014705 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.501002277 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.501014705 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.501014705 bits
  a rate quantity, the Gaussian estimator
  mi_rate(x, y, history_window=2, half_window_x=1), no preprocessing, as an array of 64 bits                                 returns 0.502531526 bits
  mi_rate(x, y, history_window=2, half_window_x=1), no preprocessing, as a record of an array of 64 bits                     returns 0.502531526 bits
  mi_rate(x, y, history_window=2, half_window_x=1), no preprocessing, as a tensor of 64 bits                                 returns 0.502531526 bits
  mi_rate(x, y, history_window=2, half_window_x=1), no preprocessing, as an array of 32 bits                                 returns 0.502531526 bits
  mi_rate(x, y, history_window=2, half_window_x=1), no preprocessing, as a record of an array of 32 bits                     returns 0.502531526 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', as an array of 64 bits                          returns 0.502531527 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', as a record of an array of 64 bits              returns 0.502531527 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', as a tensor of 64 bits                          returns 0.502531527 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', as an array of 32 bits                          returns 0.502531527 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', as a record of an array of 32 bits              returns 0.502531527 bits
  mi_rate(x, y, history_window=2, half_window_x=1), time_transform='ar', as an array of 64 bits                              returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), time_transform='ar', as a record of an array of 64 bits                  returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), time_transform='ar', as a tensor of 64 bits                              returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), time_transform='ar', as an array of 32 bits                              returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), time_transform='ar', as a record of an array of 32 bits                  returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', time_transform='ar', as an array of 64 bits     returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', time_transform='ar', as a record of an array of 64 bits returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', time_transform='ar', as a tensor of 64 bits     returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', time_transform='ar', as an array of 32 bits     returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', time_transform='ar', as a record of an array of 32 bits returns 0.501338741 bits
  the same signals 1000 away from zero, where floats of 32 bits are 6.1e-05 apart
  transfer_entropy(source=x + 1000, target=y, history_window=1), no preprocessing, as an array of 64 bits                    returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), no preprocessing, as a record of an array of 64 bits        returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), no preprocessing, as a tensor of 64 bits                    returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), no preprocessing, as an array of 32 bits                    returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), no preprocessing, as a record of an array of 32 bits        returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), channel_transform='std', as an array of 64 bits             returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), channel_transform='std', as a record of an array of 64 bits returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), channel_transform='std', as a tensor of 64 bits             returns 0.502058770 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), channel_transform='std', as an array of 32 bits             returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), channel_transform='std', as a record of an array of 32 bits returns 0.502059237 bits
  a network of 20 epochs on the CPU, channel_transform='std'
  transfer_entropy(source=x, target=y, history_window=1, training=Training(max_epochs=20)), as an array of 64 bits           returns 0.487133 bits
      warns: The held-out MI was still rising when training reached Training(max_epochs=20). It rose by more than Evaluation(still_rising_noise=3) noise units over
  transfer_entropy(source=x, target=y, history_window=1, training=Training(max_epochs=20)), as a record of an array of 64 bits returns 0.487133 bits
      warns: The held-out MI was still rising when training reached Training(max_epochs=20). It rose by more than Evaluation(still_rising_noise=3) noise units over
  transfer_entropy(source=x, target=y, history_window=1, training=Training(max_epochs=20)), as a tensor of 64 bits           returns 0.486974 bits
      warns: The held-out MI was still rising when training reached Training(max_epochs=20). It rose by more than Evaluation(still_rising_noise=3) noise units over
  transfer_entropy(source=x, target=y, history_window=1, training=Training(max_epochs=20)), as an array of 32 bits           returns 0.487133 bits
      warns: The held-out MI was still rising when training reached Training(max_epochs=20). It rose by more than Evaluation(still_rising_noise=3) noise units over
  transfer_entropy(source=x, target=y, history_window=1, training=Training(max_epochs=20)), as a record of an array of 32 bits returns 0.487133 bits
      warns: The held-out MI was still rising when training reached Training(max_epochs=20). It rose by more than Evaluation(still_rising_noise=3) noise units over

PART 5. Whole numbers
  the signals: K has the whole numbers -3 to 3. X is 1000000000 + K in whole numbers of 64 bits. Floats
  of 32 bits are 64 apart there, so every sample of X is 1e9 in 32 bits. Y follows K one step later.
  channel_transform='std', the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x as an array of whole numbers of 64 bits                                    returns 1.1952 bits
  transfer_entropy(source=x, target=y, history_window=1), x as an array of whole numbers of 64 bits            returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x as a tensor of whole numbers of 64 bits                                    returns 1.1952 bits
  transfer_entropy(source=x, target=y, history_window=1), x as a tensor of whole numbers of 64 bits            returns 1.1951 bits
  mi(x, y, lag=1, window_size=1), x as a record of the array                                                   returns 1.1952 bits
  transfer_entropy(source=x, target=y, history_window=1), x as a record of the array                           returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x as an array of floats of 64 bits                                           returns 1.1952 bits
  transfer_entropy(source=x, target=y, history_window=1), x as an array of floats of 64 bits                   returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  no preprocessing, the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x as an array of whole numbers of 64 bits                                    returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), x as an array of whole numbers of 64 bits            returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x as a tensor of whole numbers of 64 bits                                    returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), x as a tensor of whole numbers of 64 bits            returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  mi(x, y, lag=1, window_size=1), x as a record of the array                                                   returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), x as a record of the array                           returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x as an array of floats of 64 bits                                           returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), x as an array of floats of 64 bits                   returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  whole numbers that floats of 32 bits represent exactly, beside a target of 32 bits, with nine digits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as an array of int16                    returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as a record of int16                    returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as an array of int16                           returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as a record of int16                           returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as an array of uint16                   returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as a record of uint16                   returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as an array of uint16                          returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as a record of uint16                          returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as an array of int8                     returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as a record of int8                     returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as an array of int8                            returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as a record of int8                            returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as an array of bool                     returns 0.664068327 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as a record of bool                     returns 0.664068327 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as an array of bool                            returns 0.664068327 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as a record of bool                            returns 0.664068327 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as an array of float16                  returns 1.195087376 bits
      warns: overflow encountered in cast
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as a record of float16                  returns 1.195087376 bits
      warns: 'overflow encountered in cast' was raised 2 times in this call and shown once.
      warns: overflow encountered in cast
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as an array of float16                         returns 1.195087376 bits
      warns: overflow encountered in cast
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as a record of float16                         returns 1.195087376 bits
      warns: 'overflow encountered in cast' was raised 2 times in this call and shown once.
      warns: overflow encountered in cast

PART 6. Arrays that torch does not take as they are (R127)
  the signals: X is the drive of Y. A reversed view is x[::-1]. The other arrays have the values of X as
  numpy.longdouble, as big-endian floats of 64 bits and as objects.
  mi(x, y), x and y as a reversed view of an array of 64 bits                                                  returns 0.0002 bits
  mi(x, y, lag=1, window_size=1), x and y as a reversed view of an array of 64 bits                            returns 0.0000 bits
  transfer_entropy(source=x, target=y, history_window=1), as a reversed view of an array of 64 bits            ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You can probably work around
  transfer_entropy(source=x, target=y, history_window=1), as records of a reversed view of an array of 64 bits returns 0.0000 bits
  mi(x, y), x and y as a reversed view of an array of 32 bits                                                  ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You can probably work around
  mi(x, y, lag=1, window_size=1), x and y as a reversed view of an array of 32 bits                            ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You can probably work around
  transfer_entropy(source=x, target=y, history_window=1), as a reversed view of an array of 32 bits            ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You can probably work around
  transfer_entropy(source=x, target=y, history_window=1), as records of a reversed view of an array of 32 bits ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You can probably work around
  mi(x, y), x and y as an array of numpy.longdouble                                                            returns 0.0002 bits
  mi(x, y, lag=1, window_size=1), x and y as an array of numpy.longdouble                                      returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of numpy.longdouble                      TypeError: can't convert np.ndarray of type numpy.longdouble. The only supported types are: float64, float32, float16, complex64, complex128, int64, int32, int16
  transfer_entropy(source=x, target=y, history_window=1), as records of an array of numpy.longdouble           returns 0.5020 bits
  mi(x, y), x and y as an array of big-endian floats                                                           returns 0.0002 bits
  mi(x, y, lag=1, window_size=1), x and y as an array of big-endian floats                                     returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of big-endian floats                     ValueError: given numpy array has byte order different from the native byte order. Conversion between byte orders is currently not supported.
  transfer_entropy(source=x, target=y, history_window=1), as records of an array of big-endian floats          returns 0.5020 bits
  mi(x, y), x and y as an array of objects                                                                     returns 0.0002 bits
  mi(x, y, lag=1, window_size=1), x and y as an array of objects                                               returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of objects                               TypeError: can't convert np.ndarray of type numpy.object_. The only supported types are: float64, float32, float16, complex64, complex128, int64, int32, int16, i
  transfer_entropy(source=x, target=y, history_window=1), as records of an array of objects                    returns 0.5020 bits

TOTALS. 269 calls. 8 of them stop.

OUTPUT_AFTER (step F-82)
PART 1. A signal far from zero in each form (R163 and R169)
  the signals: X is 1e6 + 0.001 * drive in 64 bits, with 4000 samples of one channel. Floats of 32 bits
  are 0.0625 apart at 1e6, so every sample of X is 1e6 there. Y follows the drive one step later. The
  exact value of both quantities is 0.5 bits.
  no preprocessing, the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
      logs: Data check for mi(): `x`: 1 channel, scale 0.00101 to 0.00101, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.41 to 1.41, centred and scaled channel by channel by its en
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
      logs: Data check for transfer_entropy(): `source`: 1 channel, scale 0.00101 to 0.00101, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `target`:
  mi(x, y, lag=1, window_size=1), x and y as a tensor of 64 bits                                               returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  mi(x, y, lag=1, window_size=1), x and y as an array of 32 bits                                               returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
      logs: Data check for mi(): `x`: 1 channel, scale 0.00101 to 0.00101, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.41 to 1.41, centred and scaled channel by channel by its en
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
      logs: Data check for transfer_entropy(): `source`: 1 channel, scale 0.00101 to 0.00101, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `target`:
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, timestamps=t)                    returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, timestamps=t)    returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(tensor of 64 bits, sample_rate=1)                  returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(tensor of 64 bits, sample_rate=1)  returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 32 bits, sample_rate=1)                   returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 32 bits, sample_rate=1)   returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  channel_transform='std', the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.5022 bits
      logs: Data check for mi(): `x`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_i
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.5020 bits
      logs: Data check for transfer_entropy(): `source`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `target`: 1 channel, s
  mi(x, y, lag=1, window_size=1), x and y as a tensor of 64 bits                                               returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.5020 bits
  mi(x, y, lag=1, window_size=1), x and y as an array of 32 bits                                               returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.5022 bits
      logs: Data check for mi(): `x`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_i
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.5020 bits
      logs: Data check for transfer_entropy(): `source`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder, own past predicts up to 0.0% of a channel's variance; `target`: 1 channel, s
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, timestamps=t)                    returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, timestamps=t)    returns 0.5020 bits
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(tensor of 64 bits, sample_rate=1)                  returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(tensor of 64 bits, sample_rate=1)  returns 0.5020 bits
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 32 bits, sample_rate=1)                   returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 32 bits, sample_rate=1)   returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere.
  channel_transform='zca', the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.5020 bits
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.5020 bits
  channel_transform='pca', the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.5020 bits
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.5020 bits
  channel_transform='copula', the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.5012 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.5010 bits
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.5012 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.5010 bits
  channel_transform='std', KSG
  mi(x, y, lag=1, window_size=1), x and y as an array of 64 bits                                               returns 0.4903 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.5271 bits
  mi(x, y, lag=1, window_size=1), x and y as a tensor of 64 bits                                               returns 0.4903 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.5271 bits
  mi(x, y, lag=1, window_size=1), x and y as nmi.Continuous(array of 64 bits, sample_rate=1)                   returns 0.4903 bits
  transfer_entropy(source=x, target=y, history_window=1), as nmi.Continuous(array of 64 bits, sample_rate=1)   returns 0.5271 bits
  the mean subtracted before the call, no preprocessing, the Gaussian estimator
  mi(x - x.mean(), y, lag=1, window_size=1), arrays of 64 bits                                                 returns 0.5022 bits
  transfer_entropy(source=x - x.mean(), target=y, history_window=1), arrays of 64 bits                         returns 0.5020 bits

PART 2. Each quantity over time on a signal far from zero
  the signals: X and Y as in part 1. S is 1e6 + 0.001 * s, and s follows its own last value with the
  weight 0.8, so one step of its past gives 0.737 bits about its next value. W is noise.
  channel_transform='std', arrays of 64 bits, the Gaussian estimator
  active_information_storage(s, history_window=1)                                                              returns 0.7176 bits
  predictive_information(s, history_window=1, future_window=1)                                                 returns 0.7176 bits
  cross_predictive_information(source=x, target=y, history_window=1, future_window=1)                          returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1)                                                       returns 0.5020 bits
  transfer_entropy(source=x, target=y, history_window=1, both_directions=True)                                 returns 0.5020 bits
  transfer_entropy(source=x, target=y, history_window=2, stride=2)                                             returns 0.5123 bits
  conditional_transfer_entropy(source=x, target=y, given=w, history_window=1)                                  returns 0.5023 bits
  mi_rate(x, y, history_window=2, half_window_x=1)                                                             returns 0.5025 bits
  instantaneous_exchange(x, y, history_window=1)                                                               returns 0.0004 bits
  directed_information_rate(source=x, target=y, history_window=1)                                              returns 0.5024 bits
  custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]})                                       returns 0.5022 bits
  channel_transform='std', records with sample_rate=1, the Gaussian estimator
  active_information_storage(s, history_window=1)                                                              returns 0.7176 bits
  predictive_information(s, history_window=1, future_window=1)                                                 returns 0.7176 bits
  cross_predictive_information(source=x, target=y, history_window=1, future_window=1)                          returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1)                                                       returns 0.5020 bits
  transfer_entropy(source=x, target=y, history_window=1, both_directions=True)                                 returns 0.5020 bits
  transfer_entropy(source=x, target=y, history_window=2, stride=2)                                             returns 0.5123 bits
  conditional_transfer_entropy(source=x, target=y, given=w, history_window=1)                                  returns 0.5023 bits
  mi_rate(x, y, history_window=2, half_window_x=1)                                                             returns 0.5025 bits
  instantaneous_exchange(x, y, history_window=1)                                                               returns 0.0004 bits
  directed_information_rate(source=x, target=y, history_window=1)                                              returns 0.5024 bits
  custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]})                                       returns 0.5022 bits
  no preprocessing, arrays of 64 bits, the Gaussian estimator
  active_information_storage(s, history_window=1)                                                              returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  predictive_information(s, history_window=1, future_window=1)                                                 returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  cross_predictive_information(source=x, target=y, history_window=1, future_window=1)                          returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  transfer_entropy(source=x, target=y, history_window=1)                                                       returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  transfer_entropy(source=x, target=y, history_window=1, both_directions=True)                                 returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  transfer_entropy(source=x, target=y, history_window=2, stride=2)                                             returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
      warns: TE(source→target) estimate is negative (... bits). The quantity cannot be negative. It is reported as 0 bits and the measured value is kept as estimat
  conditional_transfer_entropy(source=x, target=y, given=w, history_window=1)                                  returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  mi_rate(x, y, history_window=2, half_window_x=1)                                                             returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  instantaneous_exchange(x, y, history_window=1)                                                               returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  directed_information_rate(source=x, target=y, history_window=1)                                              returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]})                                       returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  no preprocessing, records with sample_rate=1, the Gaussian estimator
  active_information_storage(s, history_window=1)                                                              returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  predictive_information(s, history_window=1, future_window=1)                                                 returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  cross_predictive_information(source=x, target=y, history_window=1, future_window=1)                          returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  transfer_entropy(source=x, target=y, history_window=1)                                                       returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  transfer_entropy(source=x, target=y, history_window=1, both_directions=True)                                 returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  transfer_entropy(source=x, target=y, history_window=2, stride=2)                                             returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
      warns: TE(source→target) estimate is negative (... bits). The quantity cannot be negative. It is reported as 0 bits and the measured value is kept as estimat
  conditional_transfer_entropy(source=x, target=y, given=w, history_window=1)                                  returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  mi_rate(x, y, history_window=2, half_window_x=1)                                                             returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  instantaneous_exchange(x, y, history_window=1)                                                               returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  directed_information_rate(source=x, target=y, history_window=1)                                              returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]})                                       returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  the pairs of the channels, channel_transform='std', the Gaussian estimator
  transfer_entropy(source=[x, w], target=y, history_window=1, pairwise=True), as an array of 64 bits           returns 0.5020 0.0003 bits
  transfer_entropy([x, y], history_window=1, pairwise=True), one recording as an array of 64 bits              returns 0.5020 bits
  transfer_entropy(source=[x, w], target=y, history_window=1, pairwise=True), as a record with sample_rate=1   returns 0.5020 0.0003 bits
  transfer_entropy([x, y], history_window=1, pairwise=True), one recording as a record with sample_rate=1      returns 0.5020 bits

PART 3. Records that are read on the grid in time
  the signals: X and Y as in part 1. A record with a pause has 40 time steps without a sample after its
  sample 2000. The record of spikes has two neurons with 2000 spikes each.
  channel_transform='std', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), records with a pause                                 returns 0.5019 bits
  mi(x, y, lag=1, window_size=1), records with a pause                                                         returns 0.5021 bits
  transfer_entropy(source=x, target=y, history_window=1), records with interpolation_method='linear'           returns 0.5020 bits
  transfer_entropy(source=x, target=y, history_window=1), records with interpolation_method='previous'         returns 0.5020 bits
  conditional_transfer_entropy(source=x, target=y, given=nmi.Spikes(trains, bin_size=1), history_window=1)     returns 0.5018 bits
      warns: Preprocessing leaves w, a nmi.Spikes() signal, as it is. The settings of its record (its bin_size and convert_counts_to_rates) set the values of its r
  transfer_entropy(source=x, target=y, history_window=1), tensors of 64 bits in records with a pause           returns 0.5019 bits
  no preprocessing, the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), records with a pause                                 returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  mi(x, y, lag=1, window_size=1), records with a pause                                                         returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), records with interpolation_method='linear'           returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  transfer_entropy(source=x, target=y, history_window=1), records with interpolation_method='previous'         returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  conditional_transfer_entropy(source=x, target=y, given=nmi.Spikes(trains, bin_size=1), history_window=1)     returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  transfer_entropy(source=x, target=y, history_window=1), tensors of 64 bits in records with a pause           returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th

PART 4. Signals near zero, with nine digits of each estimate
  the signals: X has two channels of the scale 1 in 64 bits. Channel 0 is the drive of Y. Channel 1
  is half the drive plus noise.
  no preprocessing, the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.502058769 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.502058769 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.502058769 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.502058769 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.502058769 bits
  channel_transform='std', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.502058770 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.502058770 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.502058770 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.502058770 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.502058770 bits
  channel_transform='zca', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.502058773 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.502058773 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.502058773 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.502058774 bits
  channel_transform='pca', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.502058774 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.502058774 bits
  channel_transform='copula', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.501063432 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.501063432 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.501063432 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.501063432 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.501063432 bits
  time_transform='ar', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.500779229 bits
  channel_transform='std', time_transform='ar', the Gaussian estimator
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.500779229 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.500779229 bits
  no preprocessing, KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.493635864 bits
  channel_transform='std', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.493626479 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.493626479 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.493626479 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.493635864 bits
  channel_transform='zca', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.500204912 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.500204912 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.500204912 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.500198531 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.500198531 bits
  channel_transform='pca', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.488975232 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.488975232 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.488975232 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.488975232 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.488975232 bits
  channel_transform='copula', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.493635864 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.493635864 bits
  time_transform='ar', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.501014705 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.501014705 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.501014705 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.501002277 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.501002277 bits
  channel_transform='std', time_transform='ar', KSG
  transfer_entropy(source=x, target=y, history_window=1), as an array of 64 bits                               returns 0.501002277 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 64 bits                   returns 0.501002277 bits
  transfer_entropy(source=x, target=y, history_window=1), as a tensor of 64 bits                               returns 0.501002277 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of 32 bits                               returns 0.501014705 bits
  transfer_entropy(source=x, target=y, history_window=1), as a record of an array of 32 bits                   returns 0.501014705 bits
  a rate quantity, the Gaussian estimator
  mi_rate(x, y, history_window=2, half_window_x=1), no preprocessing, as an array of 64 bits                                 returns 0.502531526 bits
  mi_rate(x, y, history_window=2, half_window_x=1), no preprocessing, as a record of an array of 64 bits                     returns 0.502531526 bits
  mi_rate(x, y, history_window=2, half_window_x=1), no preprocessing, as a tensor of 64 bits                                 returns 0.502531526 bits
  mi_rate(x, y, history_window=2, half_window_x=1), no preprocessing, as an array of 32 bits                                 returns 0.502531526 bits
  mi_rate(x, y, history_window=2, half_window_x=1), no preprocessing, as a record of an array of 32 bits                     returns 0.502531526 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', as an array of 64 bits                          returns 0.502531527 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', as a record of an array of 64 bits              returns 0.502531527 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', as a tensor of 64 bits                          returns 0.502531527 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', as an array of 32 bits                          returns 0.502531527 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', as a record of an array of 32 bits              returns 0.502531527 bits
  mi_rate(x, y, history_window=2, half_window_x=1), time_transform='ar', as an array of 64 bits                              returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), time_transform='ar', as a record of an array of 64 bits                  returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), time_transform='ar', as a tensor of 64 bits                              returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), time_transform='ar', as an array of 32 bits                              returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), time_transform='ar', as a record of an array of 32 bits                  returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', time_transform='ar', as an array of 64 bits     returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', time_transform='ar', as a record of an array of 64 bits returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', time_transform='ar', as a tensor of 64 bits     returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', time_transform='ar', as an array of 32 bits     returns 0.501338741 bits
  mi_rate(x, y, history_window=2, half_window_x=1), channel_transform='std', time_transform='ar', as a record of an array of 32 bits returns 0.501338741 bits
  the same signals 1000 away from zero, where floats of 32 bits are 6.1e-05 apart
  transfer_entropy(source=x + 1000, target=y, history_window=1), no preprocessing, as an array of 64 bits                    returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), no preprocessing, as a record of an array of 64 bits        returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), no preprocessing, as a tensor of 64 bits                    returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), no preprocessing, as an array of 32 bits                    returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), no preprocessing, as a record of an array of 32 bits        returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), channel_transform='std', as an array of 64 bits             returns 0.502058770 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), channel_transform='std', as a record of an array of 64 bits returns 0.502058770 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), channel_transform='std', as a tensor of 64 bits             returns 0.502058770 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), channel_transform='std', as an array of 32 bits             returns 0.502059237 bits
  transfer_entropy(source=x + 1000, target=y, history_window=1), channel_transform='std', as a record of an array of 32 bits returns 0.502059237 bits
  a network of 20 epochs on the CPU, channel_transform='std'
  transfer_entropy(source=x, target=y, history_window=1, training=Training(max_epochs=20)), as an array of 64 bits           returns 0.486974 bits
      warns: The held-out MI was still rising when training reached Training(max_epochs=20). It rose by more than Evaluation(still_rising_noise=3) noise units over
  transfer_entropy(source=x, target=y, history_window=1, training=Training(max_epochs=20)), as a record of an array of 64 bits returns 0.486974 bits
      warns: The held-out MI was still rising when training reached Training(max_epochs=20). It rose by more than Evaluation(still_rising_noise=3) noise units over
  transfer_entropy(source=x, target=y, history_window=1, training=Training(max_epochs=20)), as a tensor of 64 bits           returns 0.486974 bits
      warns: The held-out MI was still rising when training reached Training(max_epochs=20). It rose by more than Evaluation(still_rising_noise=3) noise units over
  transfer_entropy(source=x, target=y, history_window=1, training=Training(max_epochs=20)), as an array of 32 bits           returns 0.487133 bits
      warns: The held-out MI was still rising when training reached Training(max_epochs=20). It rose by more than Evaluation(still_rising_noise=3) noise units over
  transfer_entropy(source=x, target=y, history_window=1, training=Training(max_epochs=20)), as a record of an array of 32 bits returns 0.487133 bits
      warns: The held-out MI was still rising when training reached Training(max_epochs=20). It rose by more than Evaluation(still_rising_noise=3) noise units over

PART 5. Whole numbers
  the signals: K has the whole numbers -3 to 3. X is 1000000000 + K in whole numbers of 64 bits. Floats
  of 32 bits are 64 apart there, so every sample of X is 1e9 in 32 bits. Y follows K one step later.
  channel_transform='std', the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x as an array of whole numbers of 64 bits                                    returns 1.1952 bits
  transfer_entropy(source=x, target=y, history_window=1), x as an array of whole numbers of 64 bits            returns 1.1951 bits
  mi(x, y, lag=1, window_size=1), x as a tensor of whole numbers of 64 bits                                    returns 1.1952 bits
  transfer_entropy(source=x, target=y, history_window=1), x as a tensor of whole numbers of 64 bits            returns 1.1951 bits
  mi(x, y, lag=1, window_size=1), x as a record of the array                                                   returns 1.1952 bits
  transfer_entropy(source=x, target=y, history_window=1), x as a record of the array                           returns 1.1951 bits
  mi(x, y, lag=1, window_size=1), x as an array of floats of 64 bits                                           returns 1.1952 bits
  transfer_entropy(source=x, target=y, history_window=1), x as an array of floats of 64 bits                   returns 1.1951 bits
  no preprocessing, the Gaussian estimator
  mi(x, y, lag=1, window_size=1), x as an array of whole numbers of 64 bits                                    returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), x as an array of whole numbers of 64 bits            returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  mi(x, y, lag=1, window_size=1), x as a tensor of whole numbers of 64 bits                                    returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), x as a tensor of whole numbers of 64 bits            returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  mi(x, y, lag=1, window_size=1), x as a record of the array                                                   returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), x as a record of the array                           returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  mi(x, y, lag=1, window_size=1), x as an array of floats of 64 bits                                           returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive the row
  transfer_entropy(source=x, target=y, history_window=1), x as an array of floats of 64 bits                   returns 0.0000 bits
      warns: Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero. The networks receive th
  whole numbers that floats of 32 bits represent exactly, beside a target of 32 bits, with nine digits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as an array of int16                    returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as a record of int16                    returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as an array of int16                           returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as a record of int16                           returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as an array of uint16                   returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as a record of uint16                   returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as an array of uint16                          returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as a record of uint16                          returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as an array of int8                     returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as a record of int8                     returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as an array of int8                            returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as a record of int8                            returns 1.195087376 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as an array of bool                     returns 0.664068327 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as a record of bool                     returns 0.664068327 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as an array of bool                            returns 0.664068327 bits
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as a record of bool                            returns 0.664068327 bits
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as an array of float16                  returns 1.195087376 bits
      warns: overflow encountered in cast
  transfer_entropy(source=x, target=y, history_window=1), channel_transform='std', x as a record of float16                  returns 1.195087376 bits
      warns: 'overflow encountered in cast' was raised 2 times in this call and shown once.
      warns: overflow encountered in cast
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as an array of float16                         returns 1.195087376 bits
      warns: overflow encountered in cast
  transfer_entropy(source=x, target=y, history_window=1), no preprocessing, x as a record of float16                         returns 1.195087376 bits
      warns: 'overflow encountered in cast' was raised 2 times in this call and shown once.
      warns: overflow encountered in cast

PART 6. Arrays that torch does not take as they are (R127)
  the signals: X is the drive of Y. A reversed view is x[::-1]. The other arrays have the values of X as
  numpy.longdouble, as big-endian floats of 64 bits and as objects.
  mi(x, y), x and y as a reversed view of an array of 64 bits                                                  returns 0.0002 bits
  mi(x, y, lag=1, window_size=1), x and y as a reversed view of an array of 64 bits                            returns 0.0000 bits
  transfer_entropy(source=x, target=y, history_window=1), as a reversed view of an array of 64 bits            ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You can probably work around
  transfer_entropy(source=x, target=y, history_window=1), as records of a reversed view of an array of 64 bits returns 0.0000 bits
  mi(x, y), x and y as a reversed view of an array of 32 bits                                                  ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You can probably work around
  mi(x, y, lag=1, window_size=1), x and y as a reversed view of an array of 32 bits                            ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You can probably work around
  transfer_entropy(source=x, target=y, history_window=1), as a reversed view of an array of 32 bits            ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You can probably work around
  transfer_entropy(source=x, target=y, history_window=1), as records of a reversed view of an array of 32 bits ValueError: At least one stride in the given numpy array is negative, and tensors with negative strides are not currently supported. (You can probably work around
  mi(x, y), x and y as an array of numpy.longdouble                                                            returns 0.0002 bits
  mi(x, y, lag=1, window_size=1), x and y as an array of numpy.longdouble                                      returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of numpy.longdouble                      TypeError: can't convert np.ndarray of type numpy.longdouble. The only supported types are: float64, float32, float16, complex64, complex128, int64, int32, int16
  transfer_entropy(source=x, target=y, history_window=1), as records of an array of numpy.longdouble           returns 0.5020 bits
  mi(x, y), x and y as an array of big-endian floats                                                           returns 0.0002 bits
  mi(x, y, lag=1, window_size=1), x and y as an array of big-endian floats                                     returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of big-endian floats                     ValueError: given numpy array has byte order different from the native byte order. Conversion between byte orders is currently not supported.
  transfer_entropy(source=x, target=y, history_window=1), as records of an array of big-endian floats          returns 0.5020 bits
  mi(x, y), x and y as an array of objects                                                                     returns 0.0002 bits
  mi(x, y, lag=1, window_size=1), x and y as an array of objects                                               returns 0.5022 bits
  transfer_entropy(source=x, target=y, history_window=1), as an array of objects                               TypeError: can't convert np.ndarray of type numpy.object_. The only supported types are: float64, float32, float16, complex64, complex128, int64, int32, int16, i
  transfer_entropy(source=x, target=y, history_window=1), as records of an array of objects                    returns 0.5020 bits

TOTALS. 269 calls. 8 of them stop.
"""

import builtins
import logging
import re
import warnings

import numpy as np
import torch
from scipy.signal import lfilter

import neural_mi as nmi

N = 4000
GAUSSIAN, KSG = nmi.Estimator('gaussian'), nmi.Estimator('ksg')
QUIET = dict(show_progress=False, verbose=False, seed=1)
# The warnings that say nothing about the entries of this script.
EVERY_RUN = ('does not rise', 'best epoch', 'windows reach', 'rows reach', 'may let a training row',
             'Every held-out MI', 'exceeds the', 'No held-out MI', 'filters each channel by its own past')
TOTALS = {'calls': 0, 'stops': 0}
TRANSFORMS = (None, 'std', 'zca', 'pca', 'copula')


def print(line: str = '') -> None:  # noqa: A001
    """Print a line without the spaces that a cut text leaves at its end."""
    builtins.print(line.rstrip())


def bits(result, digits: int = 4) -> str:
    """The estimate of each row of a result, in bits."""
    return ' '.join(f"{v:.{digits}f}" for v in result.dataframe['estimate_mean']) + " bits"


def run(label, call, value=bits, width=108, logs=None):
    """Print what ``call`` returns or the error that stops it, with its warnings. ``logs`` is a text that selects the
    lines of the log to print."""
    logger, lines = logging.getLogger('neural_mi'), []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(' '.join(record.getMessage().split()))
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO if logs else logging.ERROR)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                outcome = "returns " + value(call())
            except Exception as error:  # the probe prints every outcome
                outcome = f"{type(error).__name__}: {' '.join(str(error).split())[:150]}"
                TOTALS['stops'] += 1
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    TOTALS['calls'] += 1
    print(f"  {label:{width}s} {outcome}")
    counts = {}
    for w in caught:
        text = re.sub(r"\(-?\d+\.\d+ bits\)", "(... bits)", ' '.join(str(w.message).split()))[:150]
        if not any(part in text for part in EVERY_RUN):
            counts[text] = counts.get(text, 0) + 1
    for text, count in sorted(counts.items()):
        print(f"      warns{'' if count == 1 else f' ({count} times)'}: {text}")
    for text in lines:
        if logs and logs in text:
            print(f"      logs: {text[:200]}")


def pre(transform, time=None):
    """The keyword of a preprocessing, or no keyword for a call without one."""
    if transform is None and time is None:
        return {}
    settings = {key: value for key, value in (('channel_transform', transform), ('time_transform', time)) if value}
    return {'preprocessing': nmi.Preprocessing(**settings)}


def named(transform, time=None) -> str:
    """How a line of the output names the preprocessing of its call."""
    if transform is None and time is None:
        return "no preprocessing"
    return ', '.join(f"{key}={value!r}" for key, value in (('channel_transform', transform), ('time_transform', time))
                     if value)


def signals():
    """The signals of the script. Y follows the drive of X one step later, so the mutual information of X one step
    back and Y is 0.5 bits, and so is the transfer entropy from X to Y over one step of history."""
    rng = np.random.default_rng(163)
    drive = rng.standard_normal((N, 1))
    y = np.roll(drive, 1, axis=0) + rng.standard_normal((N, 1))
    w = rng.standard_normal((N, 1))
    return rng, drive, y, w


FORMS = (
    ("an array of 64 bits", lambda v, t: v),
    ("a tensor of 64 bits", lambda v, t: torch.tensor(v)),
    ("an array of 32 bits", lambda v, t: v.astype(np.float32)),
    ("nmi.Continuous(array of 64 bits, sample_rate=1)", lambda v, t: nmi.Continuous(v, sample_rate=1.0)),
    ("nmi.Continuous(array of 64 bits, timestamps=t)", lambda v, t: nmi.Continuous(v, timestamps=t)),
    ("nmi.Continuous(tensor of 64 bits, sample_rate=1)",
     lambda v, t: nmi.Continuous(torch.tensor(v), sample_rate=1.0)),
    ("nmi.Continuous(array of 32 bits, sample_rate=1)",
     lambda v, t: nmi.Continuous(v.astype(np.float32), sample_rate=1.0)),
)


def part_1() -> None:
    print("PART 1. A signal far from zero in each form (R163 and R169)")
    rng, drive, y, w = signals()
    far, t = 1e6 + 1e-3 * drive, np.arange(N, dtype=float)
    print("  the signals: X is 1e6 + 0.001 * drive in 64 bits, with 4000 samples of one channel. Floats of 32 bits")
    print("  are 0.0625 apart at 1e6, so every sample of X is 1e6 there. Y follows the drive one step later. The")
    print("  exact value of both quantities is 0.5 bits.")
    for transform in (None, 'std'):
        print(f"  {named(transform)}, the Gaussian estimator")
        for form, make in FORMS:
            x, target = make(far, t), make(y, t)
            logs = '`:' if form in (FORMS[0][0], FORMS[3][0]) else None
            run(f"mi(x, y, lag=1, window_size=1), x and y as {form}",
                lambda: nmi.mi(x, target, lag=1, window_size=1, estimator=GAUSSIAN, **pre(transform),
                               **{**QUIET, 'verbose': bool(logs)}), logs=logs)
            run(f"transfer_entropy(source=x, target=y, history_window=1), as {form}",
                lambda: nmi.transfer_entropy(source=x, target=target, history_window=1, estimator=GAUSSIAN,
                                             **pre(transform), **{**QUIET, 'verbose': bool(logs)}), logs=logs)
    for transform in ('zca', 'pca', 'copula'):
        print(f"  {named(transform)}, the Gaussian estimator")
        for form, make in (FORMS[0], FORMS[3]):
            x, target = make(far, t), make(y, t)
            run(f"mi(x, y, lag=1, window_size=1), x and y as {form}",
                lambda: nmi.mi(x, target, lag=1, window_size=1, estimator=GAUSSIAN, **pre(transform), **QUIET))
            run(f"transfer_entropy(source=x, target=y, history_window=1), as {form}",
                lambda: nmi.transfer_entropy(source=x, target=target, history_window=1, estimator=GAUSSIAN,
                                             **pre(transform), **QUIET))
    print("  channel_transform='std', KSG")
    for form, make in (FORMS[0], FORMS[1], FORMS[3]):
        x, target = make(far, t), make(y, t)
        run(f"mi(x, y, lag=1, window_size=1), x and y as {form}",
            lambda: nmi.mi(x, target, lag=1, window_size=1, estimator=KSG, **pre('std'), **QUIET))
        run(f"transfer_entropy(source=x, target=y, history_window=1), as {form}",
            lambda: nmi.transfer_entropy(source=x, target=target, history_window=1, estimator=KSG, **pre('std'),
                                         **QUIET))
    print("  the mean subtracted before the call, no preprocessing, the Gaussian estimator")
    centred = far - far.mean()
    run("mi(x - x.mean(), y, lag=1, window_size=1), arrays of 64 bits",
        lambda: nmi.mi(centred, y, lag=1, window_size=1, estimator=GAUSSIAN, **QUIET))
    run("transfer_entropy(source=x - x.mean(), target=y, history_window=1), arrays of 64 bits",
        lambda: nmi.transfer_entropy(source=centred, target=y, history_window=1, estimator=GAUSSIAN, **QUIET))


def part_2() -> None:
    print("PART 2. Each quantity over time on a signal far from zero")
    rng, drive, y, w = signals()
    far = 1e6 + 1e-3 * drive
    own = lfilter([1.0], [1.0, -0.8], rng.standard_normal(N))[:, None]
    far_own = 1e6 + 1e-3 * own
    print("  the signals: X and Y as in part 1. S is 1e6 + 0.001 * s, and s follows its own last value with the")
    print("  weight 0.8, so one step of its past gives 0.737 bits about its next value. W is noise.")
    record = lambda v: nmi.Continuous(v, sample_rate=1.0)  # noqa: E731
    for transform in ('std', None):
        for form, make in (("arrays of 64 bits", lambda v: v), ("records with sample_rate=1", record)):
            print(f"  {named(transform)}, {form}, the Gaussian estimator")
            x, target, third, s = make(far), make(y), make(w), make(far_own)
            keys = dict(estimator=GAUSSIAN, **pre(transform), **QUIET)
            run("active_information_storage(s, history_window=1)",
                lambda: nmi.active_information_storage(s, history_window=1, **keys))
            run("predictive_information(s, history_window=1, future_window=1)",
                lambda: nmi.predictive_information(s, history_window=1, future_window=1, **keys))
            run("cross_predictive_information(source=x, target=y, history_window=1, future_window=1)",
                lambda: nmi.cross_predictive_information(source=x, target=target, history_window=1,
                                                         future_window=1, **keys))
            run("transfer_entropy(source=x, target=y, history_window=1)",
                lambda: nmi.transfer_entropy(source=x, target=target, history_window=1, **keys))
            run("transfer_entropy(source=x, target=y, history_window=1, both_directions=True)",
                lambda: nmi.transfer_entropy(source=x, target=target, history_window=1, both_directions=True,
                                             **keys))
            run("transfer_entropy(source=x, target=y, history_window=2, stride=2)",
                lambda: nmi.transfer_entropy(source=x, target=target, history_window=2, stride=2, **keys))
            run("conditional_transfer_entropy(source=x, target=y, given=w, history_window=1)",
                lambda: nmi.conditional_transfer_entropy(source=x, target=target, given=third, history_window=1,
                                                         **keys))
            run("mi_rate(x, y, history_window=2, half_window_x=1)",
                lambda: nmi.mi_rate(x, target, history_window=2, half_window_x=1, **keys))
            run("instantaneous_exchange(x, y, history_window=1)",
                lambda: nmi.instantaneous_exchange(x, target, history_window=1, **keys))
            run("directed_information_rate(source=x, target=y, history_window=1)",
                lambda: nmi.directed_information_rate(source=x, target=target, history_window=1, **keys))
            run("custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]})",
                lambda: nmi.custom_quantity({'x': x, 'y': target}, {'A': [('x', -1)], 'B': [('y', 0)]}, **keys))
    print("  the pairs of the channels, channel_transform='std', the Gaussian estimator")
    two = np.hstack([far, 1e6 + 1e-3 * w])
    for form, make in (("an array of 64 bits", lambda v: v), ("a record with sample_rate=1", record)):
        run(f"transfer_entropy(source=[x, w], target=y, history_window=1, pairwise=True), as {form}",
            lambda: nmi.transfer_entropy(source=make(two), target=make(y), history_window=1, pairwise=True,
                                         estimator=GAUSSIAN, **pre('std'), **QUIET))
        run(f"transfer_entropy([x, y], history_window=1, pairwise=True), one recording as {form}",
            lambda: nmi.transfer_entropy(make(np.hstack([far, 1e6 + 1e-3 * y])), history_window=1, pairwise=True,
                                         estimator=GAUSSIAN, **pre('std'), **QUIET))


def part_3() -> None:
    print("PART 3. Records that are read on the grid in time")
    rng, drive, y, w = signals()
    far, t = 1e6 + 1e-3 * drive, np.arange(N, dtype=float)
    paused = t.copy()
    paused[2000:] += 40.0
    trains = [np.sort(rng.uniform(0.0, N, 2000)) for _ in range(2)]
    print("  the signals: X and Y as in part 1. A record with a pause has 40 time steps without a sample after its")
    print("  sample 2000. The record of spikes has two neurons with 2000 spikes each.")
    for transform in ('std', None):
        print(f"  {named(transform)}, the Gaussian estimator")
        keys = dict(estimator=GAUSSIAN, **pre(transform), **QUIET)
        run("transfer_entropy(source=x, target=y, history_window=1), records with a pause",
            lambda: nmi.transfer_entropy(source=nmi.Continuous(far, timestamps=paused),
                                         target=nmi.Continuous(y, timestamps=paused), history_window=1, **keys))
        run("mi(x, y, lag=1, window_size=1), records with a pause",
            lambda: nmi.mi(nmi.Continuous(far, timestamps=paused), nmi.Continuous(y, timestamps=paused), lag=1,
                           window_size=1, **keys))
        for method in ('linear', 'previous'):
            run(f"transfer_entropy(source=x, target=y, history_window=1), records with interpolation_method={method!r}",
                lambda: nmi.transfer_entropy(
                    source=nmi.Continuous(far, timestamps=t, interpolation_method=method),
                    target=nmi.Continuous(y, timestamps=t, interpolation_method=method), history_window=1, **keys))
        run("conditional_transfer_entropy(source=x, target=y, given=nmi.Spikes(trains, bin_size=1), history_window=1)",
            lambda: nmi.conditional_transfer_entropy(
                source=nmi.Continuous(far, timestamps=t), target=nmi.Continuous(y, timestamps=t),
                given=nmi.Spikes(trains, bin_size=1.0), history_window=1, **keys))
        run("transfer_entropy(source=x, target=y, history_window=1), tensors of 64 bits in records with a pause",
            lambda: nmi.transfer_entropy(source=nmi.Continuous(torch.tensor(far), timestamps=paused),
                                         target=nmi.Continuous(torch.tensor(y), timestamps=paused),
                                         history_window=1, **keys))


def part_4() -> None:
    print("PART 4. Signals near zero, with nine digits of each estimate")
    rng, drive, y, w = signals()
    x = np.hstack([drive, 0.5 * drive + rng.standard_normal((N, 1))])
    print("  the signals: X has two channels of the scale 1 in 64 bits. Channel 0 is the drive of Y. Channel 1")
    print("  is half the drive plus noise.")
    nine = lambda result: bits(result, 9)  # noqa: E731
    forms = (("an array of 64 bits", lambda v: v), ("a record of an array of 64 bits", lambda v:
              nmi.Continuous(v, sample_rate=1.0)),
             ("a tensor of 64 bits", lambda v: torch.tensor(v)), ("an array of 32 bits", lambda v:
              v.astype(np.float32)),
             ("a record of an array of 32 bits", lambda v: nmi.Continuous(v.astype(np.float32), sample_rate=1.0)))
    for name, estimator in (('the Gaussian estimator', GAUSSIAN), ('KSG', KSG)):
        for transform, time in ((None, None), ('std', None), ('zca', None), ('pca', None), ('copula', None),
                                (None, 'ar'), ('std', 'ar')):
            print(f"  {named(transform, time)}, {name}")
            for form, make in forms:
                run(f"transfer_entropy(source=x, target=y, history_window=1), as {form}",
                    lambda: nmi.transfer_entropy(source=make(x), target=make(y), history_window=1,
                                                 estimator=estimator, **pre(transform, time), **QUIET), value=nine)
    print("  a rate quantity, the Gaussian estimator")
    for transform, time in ((None, None), ('std', None), (None, 'ar'), ('std', 'ar')):
        for form, make in forms:
            run(f"mi_rate(x, y, history_window=2, half_window_x=1), {named(transform, time)}, as {form}",
                lambda: nmi.mi_rate(make(x), make(y), history_window=2, half_window_x=1, estimator=GAUSSIAN,
                                    **pre(transform, time), **QUIET), value=nine, width=122)
    print("  the same signals 1000 away from zero, where floats of 32 bits are 6.1e-05 apart")
    for transform in (None, 'std'):
        for form, make in forms:
            run(f"transfer_entropy(source=x + 1000, target=y, history_window=1), {named(transform)}, as {form}",
                lambda: nmi.transfer_entropy(source=make(x + 1000.0), target=make(y), history_window=1,
                                             estimator=GAUSSIAN, **pre(transform), **QUIET), value=nine, width=122)
    print("  a network of 20 epochs on the CPU, channel_transform='std'")
    training = nmi.Training(max_epochs=20, batch_size=128)
    for form, make in forms:
        run(f"transfer_entropy(source=x, target=y, history_window=1, training=Training(max_epochs=20)), as {form}",
            lambda: nmi.transfer_entropy(source=make(x[:2000]), target=make(y[:2000]), history_window=1,
                                         training=training, device='cpu', **pre('std'), **QUIET),
            value=lambda result: bits(result, 6), width=122)


def part_5() -> None:
    print("PART 5. Whole numbers")
    rng, drive, y, w = signals()
    steps = rng.integers(-3, 4, (N, 1))
    target = np.roll(steps, 1, axis=0) + rng.standard_normal((N, 1))
    print("  the signals: K has the whole numbers -3 to 3. X is 1000000000 + K in whole numbers of 64 bits. Floats")
    print("  of 32 bits are 64 apart there, so every sample of X is 1e9 in 32 bits. Y follows K one step later.")
    forms = (("an array of whole numbers of 64 bits", lambda v: v),
             ("a tensor of whole numbers of 64 bits", lambda v: torch.tensor(v)),
             ("a record of the array", lambda v: nmi.Continuous(v, sample_rate=1.0)),
             ("an array of floats of 64 bits", lambda v: v.astype(float)))
    for transform in ('std', None):
        print(f"  {named(transform)}, the Gaussian estimator")
        for form, make in forms:
            x, other = make(1_000_000_000 + steps), make(target)
            run(f"mi(x, y, lag=1, window_size=1), x as {form}",
                lambda: nmi.mi(x, other, lag=1, window_size=1, estimator=GAUSSIAN, **pre(transform), **QUIET))
            run(f"transfer_entropy(source=x, target=y, history_window=1), x as {form}",
                lambda: nmi.transfer_entropy(source=x, target=other, history_window=1, estimator=GAUSSIAN,
                                             **pre(transform), **QUIET))
    print("  whole numbers that floats of 32 bits represent exactly, beside a target of 32 bits, with nine digits")
    nine = lambda result: bits(result, 9)  # noqa: E731
    single = target.astype(np.float32)
    for kind in ('int16', 'uint16', 'int8', 'bool', 'float16'):
        values = (steps > 0) if kind == 'bool' else (1000 + 30 * steps if kind.endswith('16') else steps).astype(kind)
        for transform in ('std', None):
            for form, make in (("an array", lambda v: v), ("a record", lambda v: nmi.Continuous(v, sample_rate=1.0))):
                run(f"transfer_entropy(source=x, target=y, history_window=1), {named(transform)}, x as {form} of "
                    f"{kind}",
                    lambda: nmi.transfer_entropy(source=make(values), target=make(single), history_window=1,
                                                 estimator=GAUSSIAN, **pre(transform), **QUIET), value=nine,
                    width=122)


def part_6() -> None:
    print("PART 6. Arrays that torch does not take as they are (R127)")
    rng, drive, y, w = signals()
    print("  the signals: X is the drive of Y. A reversed view is x[::-1]. The other arrays have the values of X as")
    print("  numpy.longdouble, as big-endian floats of 64 bits and as objects.")
    views = (("a reversed view of an array of 64 bits", drive[::-1], y[::-1]),
             ("a reversed view of an array of 32 bits", drive.astype(np.float32)[::-1], y.astype(np.float32)[::-1]),
             ("an array of numpy.longdouble", drive.astype(np.longdouble), y.astype(np.longdouble)),
             ("an array of big-endian floats", drive.astype('>f8'), y.astype('>f8')),
             ("an array of objects", drive.astype(object), y.astype(object)))
    for form, x, target in views:
        run(f"mi(x, y), x and y as {form}", lambda: nmi.mi(x, target, estimator=GAUSSIAN, **QUIET))
        run(f"mi(x, y, lag=1, window_size=1), x and y as {form}",
            lambda: nmi.mi(x, target, lag=1, window_size=1, estimator=GAUSSIAN, **QUIET))
        run(f"transfer_entropy(source=x, target=y, history_window=1), as {form}",
            lambda: nmi.transfer_entropy(source=x, target=target, history_window=1, estimator=GAUSSIAN, **QUIET))
        run(f"transfer_entropy(source=x, target=y, history_window=1), as records of {form}",
            lambda: nmi.transfer_entropy(source=nmi.Continuous(x, sample_rate=1.0),
                                         target=nmi.Continuous(target, sample_rate=1.0), history_window=1,
                                         estimator=GAUSSIAN, **QUIET))


if __name__ == '__main__':
    torch.manual_seed(0)
    for part in (part_1, part_2, part_3, part_4, part_5, part_6):
        part()
        print()
    print(f"TOTALS. {TOTALS['calls']} calls. {TOTALS['stops']} of them stop.")
