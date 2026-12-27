"""How many rows, windows, samples and spikes does a message count, and what does it call them?

The script follows the entries R103, R156, R158 to R161, R176 and R197 to R202 of
plan/part2/7_audit_before_release.md. R103 is about the number of the rows in one block of a block shuffle. Each of the
others is about a number or a word of a message. Every part prints a count of its own beside the number of the library.

- Part 1 runs permutation tests with shuffle_method='block'. It reads the order in which the trial moves X. It prints
  the number of the rows (or samples) of X in one block beside the number of the rows that start inside the samples of
  one row (R103).
- Part 2 runs permutation tests with a circular shift. It prints the line or the refusal about the shift beside the
  length of the array that the trial moves (R156, R197).
- Part 3 runs mi() on spike trains and recordings that end at different times or have a spike at their end, with and
  without a lag. It prints the lines about samples and spikes that no window reads. Beside them it prints a count of
  the samples outside the stretch that every signal covers and of the spikes at its end that none of the windows of the
  call reads (R158, R198). It does the same for two recordings with sample periods of their own and for signals without
  a clock that differ in length (R199). The windows of these calls are built from data in which every sample has a
  channel of its own, so the channels of the windows give the samples that the call reads.
- Part 4 prints the line of the lag for pairs of one recording, for pairs of two and for a third signal (R159).
- Part 5 reads the setting out of the message about dropped windows and runs the call again with it. It prints the
  number of the message beside the number of the windows of the second call (R160).
- Part 6 fills the pause of a recording with interpolation_method='linear'. It prints the numbers of the warning about
  filled values and of the line of the log beside a count over the rows of the quantity (R161). It then prints this
  warning and the warning about labels off their clock for pairs of channels and under equalize_rows=True, with the
  number of times that the call raises them (R200).
- Part 7 runs calls with a random split on rows whose span lies near one step. It prints the rows that the warning
  names beside the number of the rows that start before the reach of a row ends, with the tolerance of a hundredth of
  a step (R176).
- Part 8 prints the lines about the rows of a pair of channels over time beside those of the same two channels given as
  two signals (R201).
- Part 9 prints the lines about training rows that move for estimators that train a network and for estimators that
  train none (R202).

A line "logs", "warns" or "stops" gives the sentences of the message that the part is about. Run it from the root of
the repository:

    python plan/part2/established/audit_before_release_probes/the_counts_of_the_messages.py

A copy of the script in the root of a worktree of an earlier commit prints the lines of that commit.


OUTPUT_BEFORE (commit f031b73, before the step F-88):

PART 1. The number of the rows (or samples) of X in one block of a block shuffle (R103)
  the signals: 300 samples of two channels. Pairs are the pair (0, 1).
  transfer_entropy, two signals, history_window=3, stride=1, rows stay                     returns 0.004423 bits
      the trial moves 297 rows that lie 1 apart in blocks of 4 | 4 rows start inside the 4 samples of one row
  transfer_entropy, two signals, history_window=3, stride=3, rows move                     returns 0.001368 bits
      the trial moves 297 rows that lie 1 apart in blocks of 4 | 4 rows start inside the 4 samples of one row
  transfer_entropy, two signals, history_window=3, stride=3, rows stay                     returns 0.001368 bits
      the trial moves 99 rows that lie 3 apart in blocks of 2 | 2 rows start inside the 4 samples of one row
  transfer_entropy, two signals, history_window=3, stride=10, rows move                    returns 0.152080 bits
      the trial moves 297 rows that lie 1 apart in blocks of 4 | 4 rows start inside the 4 samples of one row
  transfer_entropy, two signals, history_window=3, stride=10, rows stay                    returns 0.127585 bits
      the trial moves 30 rows that lie 10 apart in blocks of 1 | 1 rows start inside the 4 samples of one row
  transfer_entropy, two signals, history_window=9, stride=1, rows stay                     returns 0.030858 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, two signals, history_window=9, stride=3, rows move                     returns 0.081158 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, two signals, history_window=9, stride=3, rows stay                     returns 0.081158 bits
      the trial moves 97 rows that lie 3 apart in blocks of 4 | 4 rows start inside the 10 samples of one row
  transfer_entropy, two signals, history_window=9, stride=10, rows move                    returns 1.119937 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, two signals, history_window=9, stride=10, rows stay                    returns 0.727352 bits
      the trial moves 30 rows that lie 10 apart in blocks of 1 | 1 rows start inside the 10 samples of one row
  transfer_entropy, pairs, history_window=9, stride=1, rows stay                           returns 0.030858 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, pairs, history_window=9, stride=3, rows move                           returns 0.081158 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, pairs, history_window=9, stride=3, rows stay                           returns 0.081158 bits
      the trial moves 97 rows that lie 3 apart in blocks of 4 | 4 rows start inside the 10 samples of one row
  transfer_entropy, pairs, history_window=9, stride=10, rows move                          returns 1.119937 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, pairs, history_window=9, stride=10, rows stay                          returns 0.727352 bits
      the trial moves 30 rows that lie 10 apart in blocks of 1 | 1 rows start inside the 10 samples of one row
  conditional_transfer_entropy, pairs, history_window=9, stride=10, rows stay              returns 2.978036 bits
      the trial moves 30 rows that lie 10 apart in blocks of 1 | 1 rows start inside the 10 samples of one row
  active_information_storage, history_window=9, stride=3, rows stay                        returns 0.066149 bits
      the trial moves 97 rows that lie 3 apart in blocks of 4 | 4 rows start inside the 10 samples of one row
  mi, window_size=9, step_size=3, rows move                                                returns 0.427125 bits
      the trial moves 300 samples that lie 1 apart in blocks of 9 | 9 samples start inside the 9 samples of one row
  mi, window_size=9, step_size=3, rows stay                                                returns 0.434823 bits
      the trial moves 98 rows that lie 3 apart in blocks of 3 | 3 rows start inside the 9 samples of one row
  19 calls, 0 with blocks of another length

PART 2. The line and the refusal about a circular shift (R156, R197)
  the signals: 600 samples. The refusals read 12 samples.
  transfer_entropy, history_window=3                                                       returns 0.002129 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
      the trial moves an array of 597
  transfer_entropy, pairs                                                                  returns 0.003663 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
      the trial moves an array of 597
  transfer_entropy, stride=3, rows move                                                    returns 0.010090 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
      the trial moves an array of 597
  transfer_entropy, stride=3, rows stay                                                    returns 0.010090 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 199 samples of `source` by 20 to 179 samples.
      the trial moves an array of 199
  conditional_transfer_entropy                                                             returns 0.002123 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
      the trial moves an array of 597
  active_information_storage                                                               returns 0.004338 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `x` by 60 to 537 samples.
      the trial moves an array of 597
  active_information_storage of 12 samples, min_shift_fraction=0.45                        ValueError
      stops: Permutation(min_shift_fraction=0.45) leaves no circular shift of the 9 samples of `x`. A shift is drawn from 0.45 to 0.55 of the samples, here from 5 to 4 samples. No whole number of samples lies in that range.
  mi of rows                                                                               returns 0.002761 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
      the trial moves an array of 600
  mi, window_size=5, windows move                                                          returns 0.127761 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
      the trial moves an array of 600
  mi, window_size=5, windows stay                                                          returns 0.124733 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 120 samples of `x` by 12 to 108 samples.
      the trial moves an array of 120
  mi, window_size=5, step_size=1                                                           returns 0.018048 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 596 samples of `x` by 60 to 536 samples.
      the trial moves an array of 596
  mi of 120 rows of 5 samples                                                              returns 0.124733 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 120 samples of `x` by 12 to 108 samples.
      the trial moves an array of 120
  mi of 11 rows, min_shift_fraction=0.499                                                  ValueError
      stops: Permutation(min_shift_fraction=0.499) leaves no circular shift of the 11 samples of `x`. A shift is drawn from 0.499 to 0.501 of the samples, here from 6 to 5 samples. No whole number of samples lies in that range.

PART 3. The samples and the spikes that no window reads (R158, R198, R199)
  the signals: trains of 300 spikes with one at the time 0 and one at their end, and recordings with ten
  samples for each unit of time. Silent windows are kept.
  pairs of one record of two trains to 100                                                 returns 0.022664 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`.
      no window reads from the time 100 on: 2 (x, at its end)
  trains to 100 and 100                                                                    returns 0.067357 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 1 of the 300 spikes of `x` and 1 of the 300 spikes of `y`.
      no window reads from the time 100 on: 1 (x, at its end) and 1 (y, at its end)
  trains to 100 and 100, lag=1                                                             returns 0.014513 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 1 of the 300 spikes of `x` and 1 of the 300 spikes of `y`.
      no window reads from the time 100 on: 1 (x, at its end) and 1 (y, at its end)
  trains to 100 and 90                                                                     returns 0.041779 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every signal covers, so they leave out 30 of the 300 spikes of `x` and 1 of the 300 spikes of `y`.
      no window reads from the time 90 on: 30 (x) and 1 (y, at its end)
  trains to 100 and 90, lag=-1                                                             returns 0.073173 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every signal covers, so they leave out 26 of the 300 spikes of `x` and 1 of the 300 spikes of `y`.
      no window reads from the time 90 on: 26 (x) and 1 (y, at its end)
  trains to 100 and 90, lag=-1, windows move, a network                                    returns 0.000000 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every signal covers, so they leave out 26 of the 300 spikes of `x` and 1 of the 300 spikes of `y`.
      no window reads from the time 90 on: 26 (x) and 1 (y, at its end)
  recordings to 100 and 90                                                                 returns 0.996434 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every signal covers, so they leave out 100 of the 1000 samples of `x`.
      no window reads from the time 90 on: 100 (x) and 0 (y, at its end)
  recordings to 100 and 90, lag=-1                                                         returns 0.751782 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every signal covers, so they leave out 100 of the 1000 samples of `x`.
      no window reads from the time 90 on: 90 (x) and 0 (y, at its end)
  recordings to 100 and 90, lag=-1, windows move, no network                               returns 0.738925 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every signal covers, so they leave out 100 of the 1000 samples of `x`.
      no window reads from the time 90 on: 100 (x) and 0 (y, at its end)
  recordings to 100 and 90, lag=-1, windows move, a network                                returns 0.000000 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every signal covers, so they leave out 100 of the 1000 samples of `x`.
      no window reads from the time 90 on: 91 (x) and 0 (y, at its end)
  recordings to 100 and 90, lag=-10                                                        returns 0.888400 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every signal covers, so they leave out 100 of the 1000 samples of `x`.
      no window reads from the time 90 on: 0 (x) and 0 (y, at its end)
  recordings to 90 and 100, lag=3, windows of 0.2 that lie 0.5 apart                       returns 0.026413 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every signal covers, so they leave out 100 of the 1000 samples of `y`.
      no window reads from the time 90 on: 0 (x, at its end) and 88 (y)
  a train to 100 beside a recording to 100                                                 returns 0.063861 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 1 of the 300 spikes of `x`.
      no window reads from the time 100 on: 1 (x, at its end) and 0 (y, at its end)
  trains to 100 and 100 with duration=90, one more spike of x at 90                        returns 0.033066 bits
      logs: nmi.Spikes(duration=90) ends the signal `x` at 90. The windows leave out 31 of its 301 spikes, because these come after that time.
      logs: nmi.Spikes(duration=90) ends the signal `y` at 90. The windows leave out 28 of its 300 spikes, because these come after that time.
      spikes at the time 90: 1 of x and 0 of y | after it: 30 of x and 28 of y
  periods of 0.2 and 0.3, to 60 and 54, window_size=1.2, lag=0, a network                  returns 0.000000 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 54 that every signal covers, so they leave out 30 of the 300 samples of `x`.
      no window reads, from the end of the shorter signal on: 30 (x) and 0 (y)
  periods of 0.2 and 0.3, to 60 and 54, window_size=1.2, lag=-2.4, a network               returns 0.000000 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 54 that every signal covers, so they leave out 30 of the 300 samples of `x`.
      no window reads, from the end of the shorter signal on: 21 (x) and 0 (y)
  periods of 0.2 and 0.3, to 60 and 54, window_size=1.2, lag=-3.7, a network               returns 0.000387 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 54 that every signal covers, so they leave out 30 of the 300 samples of `x`.
      no window reads, from the end of the shorter signal on: 15 (x) and 0 (y)
  periods of 0.2 and 0.3, to 60 and 54, window_size=1.2, lag=3, a network                  returns 0.000453 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 54 that every signal covers, so they leave out 30 of the 300 samples of `x`.
      no window reads, from the end of the shorter signal on: 30 (x) and 0 (y)
  periods of 0.25 and 0.4, windows of 0.8 that lie 4 apart, lag=-3.7                       returns 0.524957 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 54 that every signal covers, so they leave out 24 of the 240 samples of `x`.
      no window reads, from the end of the shorter signal on: 20 (x) and 0 (y)
  arrays of 1000 and 900 samples, window_size=10, lag=0                                    returns 0.996434 bits
      warns: The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x`
      no window reads, from the end of the shorter signal on: 100 (x) and 0 (y)
  arrays of 1000 and 900 samples, window_size=10, lag=-10                                  returns 0.751782 bits
      warns: The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x`
      no window reads, from the end of the shorter signal on: 90 (x) and 0 (y)
  arrays of 1000 and 900 samples, window_size=10, lag=-50                                  returns 0.998527 bits
      warns: The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x`
      no window reads, from the end of the shorter signal on: 50 (x) and 0 (y)
  arrays of 1000 and 900 samples, window_size=10, lag=-100                                 returns 0.888400 bits
      warns: The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x`
      no window reads, from the end of the shorter signal on: 0 (x) and 0 (y)

PART 4. The signals that the line of the lag names (R159)
  the signals: 400 samples. The lag moves the second channel of a pair and the third signal.
  mi(x, y)                                                                                 returns 1.169080 bits
      logs: At lag=5 the window of `x` at the time t pairs with the window of `y` at the time t + 5.
  mi(x, pairwise=True)                                                                     returns 0.231846 0.283506 bits
      logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5.
  conditional_mi(x, y, given=w)                                                            returns 1.191260 bits
      logs: At lag=5 the window of `x` at the time t pairs with the window of `y` and `given` at the time t + 5.
  conditional_mi(x, y, given=w, pairwise=[(0, 1)])                                         returns 0.212111 bits
      logs: At lag=5 the window of `x` at the time t pairs with the window of `y` and `given` at the time t + 5.
  conditional_mi(x, given=w, pairwise=True)                                                returns 0.234470 0.347565 bits
      logs: At lag=5 the window of `x` at the time t pairs with the window of `given` at the time t + 5.
  conditional_transfer_entropy(x, given=w, pairwise=[(0, 1)])                              returns 0.003667 bits
      logs: At lag=2 step t of `x` pairs with step t + 2 of `given`.

PART 5. The windows that the setting of the message keeps (R160)
  the signals: a recording with a pause, 600 samples on a grid of 1000 steps, and a train of 8000 spikes
  mi(x, pairwise=True, window_size=5, step_size=1), windows move                           returns 0.061345 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 996 of the 996 windows
    the call with this setting                                                             returns 0.066848 bits
      it keeps 995 | ANOTHER NUMBER
  mi(x, pairwise=True, window_size=5, step_size=1), windows stay                           returns 0.061345 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 996 of the 996 windows
    the call with this setting                                                             returns 0.066147 bits
      it keeps 996
  mi(x, pairwise=True, window_size=5, step_size=1, lag=3), windows move                    returns 0.069087 0.028886 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 993 of the 993 windows
    the call with this setting                                                             returns 0.077003 0.033928 bits
      it keeps 992 | ANOTHER NUMBER
  mi(x, pairwise=True, window_size=5, step_size=1, lag=3), windows stay                    returns 0.069087 0.028886 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 993 of the 993 windows
    the call with this setting                                                             returns 0.076915 0.033302 bits
      it keeps 993
  mi(x, pairwise=True, window_size=5, step_size=3), windows move                           returns 0.140753 bits
      warns: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 331 of the 331 windows
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 331 of the 331 windows
    the call with this setting                                                             returns 0.134005 bits
      it keeps 331
  mi(x, pairwise=True, window_size=5, step_size=3), windows stay                           returns 0.140086 bits
      warns: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 332 of the 332 windows
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 332 of the 332 windows
    the call with this setting                                                             returns 0.133395 bits
      it keeps 332
  conditional_mi(x, given=spikes, pairwise=True, window_size=5, step_size=1), windows move returns 0.042663 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 995 of the 995 windows
    the call with this setting                                                             returns 0.516533 bits
      it keeps 994 | ANOTHER NUMBER
  transfer_entropy(x, pairwise=[(0, 1)], history_window=3)                                 returns 0.013949 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 997 of the 997 rows
    the call with this setting                                                             returns 0.013459 bits
      it keeps 997

PART 6. The warning about filled values and the line of the log (R161, R200)
  the signals: recordings with a pause, 600 samples on a grid of 1000 steps. 'linear' fills the pause.
  transfer_entropy(x, pairwise=[(0, 1)], history_window=3)                                 returns 0.016740 bits
      warns: 400 of the 1000 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      logs: 400 values of the kept rows of the signal `x` are no recorded sample
      a count over the rows: x: 401 of 997 above 0.3, 397 without a recorded value, 400 filled steps
  transfer_entropy(source, target, history_window=3)                                       returns 0.056112 bits
      warns: 400 of the 1000 kept windows of the signal `source` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      warns: 400 of the 1000 kept windows of the signal `target` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      logs: 400 values of the kept rows of the signal `source` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept rows of the signal `target` are no recorded sample
      a count over the rows: source: 402 of 997 above 0.3, 398 without a recorded value, 400 filled steps; target: 401 of 997 above 0.3, 397 without a recorded value, 400 filled steps
  the same, the target without an interpolation                                            returns 0.002083 bits
      warns: 400 of the 1000 kept windows of the signal `source` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      logs: 400 values of the kept rows of the signal `source` are no recorded sample
      a count over the rows: source: 0 of 594 above 0.3, 0 without a recorded value, 0 filled steps; target: 0 of 594 above 0.3, 0 without a recorded value, 0 filled steps
  the same with both, stride=3, rows move                                                  returns 0.100119 bits
      warns: 400 of the 1000 kept windows of the signal `source` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      warns: 400 of the 1000 kept windows of the signal `target` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      logs: 400 values of the kept rows of the signal `source` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept rows of the signal `target` are no recorded sample
      a count over the rows: source: 134 of 332 above 0.3, 133 without a recorded value, 400 filled steps; target: 133 of 332 above 0.3, 133 without a recorded value, 400 filled steps
  the same with both, stride=3, rows stay                                                  returns 0.096650 bits
      warns: 400 of the 1000 kept windows of the signal `source` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      warns: 400 of the 1000 kept windows of the signal `target` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      logs: 400 values of the kept rows of the signal `source` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept rows of the signal `target` are no recorded sample
      a count over the rows: source: 134 of 333 above 0.3, 133 without a recorded value, 400 filled steps; target: 133 of 333 above 0.3, 133 without a recorded value, 400 filled steps
  the same with both, stride=10, rows move                                                 returns 0.199717 bits
      warns: 400 of the 1000 kept windows of the signal `source` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      warns: 400 of the 1000 kept windows of the signal `target` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      logs: 400 values of the kept rows of the signal `source` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept rows of the signal `target` are no recorded sample
      a count over the rows: source: 40 of 99 above 0.3, 40 without a recorded value, 120 filled steps; target: 40 of 99 above 0.3, 40 without a recorded value, 160 filled steps
  the same with both, stride=10, rows stay                                                 returns 0.202217 bits
      warns: 400 of the 1000 kept windows of the signal `source` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      warns: 400 of the 1000 kept windows of the signal `target` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      logs: 400 values of the kept rows of the signal `source` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept rows of the signal `target` are no recorded sample
      a count over the rows: source: 40 of 100 above 0.3, 40 without a recorded value, 120 filled steps; target: 40 of 100 above 0.3, 40 without a recorded value, 160 filled steps
  active_information_storage(x, history_window=9)                                          returns 0.496697 bits
      warns: 400 of the 1000 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value.
      logs: 400 values of the kept rows of the signal `x` are no recorded sample
      a count over the rows: x: 403 of 991 above 0.3, 391 without a recorded value, 400 filled steps
  mi(x, y, window_size=5), windows stay                                                    returns 0.620186 bits
      warns: 80 of the 200 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value.
      warns: 80 of the 200 kept windows of the signal `y` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value.
      logs: 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept windows of the signal `y` are no recorded sample
      a count over the rows: x: 80 of 200 above 0.3, 80 without a recorded value, 400 filled steps; y: 80 of 200 above 0.3, 80 without a recorded value, 400 filled steps
  the same warning (R200)
  mi(x, pairwise=True, window_size=5), three channels                                      returns 0.129417 0.758282 0.239851 bits
      warns: 80 of the 199 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value.
      logs: 400 values of the kept windows of the signal `x` are no recorded sample
      the call raises it 4 times
  mi(x, y, window_size=[5, 20], equalize_rows=True)                                        returns 0.214022 0.537851 bits
      warns: 80 of the 199 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value.
      warns: 80 of the 199 kept windows of the signal `y` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value.
      logs: 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept windows of the signal `y` are no recorded sample
      a count over the rows: x in the first 49 windows of 5: 0 of 49 above 0.3, 0 without a recorded value, 0 filled steps
  mi(x, y, window_size=20)                                                                 returns 0.537851 bits
      warns: 20 of the 49 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 20 kept windows hold no recorded value.
      warns: 20 of the 49 kept windows of the signal `y` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 20 kept windows hold no recorded value.
      logs: 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept windows of the signal `y` are no recorded sample
      a count over the rows: x: 20 of 49 above 0.3, 20 without a recorded value, 400 filled steps
  the warning about labels off their clock (R200)
  the signals: 1000 labels at random times from 0 to 1000 and 1000 samples
  mi(labels, y, window_size=5)                                                             returns 0.000000 bits
      warns: 158 of the 883 labels of the kept windows
      the call raises it 1 time
  mi(labels, y, window_size=20)                                                            returns 0.000000 bits
      warns: 208 of the 862 labels of the kept windows
      the call raises it 1 time
  mi(labels, y, window_size=[5, 20], equalize_rows=True)                                   returns 0.078539 0.000000 bits
      warns: 158 of the 883 labels of the kept windows
      the call raises it 2 times

PART 7. The rows that share samples with a held-out row under a random split (R176)
  the signals: 20000 samples for the steps of 200 and 50 and 2000 for the others, or trains of 4000 spikes
  from the time 0 to the time 2000
  window_size=1, step_size=200, windows move                                               returns 0.000030 bits
      warns: A held-out row therefore shares samples with up to 0 rows around it
      a row reaches 1.005 steps: 0 rows before it and 0 after it
  window_size=1, step_size=50, windows move                                                returns 0.000000 bits
      warns: A held-out row therefore shares samples with the row before it
      a row reaches 1.02 steps: 1 rows before it and 0 after it
  window_size=1, step_size=1, windows stay                                                 returns 0.000000 bits
      a row reaches 1 steps: 0 rows before it and 0 after it
  spikes, window_size=1.005, step_size=1, windows stay                                     returns 0.000017 bits
      warns: A held-out row therefore shares samples with up to 0 rows around it
      a row reaches 1.005 steps: 0 rows before it and 0 after it
  spikes, window_size=1.02, step_size=1, windows stay                                      returns 0.000000 bits
      warns: A held-out row therefore shares samples with up to 2 rows around it
      a row reaches 1.02 steps: 1 rows before it and 1 after it
  window_size=5, step_size=5, windows move                                                 returns 0.000000 bits
      warns: A held-out row therefore shares samples with the row before it
      a row reaches 2 steps: 1 rows before it and 0 after it

PART 8. The rows of a pair of channels over time (R201)
  the signals: 400 samples of two channels. The pair is (0, 1).
  transfer_entropy, a pair of channels, stride=1, rows stay                                returns 0.008196 bits
      logs: TE(source→target): 397 rows with every offset
      logs: Data check: 397 rows reach
  transfer_entropy, the two channels as two signals, stride=1, rows stay                   returns 0.008196 bits
      logs: TE(source→target): 397 rows with every offset
      logs: Data check: 397 rows reach
  transfer_entropy, a pair of channels, stride=3, rows move                                returns 0.019683 bits
      logs: TE(source→target): 397 rows with every offset
      logs: Data check: 397 rows reach
  transfer_entropy, the two channels as two signals, stride=3, rows move                   returns 0.019683 bits
      warns: Only 132 rows reach the estimator
      logs: TE(source→target): 132 rows with every offset
      logs: Data check: 132 rows reach
  transfer_entropy, a pair of channels, stride=3, rows stay                                returns 0.021976 bits
      warns: Only 133 rows reach the estimator
      logs: TE(source→target): 133 rows with every offset
      logs: Data check: 133 rows reach
  transfer_entropy, the two channels as two signals, stride=3, rows stay                   returns 0.021976 bits
      warns: Only 133 rows reach the estimator
      logs: TE(source→target): 133 rows with every offset
      logs: Data check: 133 rows reach

PART 9. The lines about training rows that move (R202)
  the signals: 600 samples in windows of 5. Windows that start one sample apart have no offset but 0.
  mi, step_size=5, estimator 'ksg'                                                         returns 0.089915 bits
      logs: The windows of the training rows move at each epoch
  mi, step_size=1, estimator 'ksg'                                                         returns 0.069942 bits
      logs: No time inside one step of 1 but 0 is a whole number
  mi, step_size=5, estimator 'gaussian'                                                    returns 0.153146 bits
      logs: The windows of the training rows move at each epoch
  mi, step_size=1, estimator 'gaussian'                                                    returns 0.024616 bits
      logs: No time inside one step of 1 but 0 is a whole number
  mi, step_size=5, estimator 'infonce'                                                     returns 0.000341 bits
      logs: The windows of the training rows move at each epoch
  mi, step_size=1, estimator 'infonce'                                                     returns 0.000000 bits
      logs: No time inside one step of 1 but 0 is a whole number
  mi, step_size=1, estimator 'gaussian', use_random_window_offset=True by name             returns 0.024616 bits
      warns: Training(use_random_window_offset=True) has no effect here
  mi, step_size=1, estimator 'infonce', use_random_window_offset=True by name              returns 0.000000 bits
      warns: Training(use_random_window_offset=True) has no effect here
  mi, step_size=5, a grid over the estimators 'gaussian' and 'infonce'                     returns 0.153146 0.000341 bits
      logs: The windows of the training rows move at each epoch

113 calls, 2 stop with an error


OUTPUT_AFTER (after the step F-88):

PART 1. The number of the rows (or samples) of X in one block of a block shuffle (R103)
  the signals: 300 samples of two channels. Pairs are the pair (0, 1).
  transfer_entropy, two signals, history_window=3, stride=1, rows stay                     returns 0.004423 bits
      the trial moves 297 rows that lie 1 apart in blocks of 4 | 4 rows start inside the 4 samples of one row
  transfer_entropy, two signals, history_window=3, stride=3, rows move                     returns 0.001368 bits
      the trial moves 297 rows that lie 1 apart in blocks of 4 | 4 rows start inside the 4 samples of one row
  transfer_entropy, two signals, history_window=3, stride=3, rows stay                     returns 0.001368 bits
      the trial moves 99 rows that lie 3 apart in blocks of 2 | 2 rows start inside the 4 samples of one row
  transfer_entropy, two signals, history_window=3, stride=10, rows move                    returns 0.152080 bits
      the trial moves 297 rows that lie 1 apart in blocks of 4 | 4 rows start inside the 4 samples of one row
  transfer_entropy, two signals, history_window=3, stride=10, rows stay                    returns 0.127585 bits
      the trial moves 30 rows that lie 10 apart in blocks of 1 | 1 rows start inside the 4 samples of one row
  transfer_entropy, two signals, history_window=9, stride=1, rows stay                     returns 0.030858 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, two signals, history_window=9, stride=3, rows move                     returns 0.081158 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, two signals, history_window=9, stride=3, rows stay                     returns 0.081158 bits
      the trial moves 97 rows that lie 3 apart in blocks of 4 | 4 rows start inside the 10 samples of one row
  transfer_entropy, two signals, history_window=9, stride=10, rows move                    returns 1.119937 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, two signals, history_window=9, stride=10, rows stay                    returns 0.727352 bits
      the trial moves 30 rows that lie 10 apart in blocks of 1 | 1 rows start inside the 10 samples of one row
  transfer_entropy, pairs, history_window=9, stride=1, rows stay                           returns 0.030858 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, pairs, history_window=9, stride=3, rows move                           returns 0.081158 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, pairs, history_window=9, stride=3, rows stay                           returns 0.081158 bits
      the trial moves 97 rows that lie 3 apart in blocks of 4 | 4 rows start inside the 10 samples of one row
  transfer_entropy, pairs, history_window=9, stride=10, rows move                          returns 1.119937 bits
      the trial moves 291 rows that lie 1 apart in blocks of 10 | 10 rows start inside the 10 samples of one row
  transfer_entropy, pairs, history_window=9, stride=10, rows stay                          returns 0.727352 bits
      the trial moves 30 rows that lie 10 apart in blocks of 1 | 1 rows start inside the 10 samples of one row
  conditional_transfer_entropy, pairs, history_window=9, stride=10, rows stay              returns 2.978036 bits
      the trial moves 30 rows that lie 10 apart in blocks of 1 | 1 rows start inside the 10 samples of one row
  active_information_storage, history_window=9, stride=3, rows stay                        returns 0.066149 bits
      the trial moves 97 rows that lie 3 apart in blocks of 4 | 4 rows start inside the 10 samples of one row
  mi, window_size=9, step_size=3, rows move                                                returns 0.427125 bits
      the trial moves 300 samples that lie 1 apart in blocks of 9 | 9 samples start inside the 9 samples of one row
  mi, window_size=9, step_size=3, rows stay                                                returns 0.434823 bits
      the trial moves 98 rows that lie 3 apart in blocks of 3 | 3 rows start inside the 9 samples of one row
  19 calls, 0 with blocks of another length

PART 2. The line and the refusal about a circular shift (R156, R197)
  the signals: 600 samples. The refusals read 12 samples.
  transfer_entropy, history_window=3                                                       returns 0.002129 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 597 rows of `source` by 60 to 537 rows.
      the trial moves an array of 597
  transfer_entropy, pairs                                                                  returns 0.003663 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 597 rows of `source` by 60 to 537 rows.
      the trial moves an array of 597
  transfer_entropy, stride=3, rows move                                                    returns 0.010090 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 597 rows of `source` by 60 to 537 rows. The estimate reads one in 3 of these rows.
      the trial moves an array of 597
  transfer_entropy, stride=3, rows stay                                                    returns 0.010090 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 199 rows of `source` by 20 to 179 rows.
      the trial moves an array of 199
  conditional_transfer_entropy                                                             returns 0.002123 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 597 rows of `source` by 60 to 537 rows.
      the trial moves an array of 597
  active_information_storage                                                               returns 0.004338 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 597 rows of `x` by 60 to 537 rows.
      the trial moves an array of 597
  active_information_storage of 12 samples, min_shift_fraction=0.45                        ValueError
      stops: Permutation(min_shift_fraction=0.45) leaves no circular shift of the 9 rows of `x`. A shift is drawn from 0.45 to 0.55 of the rows, here from 5 to 4 rows. No whole number of rows lies in that range.
  mi of rows                                                                               returns 0.002761 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
      the trial moves an array of 600
  mi, window_size=5, windows move                                                          returns 0.127761 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
      the trial moves an array of 600
  mi, window_size=5, windows stay                                                          returns 0.124733 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 120 windows of `x` by 12 to 108 windows.
      the trial moves an array of 120
  mi, window_size=5, step_size=1                                                           returns 0.018048 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 596 windows of `x` by 60 to 536 windows.
      the trial moves an array of 596
  mi of 120 rows of 5 samples                                                              returns 0.124733 bits
      logs: Permutation(min_shift_fraction=0.1) shifts the 120 samples of `x` by 12 to 108 samples.
      the trial moves an array of 120
  mi of 11 rows, min_shift_fraction=0.499                                                  ValueError
      stops: Permutation(min_shift_fraction=0.499) leaves no circular shift of the 11 samples of `x`. A shift is drawn from 0.499 to 0.501 of the samples, here from 6 to 5 samples. No whole number of samples lies in that range.

PART 3. The samples and the spikes that no window reads (R158, R198, R199)
  the signals: trains of 300 spikes with one at the time 0 and one at their end, and recordings with ten
  samples for each unit of time. Silent windows are kept.
  pairs of one record of two trains to 100                                                 returns 0.022664 bits
      logs: 2 of the 600 spikes of `x` lie at 100, the end of the signal. No window of the signal reaches beyond this time. A window reads the spikes before its end, so no window reads these spikes.
      no window reads from the time 100 on: 2 (x, at its end)
  trains to 100 and 100                                                                    returns 0.067357 bits
      logs: 1 of the 300 spikes of `x` lies at 100, the end of the signal. No window of the signal reaches beyond this time. A window reads the spikes before its end, so no window reads this spike.
      logs: 1 of the 300 spikes of `y` lies at 100, the end of the signal. No window of the signal reaches beyond this time. A window reads the spikes before its end, so no window reads this spike.
      no window reads from the time 100 on: 1 (x, at its end) and 1 (y, at its end)
  trains to 100 and 100, lag=1                                                             returns 0.014513 bits
      logs: 1 of the 300 spikes of `x` lies at 100, the end of the signal. No window of the signal reaches beyond this time. A window reads the spikes before its end, so no window reads this spike.
      logs: 1 of the 300 spikes of `y` lies at 100, the end of the signal. No window of the signal reaches beyond this time. A window reads the spikes before its end, so no window reads this spike.
      no window reads from the time 100 on: 1 (x, at its end) and 1 (y, at its end)
  trains to 100 and 90                                                                     returns 0.041779 bits
      logs: 1 of the 300 spikes of `y` lies at 90, the end of the signal. No window of the signal reaches beyond this time. A window reads the spikes before its end, so no window reads this spike.
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every signal covers, so they leave out 30 of the 300 spikes of `x`.
      no window reads from the time 90 on: 30 (x) and 1 (y, at its end)
  trains to 100 and 90, lag=-1                                                             returns 0.073173 bits
      logs: 1 of the 300 spikes of `y` lies at 90, the end of the signal. No window of the signal reaches beyond this time. A window reads the spikes before its end, so no window reads this spike.
      logs: The signals cover different stretches of time. Every signal covers the stretch from 0 to 90. Outside it the windows with lag=-1 leave out 26 of the 300 spikes of `x`.
      no window reads from the time 90 on: 26 (x) and 1 (y, at its end)
  trains to 100 and 90, lag=-1, windows move, a network                                    returns 0.000000 bits
      logs: 1 of the 300 spikes of `y` lies at 90, the end of the signal. No window of the signal reaches beyond this time. A window reads the spikes before its end, so no window reads this spike.
      logs: The signals cover different stretches of time. Every signal covers the stretch from 0 to 90. Outside it the windows with lag=-1 leave out 26 of the 300 spikes of `x`.
      no window reads from the time 90 on: 26 (x) and 1 (y, at its end)
  recordings to 100 and 90                                                                 returns 0.996434 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every signal covers, so they leave out 100 of the 1000 samples of `x`.
      no window reads from the time 90 on: 100 (x) and 0 (y, at its end)
  recordings to 100 and 90, lag=-1                                                         returns 0.751782 bits
      logs: The signals cover different stretches of time. Every signal covers the stretch from 0 to 90. Outside it the windows with lag=-1 leave out 90 of the 1000 samples of `x`.
      no window reads from the time 90 on: 90 (x) and 0 (y, at its end)
  recordings to 100 and 90, lag=-1, windows move, no network                               returns 0.738925 bits
      logs: The signals cover different stretches of time. Every signal covers the stretch from 0 to 90. Outside it the windows with lag=-1 leave out 100 of the 1000 samples of `x`.
      no window reads from the time 90 on: 100 (x) and 0 (y, at its end)
  recordings to 100 and 90, lag=-1, windows move, a network                                returns 0.000000 bits
      logs: The signals cover different stretches of time. Every signal covers the stretch from 0 to 90. Outside it the windows with lag=-1 leave out 91 of the 1000 samples of `x`.
      no window reads from the time 90 on: 91 (x) and 0 (y, at its end)
  recordings to 100 and 90, lag=-10                                                        returns 0.888400 bits
      no window reads from the time 90 on: 0 (x) and 0 (y, at its end)
  recordings to 90 and 100, lag=3, windows of 0.2 that lie 0.5 apart                       returns 0.026413 bits
      logs: The signals cover different stretches of time. Every signal covers the stretch from 0 to 90. Outside it the windows with lag=3 leave out 88 of the 1000 samples of `y`.
      no window reads from the time 90 on: 0 (x, at its end) and 88 (y)
  a train to 100 beside a recording to 100                                                 returns 0.063861 bits
      logs: 1 of the 300 spikes of `x` lies at 100, the end of the signal. No window of the signal reaches beyond this time. A window reads the spikes before its end, so no window reads this spike.
      no window reads from the time 100 on: 1 (x, at its end) and 0 (y, at its end)
  trains to 100 and 100 with duration=90, one more spike of x at 90                        returns 0.033066 bits
      logs: nmi.Spikes(duration=90) ends the signal `x` at 90. The windows leave out 31 of its 301 spikes, because these come at or after that time.
      logs: nmi.Spikes(duration=90) ends the signal `y` at 90. The windows leave out 28 of its 300 spikes, because these come at or after that time.
      spikes at the time 90: 1 of x and 0 of y | after it: 30 of x and 28 of y
  periods of 0.2 and 0.3, to 60 and 54, window_size=1.2, lag=0, a network                  returns 0.000000 bits
      logs: The signals cover different stretches of time. The windows read the stretch from 0 to 54 that every signal covers, so they leave out 30 of the 300 samples of `x`.
      no window reads, from the end of the shorter signal on: 30 (x) and 0 (y)
  periods of 0.2 and 0.3, to 60 and 54, window_size=1.2, lag=-2.4, a network               returns 0.000000 bits
      logs: The signals cover different stretches of time. Every signal covers the stretch from 0 to 54. Outside it the windows with lag=-2.4 leave out 21 of the 300 samples of `x`.
      no window reads, from the end of the shorter signal on: 21 (x) and 0 (y)
  periods of 0.2 and 0.3, to 60 and 54, window_size=1.2, lag=-3.7, a network               returns 0.000387 bits
      logs: The signals cover different stretches of time. Every signal covers the stretch from 0 to 54. Outside it the windows with lag=-3.7 leave out 15 of the 300 samples of `x`.
      no window reads, from the end of the shorter signal on: 15 (x) and 0 (y)
  periods of 0.2 and 0.3, to 60 and 54, window_size=1.2, lag=3, a network                  returns 0.000453 bits
      logs: The signals cover different stretches of time. Every signal covers the stretch from 0 to 54. Outside it the windows with lag=3 leave out 30 of the 300 samples of `x`.
      no window reads, from the end of the shorter signal on: 30 (x) and 0 (y)
  periods of 0.25 and 0.4, windows of 0.8 that lie 4 apart, lag=-3.7                       returns 0.524957 bits
      logs: The signals cover different stretches of time. Every signal covers the stretch from 0 to 54. Outside it the windows with lag=-3.7 leave out 20 of the 240 samples of `x`.
      no window reads, from the end of the shorter signal on: 20 (x) and 0 (y)
  arrays of 1000 and 900 samples, window_size=10, lag=0                                    returns 0.996434 bits
      warns: The call reads them on one clock from their first samples, so it leaves out the last 100 samples of `x`
      no window reads, from the end of the shorter signal on: 100 (x) and 0 (y)
  arrays of 1000 and 900 samples, window_size=10, lag=-10                                  returns 0.751782 bits
      warns: The call reads them on one clock from their first samples, so it leaves out 90 of the last 100 samples of `x`
      no window reads, from the end of the shorter signal on: 90 (x) and 0 (y)
  arrays of 1000 and 900 samples, window_size=10, lag=-50                                  returns 0.998527 bits
      warns: The call reads them on one clock from their first samples, so it leaves out 50 of the last 100 samples of `x`
      no window reads, from the end of the shorter signal on: 50 (x) and 0 (y)
  arrays of 1000 and 900 samples, window_size=10, lag=-100                                 returns 0.888400 bits
      warns: The call reads them on one clock from their first samples
      no window reads, from the end of the shorter signal on: 0 (x) and 0 (y)

PART 4. The signals that the line of the lag names (R159)
  the signals: 400 samples. The lag moves the second channel of a pair and the third signal.
  mi(x, y)                                                                                 returns 1.169080 bits
      logs: At lag=5 the window of `x` at the time t pairs with the window of `y` at the time t + 5.
  mi(x, pairwise=True)                                                                     returns 0.231846 0.283506 bits
      logs: At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5.
  conditional_mi(x, y, given=w)                                                            returns 1.191260 bits
      logs: At lag=5 the window of `x` at the time t pairs with the window of `y` and `given` at the time t + 5.
  conditional_mi(x, y, given=w, pairwise=[(0, 1)])                                         returns 0.212111 bits
      logs: At lag=5 the window of `x` at the time t pairs with the window of `y` and `given` at the time t + 5.
  conditional_mi(x, given=w, pairwise=True)                                                returns 0.234470 0.347565 bits
      logs: At lag=5 the window of `x` at the time t pairs with the window of `given` and `x` at the time t + 5.
  conditional_transfer_entropy(x, given=w, pairwise=[(0, 1)])                              returns 0.003667 bits
      logs: At lag=2 step t of `x` pairs with step t + 2 of `given` and `x`.

PART 5. The windows that the setting of the message keeps (R160)
  the signals: a recording with a pause, 600 samples on a grid of 1000 steps, and a train of 8000 spikes
  mi(x, pairwise=True, window_size=5, step_size=1), windows move                           returns 0.061345 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 995 of the 996 windows
    the call with this setting                                                             returns 0.066848 bits
      it keeps 995
  mi(x, pairwise=True, window_size=5, step_size=1), windows stay                           returns 0.061345 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 996 of the 996 windows
    the call with this setting                                                             returns 0.066147 bits
      it keeps 996
  mi(x, pairwise=True, window_size=5, step_size=1, lag=3), windows move                    returns 0.069087 0.028886 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 992 of the 993 windows
    the call with this setting                                                             returns 0.077003 0.033928 bits
      it keeps 992
  mi(x, pairwise=True, window_size=5, step_size=1, lag=3), windows stay                    returns 0.069087 0.028886 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 993 of the 993 windows
    the call with this setting                                                             returns 0.076915 0.033302 bits
      it keeps 993
  mi(x, pairwise=True, window_size=5, step_size=3), windows move                           returns 0.140753 bits
      warns: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 331 of the 331 windows
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 331 of the 331 windows
    the call with this setting                                                             returns 0.134005 bits
      it keeps 331
  mi(x, pairwise=True, window_size=5, step_size=3), windows stay                           returns 0.140086 bits
      warns: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 332 of the 332 windows
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 332 of the 332 windows
    the call with this setting                                                             returns 0.133395 bits
      it keeps 332
  conditional_mi(x, given=spikes, pairwise=True, window_size=5, step_size=1), windows move returns 0.042663 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 994 of the 995 windows
    the call with this setting                                                             returns 0.516533 bits
      it keeps 994
  transfer_entropy(x, pairwise=[(0, 1)], history_window=3)                                 returns 0.013949 bits
      logs: x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5) keeps 997 of the 997 rows
    the call with this setting                                                             returns 0.013459 bits
      it keeps 997

PART 6. The warning about filled values and the line of the log (R161, R200)
  the signals: recordings with a pause, 600 samples on a grid of 1000 steps. 'linear' fills the pause.
  transfer_entropy(x, pairwise=[(0, 1)], history_window=3)                                 returns 0.016740 bits
      warns: 401 of the 997 kept rows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 397 kept rows hold no recorded value.
      logs: 400 values of the kept rows of the signal `x` are no recorded sample
      a count over the rows: x: 401 of 997 above 0.3, 397 without a recorded value, 400 filled steps
  transfer_entropy(source, target, history_window=3)                                       returns 0.056112 bits
      warns: 402 of the 997 kept rows of the signal `source` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 398 kept rows hold no recorded value.
      warns: 401 of the 997 kept rows of the signal `target` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 397 kept rows hold no recorded value.
      logs: 400 values of the kept rows of the signal `source` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept rows of the signal `target` are no recorded sample
      a count over the rows: source: 402 of 997 above 0.3, 398 without a recorded value, 400 filled steps; target: 401 of 997 above 0.3, 397 without a recorded value, 400 filled steps
  the same, the target without an interpolation                                            returns 0.002083 bits
      a count over the rows: source: 0 of 594 above 0.3, 0 without a recorded value, 0 filled steps; target: 0 of 594 above 0.3, 0 without a recorded value, 0 filled steps
  the same with both, stride=3, rows move                                                  returns 0.100119 bits
      warns: 134 of the 332 kept rows of the signal `source` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 133 kept rows hold no recorded value.
      warns: 133 of the 332 kept rows of the signal `target` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 133 kept rows hold no recorded value.
      logs: 400 values of the kept rows of the signal `source` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept rows of the signal `target` are no recorded sample
      a count over the rows: source: 134 of 332 above 0.3, 133 without a recorded value, 400 filled steps; target: 133 of 332 above 0.3, 133 without a recorded value, 400 filled steps
  the same with both, stride=3, rows stay                                                  returns 0.096650 bits
      warns: 134 of the 333 kept rows of the signal `source` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 133 kept rows hold no recorded value.
      warns: 133 of the 333 kept rows of the signal `target` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 133 kept rows hold no recorded value.
      logs: 400 values of the kept rows of the signal `source` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept rows of the signal `target` are no recorded sample
      a count over the rows: source: 134 of 333 above 0.3, 133 without a recorded value, 400 filled steps; target: 133 of 333 above 0.3, 133 without a recorded value, 400 filled steps
  the same with both, stride=10, rows move                                                 returns 0.199717 bits
      warns: 40 of the 99 kept rows of the signal `source` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 40 kept rows hold no recorded value.
      warns: 40 of the 99 kept rows of the signal `target` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 40 kept rows hold no recorded value.
      logs: 120 values of the kept rows of the signal `source` are no recorded sample. interpolation_method='linear' reads them between samples. 160 values of the kept rows of the signal `target` are no recorded sample
      a count over the rows: source: 40 of 99 above 0.3, 40 without a recorded value, 120 filled steps; target: 40 of 99 above 0.3, 40 without a recorded value, 160 filled steps
  the same with both, stride=10, rows stay                                                 returns 0.202217 bits
      warns: 40 of the 100 kept rows of the signal `source` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 40 kept rows hold no recorded value.
      warns: 40 of the 100 kept rows of the signal `target` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 40 kept rows hold no recorded value.
      logs: 120 values of the kept rows of the signal `source` are no recorded sample. interpolation_method='linear' reads them between samples. 160 values of the kept rows of the signal `target` are no recorded sample
      a count over the rows: source: 40 of 100 above 0.3, 40 without a recorded value, 120 filled steps; target: 40 of 100 above 0.3, 40 without a recorded value, 160 filled steps
  active_information_storage(x, history_window=9)                                          returns 0.496697 bits
      warns: 403 of the 991 kept rows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 391 kept rows hold no recorded value.
      logs: 400 values of the kept rows of the signal `x` are no recorded sample
      a count over the rows: x: 403 of 991 above 0.3, 391 without a recorded value, 400 filled steps
  mi(x, y, window_size=5), windows stay                                                    returns 0.620186 bits
      warns: 80 of the 200 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value.
      warns: 80 of the 200 kept windows of the signal `y` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value.
      logs: 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept windows of the signal `y` are no recorded sample
      a count over the rows: x: 80 of 200 above 0.3, 80 without a recorded value, 400 filled steps; y: 80 of 200 above 0.3, 80 without a recorded value, 400 filled steps
  the same warning (R200)
  mi(x, pairwise=True, window_size=5), three channels                                      returns 0.129417 0.758282 0.239851 bits
      warns: 80 of the 199 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 80 kept windows hold no recorded value.
      logs: 400 values of the kept windows of the signal `x` are no recorded sample
      the call raises it 1 time
  mi(x, y, window_size=[5, 20], equalize_rows=True)                                        returns 0.214022 0.537851 bits
      warns: 20 of the 49 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 20 kept windows hold no recorded value.
      warns: 20 of the 49 kept windows of the signal `y` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 20 kept windows hold no recorded value.
      logs: 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept windows of the signal `y` are no recorded sample
      a count over the rows: x in the first 49 windows of 5: 0 of 49 above 0.3, 0 without a recorded value, 0 filled steps
  mi(x, y, window_size=20)                                                                 returns 0.537851 bits
      warns: 20 of the 49 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 20 kept windows hold no recorded value.
      warns: 20 of the 49 kept windows of the signal `y` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 20 kept windows hold no recorded value.
      logs: 400 values of the kept windows of the signal `x` are no recorded sample. interpolation_method='linear' reads them between samples. 400 values of the kept windows of the signal `y` are no recorded sample
      a count over the rows: x: 20 of 49 above 0.3, 20 without a recorded value, 400 filled steps
  the warning about labels off their clock (R200)
  the signals: 1000 labels at random times from 0 to 1000 and 1000 samples
  mi(labels, y, window_size=5)                                                             returns 0.000000 bits
      warns: 158 of the 883 labels of the kept windows
      the call raises it 1 time
  mi(labels, y, window_size=20)                                                            returns 0.000000 bits
      warns: 208 of the 862 labels of the kept windows
      the call raises it 1 time
  mi(labels, y, window_size=[5, 20], equalize_rows=True)                                   returns 0.078539 0.000000 bits
      warns: 44 of the 237 labels of the kept windows
      the call raises it 2 times

PART 7. The rows that share samples with a held-out row under a random split (R176)
  the signals: 20000 samples for the steps of 200 and 50 and 2000 for the others, or trains of 4000 spikes
  from the time 0 to the time 2000
  window_size=1, step_size=200, windows move                                               returns 0.000030 bits
      a row reaches 1.005 steps: 0 rows before it and 0 after it
  window_size=1, step_size=50, windows move                                                returns 0.000000 bits
      warns: A held-out row therefore shares samples with the row before it
      a row reaches 1.02 steps: 1 rows before it and 0 after it
  window_size=1, step_size=1, windows stay                                                 returns 0.000000 bits
      a row reaches 1 steps: 0 rows before it and 0 after it
  spikes, window_size=1.005, step_size=1, windows stay                                     returns 0.000017 bits
      a row reaches 1.005 steps: 0 rows before it and 0 after it
  spikes, window_size=1.02, step_size=1, windows stay                                      returns 0.000000 bits
      warns: A held-out row therefore shares samples with up to 2 rows around it
      a row reaches 1.02 steps: 1 rows before it and 1 after it
  window_size=5, step_size=5, windows move                                                 returns 0.000000 bits
      warns: A held-out row therefore shares samples with the row before it
      a row reaches 2 steps: 1 rows before it and 0 after it

PART 8. The rows of a pair of channels over time (R201)
  the signals: 400 samples of two channels. The pair is (0, 1).
  transfer_entropy, a pair of channels, stride=1, rows stay                                returns 0.008196 bits
      logs: TE(source→target): 397 rows with every offset
      logs: Data check: 397 rows reach
  transfer_entropy, the two channels as two signals, stride=1, rows stay                   returns 0.008196 bits
      logs: TE(source→target): 397 rows with every offset
      logs: Data check: 397 rows reach
  transfer_entropy, a pair of channels, stride=3, rows move                                returns 0.019683 bits
      warns: Only 132 rows reach the estimator
      logs: TE(source→target): 132 rows with every offset
      logs: Data check: 132 rows reach
  transfer_entropy, the two channels as two signals, stride=3, rows move                   returns 0.019683 bits
      warns: Only 132 rows reach the estimator
      logs: TE(source→target): 132 rows with every offset
      logs: Data check: 132 rows reach
  transfer_entropy, a pair of channels, stride=3, rows stay                                returns 0.021976 bits
      warns: Only 133 rows reach the estimator
      logs: TE(source→target): 133 rows with every offset
      logs: Data check: 133 rows reach
  transfer_entropy, the two channels as two signals, stride=3, rows stay                   returns 0.021976 bits
      warns: Only 133 rows reach the estimator
      logs: TE(source→target): 133 rows with every offset
      logs: Data check: 133 rows reach

PART 9. The lines about training rows that move (R202)
  the signals: 600 samples in windows of 5. Windows that start one sample apart have no offset but 0.
  mi, step_size=5, estimator 'ksg'                                                         returns 0.089915 bits
  mi, step_size=1, estimator 'ksg'                                                         returns 0.069942 bits
  mi, step_size=5, estimator 'gaussian'                                                    returns 0.153146 bits
  mi, step_size=1, estimator 'gaussian'                                                    returns 0.024616 bits
  mi, step_size=5, estimator 'infonce'                                                     returns 0.000341 bits
      logs: The windows of the training rows move at each epoch
  mi, step_size=1, estimator 'infonce'                                                     returns 0.000000 bits
      logs: No time inside one step of 1 but 0 is a whole number
  mi, step_size=1, estimator 'gaussian', use_random_window_offset=True by name             returns 0.024616 bits
      warns: Training(use_random_window_offset=True) has no effect here
  mi, step_size=1, estimator 'infonce', use_random_window_offset=True by name              returns 0.000000 bits
      warns: Training(use_random_window_offset=True) has no effect here
  mi, step_size=5, a grid over the estimators 'gaussian' and 'infonce'                     returns 0.153146 0.000341 bits
      logs: The windows of the training rows move at each epoch

113 calls, 2 stop with an error
"""
import builtins
import logging
import re
import warnings
from collections import OrderedDict
from dataclasses import replace

import numpy as np

import neural_mi as nmi
from neural_mi.analysis import permutation
from neural_mi.data.plan import RowPlan, resolve_stream

GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=1)
KSG = dict(estimator=nmi.Estimator('ksg', exclusion_window=0), show_progress=False, seed=1)
NETWORK = dict(model=nmi.Model(hidden_dim=8, n_layers=1, embedding_dim=2), show_progress=False, seed=1, device='cpu')
MOVES, STAYS = nmi.Training(max_epochs=1), nmi.Training(max_epochs=1, use_random_window_offset=False)
# 600 samples with one pause from the time 299 to the time 700. The grid of this recording has 1000 steps.
PAUSE = np.concatenate([np.arange(300.0), np.arange(700.0, 1000.0)])
LINEAR = dict(interpolation_method='linear', gap_factor=401.5)
TOTALS = {'calls': 0, 'stops': 0}


def print(line: str = '') -> None:  # noqa: A001
    """Print a line without the spaces that a cut text leaves at its end."""
    builtins.print(line.rstrip())


def values(n: int, channels: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n, channels))


def run(label: str, call, about: str = None):
    """Run ``call``, print its estimates or the error that stops it and return its messages. ``about`` is a pattern. The
    part of each message that it matches is printed."""
    logger, lines = logging.getLogger('neural_mi'), []
    handler, level = logging.Handler(), logger.level
    handler.emit = lambda record: lines.append(' '.join(record.getMessage().split()))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    stopped = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                outcome = "returns " + ' '.join(f"{v:.6f}" for v in call().dataframe['estimate_mean']) + " bits"
            except Exception as error:  # the probe prints every outcome
                outcome, stopped = type(error).__name__, [' '.join(str(error).split())]
                TOTALS['stops'] += 1
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    TOTALS['calls'] += 1
    print(f"  {label:88s} {outcome}")
    warned = [' '.join(str(w.message).split()) for w in caught]
    for kind, texts in (('stops', stopped), ('warns', warned), ('logs', lines)):
        for text in texts:
            found = re.search(about, text) if about else None
            if found and 'was raised' not in text:
                print(f"      {kind}: {found[0]}")
    return stopped + warned + lines


# ---------------------------------------------------------------------------------------------------------------
# Part 1. The block of a block shuffle
# ---------------------------------------------------------------------------------------------------------------

def part_1() -> None:
    print("PART 1. The number of the rows (or samples) of X in one block of a block shuffle (R103)")
    print("  the signals: 300 samples of two channels. Pairs are the pair (0, 1).")
    x, y, w = values(300, 2, 3), values(300, 2, 4), values(300, 1, 5)
    orders, reorder = [], permutation._reorder_rows
    permutation._reorder_rows = lambda data, order: (orders.append(order), reorder(data, order))[1]
    test = dict(permutation=nmi.Permutation(n_permutations=1, shuffle_method='block'))
    seen = {'calls': 0, 'blocks of another length': 0}

    def block(label, call, covers, apart, unit='rows'):
        """``covers`` is the span of a row and ``apart`` the distance of two rows of X, in samples. ``unit`` is what the
        trial moves."""
        orders.clear()
        run(label, call)
        [order] = orders
        # The rows of a block stay next to each other. Only the block with the last row can be shorter.
        runs = np.split(order, np.flatnonzero(np.diff(order) != 1) + 1)
        length = min(len(part) for part in runs if part[-1] != len(order) - 1)
        inside = int(np.ceil(covers / apart))
        seen['calls'] += 1
        seen['blocks of another length'] += length != inside
        print(f"      the trial moves {len(order)} {unit} that lie {apart} apart in blocks of {length} | "
              f"{inside} {unit} start inside the {covers} samples of one row")

    try:
        for pairs in (False, True):
            signals = dict(source=x, target=y, pairwise=[(0, 1)]) if pairs else dict(source=x[:, [0]], target=y[:, [1]])
            for history in ((9,) if pairs else (3, 9)):
                for stride, training in ((1, MOVES), (3, MOVES), (3, STAYS), (10, MOVES), (10, STAYS)):
                    block(f"transfer_entropy, {'pairs' if pairs else 'two signals'}, history_window={history}, "
                          f"stride={stride}, rows {'move' if training is MOVES and stride > 1 else 'stay'}",
                          lambda: nmi.transfer_entropy(**signals, history_window=history, stride=stride,
                                                       training=training, **test, **GAUSSIAN),
                          covers=history + 1, apart=stride if training is STAYS else 1)
        block("conditional_transfer_entropy, pairs, history_window=9, stride=10, rows stay",
              lambda: nmi.conditional_transfer_entropy(source=x, target=y, given=w, pairwise=[(0, 1)], stride=10,
                                                       history_window=9, training=STAYS, **test, **GAUSSIAN), 10, 10)
        block("active_information_storage, history_window=9, stride=3, rows stay",
              lambda: nmi.active_information_storage(x[:, [0]], history_window=9, stride=3, training=STAYS, **test,
                                                     **GAUSSIAN), 10, 3)
        for training in (MOVES, STAYS):
            block(f"mi, window_size=9, step_size=3, rows {'move' if training is MOVES else 'stay'}",
                  lambda: nmi.mi(x[:, [0]], y[:, [1]], window_size=9, step_size=3, training=training, **test,
                                 **GAUSSIAN), 9, *((1, 'samples') if training is MOVES else (3,)))
    finally:
        permutation._reorder_rows = reorder
    print(f"  {seen['calls']} calls, {seen['blocks of another length']} with blocks of another length")
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 2. The unit of a circular shift
# ---------------------------------------------------------------------------------------------------------------

def part_2() -> None:
    print("PART 2. The line and the refusal about a circular shift (R156, R197)")
    print("  the signals: 600 samples. The refusals read 12 samples.")
    x, y, w = values(600, 2, 6), values(600, 2, 7), values(600, 1, 8)
    short = values(12, 2, 9)
    moved, roll = [], permutation._roll_rows
    permutation._roll_rows = lambda data, offset: (moved.append(len(data)), roll(data, offset))[1]
    about = r"Permutation\(min_shift_fraction=[\d.]+\) (shifts the .*|leaves no .* range\.)"

    def shift(label, function, share=0.1, **settings):
        moved.clear()
        run(label, lambda: function(permutation=nmi.Permutation(n_permutations=1, min_shift_fraction=share), **settings,
                                    **GAUSSIAN), about)
        if moved:
            print(f"      the trial moves an array of {moved[0]}")

    one = dict(source=x[:, [0]], target=y[:, [0]], history_window=3)
    try:
        shift("transfer_entropy, history_window=3", nmi.transfer_entropy, **one)
        shift("transfer_entropy, pairs", nmi.transfer_entropy, source=x, target=y, history_window=3, pairwise=[(0, 1)])
        shift("transfer_entropy, stride=3, rows move", nmi.transfer_entropy, stride=3, training=MOVES, **one)
        shift("transfer_entropy, stride=3, rows stay", nmi.transfer_entropy, stride=3, training=STAYS, **one)
        shift("conditional_transfer_entropy", nmi.conditional_transfer_entropy, given=w, **one)
        shift("active_information_storage", lambda **k: nmi.active_information_storage(x[:, [0]], **k),
              history_window=3)
        shift("active_information_storage of 12 samples, min_shift_fraction=0.45",
              lambda **k: nmi.active_information_storage(short[:, [0]], **k), share=0.45, history_window=3)
        shift("mi of rows", lambda **k: nmi.mi(x, y, **k))
        shift("mi, window_size=5, windows move", lambda **k: nmi.mi(x[:, [0]], y[:, [0]], **k), window_size=5)
        shift("mi, window_size=5, windows stay", lambda **k: nmi.mi(x[:, [0]], y[:, [0]], **k), window_size=5,
              training=STAYS)
        shift("mi, window_size=5, step_size=1", lambda **k: nmi.mi(x[:, [0]], y[:, [0]], **k), window_size=5,
              step_size=1)
        shift("mi of 120 rows of 5 samples",
              lambda **k: nmi.mi(x[:, 0].reshape(120, 1, 5), y[:, 0].reshape(120, 1, 5), **k))
        shift("mi of 11 rows, min_shift_fraction=0.499", lambda **k: nmi.mi(short[:11, [0]], short[:11, [1]], **k),
              share=0.499)
    finally:
        permutation._roll_rows = roll
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 3. The samples and the spikes that no window reads
# ---------------------------------------------------------------------------------------------------------------

def train(end: float, seed: int) -> np.ndarray:
    """300 spikes with one at the time 0 and one at the time ``end``."""
    return np.concatenate([[0.0], np.sort(np.random.default_rng(seed).uniform(0.01, end - 0.01, 298)), [end]])


def not_read(times, lags, window: float, step: float, moves: bool) -> list:
    """How many samples of each signal from the end of the shortest signal on no window of a call reads. ``times``
    are the times of the samples of each signal and ``lags`` how much later its windows start. Every sample has a
    channel of its own with the value 1 at this sample, so the channels of the windows give the samples that the call
    reads. A call that trains a network reads its windows at every offset (``moves``)."""
    streams = OrderedDict((name, replace(resolve_stream(np.eye(len(at)), at, 'continuous', {
        'window_size': window, 'step_size': step}), lag=lag)) for name, at, lag in zip('xy', times, lags))
    rows = RowPlan(streams, shift=moves).rows()
    moved = [] if rows['shifter'] is None else rows['shifter'].offsets[1:]
    shots = [rows['windows']] + [rows['shifter'].windows_at(offset) for offset in moved]
    end, out = min(at[-1] + (at[1] - at[0]) for at in times), []
    for name, at in zip('xy', times):
        read = np.max([np.abs(shot[name].numpy()).max(axis=(0, 2)) for shot in shots], axis=0) > 0
        out.append(int((~read & (at >= end - 0.5 * (at[1] - at[0]))).sum()))
    return out


def part_3() -> None:
    print("PART 3. The samples and the spikes that no window reads (R158, R198, R199)")
    print("  the signals: trains of 300 spikes with one at the time 0 and one at their end, and recordings with ten")
    print("  samples for each unit of time. Silent windows are kept.")
    about = r"(The signals cover .*|\d+ of the \d+ spikes of `\w+` lies? at .*|nmi\.Spikes\(duration.*)"
    built = re.compile(r"Data check: (\d+) windows reach")

    def lost(label, ends, kinds, lag=0.0, window=1.0, step=None, training=STAYS, settings=KSG, pairs=False):
        """Run mi() on two signals that end at ``ends`` and count the samples from the end of the shorter one on that no
        window reads. ``kinds`` says for each signal whether it is a train or a recording."""
        step, signals, times, half = step or window, [], [], []
        for seed, (end, kind) in enumerate(zip(ends, kinds)):
            is_train = kind == 'train'
            at = train(end, 10 + seed) if is_train else np.arange(10 * end) / 10
            times.append(at)
            half.append(0.0 if is_train else 0.05)
            signals.append(nmi.Spikes([at], drop_empty_windows=False) if is_train
                           else nmi.Continuous(values(len(at), 1, seed), timestamps=at))
        given = (nmi.Spikes(times, drop_empty_windows=False),) if pairs else tuple(signals)
        texts = run(label, lambda: nmi.mi(*given, window_size=window, step_size=step, training=training,
                                          **({'lag': lag} if lag else {}), **({'pairwise': True} if pairs else {}),
                                          **settings), about)
        [n] = {int(m[1]) for m in map(built.search, texts) if m}
        # The windows of X start at 0 or, with a negative lag, at -lag. Those of Y start the lag later. A network reads
        # them at every offset inside one step: at the multiples of a tenth for a recording, at any time for trains.
        starts = max(0.0, -lag) + step * np.arange(n)
        offsets = np.zeros(1)
        if training is MOVES and settings is NETWORK:
            offsets = (np.arange(0.0, step - 1e-9, 0.1) if 'recording' in kinds
                       else np.append(np.arange(0.0, step, 0.01), step * (1 - 1e-9)))
        end, counts = min(ends), {}
        for name, at, own, h, shift in zip('xx' if pairs else 'xy', times, ends, half, (0.0, lag)):
            at = at[at >= end - h]
            begins = np.add.outer(starts + shift, offsets).ravel()
            read = ((at[:, None] >= begins - h) & (at[:, None] < begins + window - h)).any(axis=1)
            name += ', at its end' if own == end else ''
            counts[name] = counts.get(name, 0) + int((~read).sum())
        lost_ones = ' and '.join(f"{n} ({name})" for name, n in counts.items())
        print(f"      no window reads from the time {end:g} on: {lost_ones}")

    lost("pairs of one record of two trains to 100", (100, 100), ('train', 'train'), pairs=True)
    lost("trains to 100 and 100", (100, 100), ('train', 'train'))
    lost("trains to 100 and 100, lag=1", (100, 100), ('train', 'train'), lag=1.0)
    lost("trains to 100 and 90", (100, 90), ('train', 'train'))
    lost("trains to 100 and 90, lag=-1", (100, 90), ('train', 'train'), lag=-1.0)
    lost("trains to 100 and 90, lag=-1, windows move, a network", (100, 90), ('train', 'train'), lag=-1.0,
         training=MOVES, settings=NETWORK)
    lost("recordings to 100 and 90", (100, 90), ('recording', 'recording'), settings=GAUSSIAN)
    lost("recordings to 100 and 90, lag=-1", (100, 90), ('recording', 'recording'), lag=-1.0, settings=GAUSSIAN)
    lost("recordings to 100 and 90, lag=-1, windows move, no network", (100, 90), ('recording', 'recording'), lag=-1.0,
         training=MOVES, settings=GAUSSIAN)
    lost("recordings to 100 and 90, lag=-1, windows move, a network", (100, 90), ('recording', 'recording'), lag=-1.0,
         training=MOVES, settings=NETWORK)
    lost("recordings to 100 and 90, lag=-10", (100, 90), ('recording', 'recording'), lag=-10.0, settings=GAUSSIAN)
    lost("recordings to 90 and 100, lag=3, windows of 0.2 that lie 0.5 apart", (90, 100), ('recording', 'recording'),
         lag=3.0, window=0.2, step=0.5, settings=GAUSSIAN)
    lost("a train to 100 beside a recording to 100", (100, 100), ('train', 'recording'))
    at_x, at_y = np.sort(np.append(train(100, 10), 90.0)), train(100, 11)
    ends_at_90 = [nmi.Spikes([at], duration=90, drop_empty_windows=False) for at in (at_x, at_y)]
    run("trains to 100 and 100 with duration=90, one more spike of x at 90",
        lambda: nmi.mi(*ends_at_90, window_size=1, training=STAYS, **KSG), about)
    print(f"      spikes at the time 90: {int((at_x == 90).sum())} of x and {int((at_y == 90).sum())} of y | after it: "
          f"{int((at_x > 90).sum())} of x and {int((at_y > 90).sum())} of y")

    def beside(label, times, lag, window, step, training, settings, clock=True):
        """Run mi() on two recordings with the sample times ``times`` and count the last samples that no window reads.
        Without a ``clock`` the call gets plain arrays."""
        signals = [values(len(at), 1, seed) for seed, at in enumerate(times)]
        if clock:
            signals = [nmi.Continuous(data, timestamps=at) for data, at in zip(signals, times)]
        run(label, lambda: nmi.mi(*signals, window_size=window, step_size=step, training=training, lag=lag, **settings),
            about if clock else r"The call reads them on one clock from their first samples[^.]*")
        n_x, n_y = not_read(times, (0.0, lag), window, step, training is MOVES and settings is NETWORK)
        print(f"      no window reads, from the end of the shorter signal on: {n_x} (x) and {n_y} (y)")

    two = (np.arange(300) * 0.2, np.arange(180) * 0.3)
    for lag in (0.0, -2.4, -3.7, 3.0):
        beside(f"periods of 0.2 and 0.3, to 60 and 54, window_size=1.2, lag={lag:g}, a network", two, lag, 1.2, 1.2,
               MOVES, NETWORK)
    beside("periods of 0.25 and 0.4, windows of 0.8 that lie 4 apart, lag=-3.7",
           (np.arange(240) * 0.25, np.arange(135) * 0.4), -3.7, 0.8, 4.0, STAYS, GAUSSIAN)
    for lag in (0, -10, -50, -100):
        beside(f"arrays of 1000 and 900 samples, window_size=10, lag={lag}", (np.arange(1000.0), np.arange(900.0)), lag,
               10, 10, STAYS, GAUSSIAN, clock=False)
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 4. The line of the lag
# ---------------------------------------------------------------------------------------------------------------

def part_4() -> None:
    print("PART 4. The signals that the line of the lag names (R159)")
    print("  the signals: 400 samples. The lag moves the second channel of a pair and the third signal.")
    x, y, w = values(400, 2, 20), values(400, 2, 21), values(400, 1, 22)
    about = r"At lag=.* pairs with .*? \+ \d+( of [^.]*)?\."
    windows = dict(window_size=5, lag=5, **GAUSSIAN)
    run("mi(x, y)", lambda: nmi.mi(x, y, **windows), about)
    run("mi(x, pairwise=True)", lambda: nmi.mi(x, pairwise=True, **windows), about)
    run("conditional_mi(x, y, given=w)", lambda: nmi.conditional_mi(x, y, given=w, **windows), about)
    run("conditional_mi(x, y, given=w, pairwise=[(0, 1)])",
        lambda: nmi.conditional_mi(x, y, given=w, pairwise=[(0, 1)], **windows), about)
    run("conditional_mi(x, given=w, pairwise=True)",
        lambda: nmi.conditional_mi(x, given=w, pairwise=True, **windows), about)
    run("conditional_transfer_entropy(x, given=w, pairwise=[(0, 1)])",
        lambda: nmi.conditional_transfer_entropy(x, given=w, pairwise=[(0, 1)], history_window=2, lag=2, **GAUSSIAN),
        about)
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 5. The number of windows that the message gives for its setting
# ---------------------------------------------------------------------------------------------------------------

def part_5() -> None:
    print("PART 5. The windows that the setting of the message keeps (R160)")
    print("  the signals: a recording with a pause, 600 samples on a grid of 1000 steps, and a train of 8000 spikes")
    data = values(600, 2, 30)
    spikes = nmi.Spikes([np.sort(np.random.default_rng(31).uniform(0, 1000, 8000))], max_spikes_per_window=5)
    about = r"x=nmi\.Continuous\(data, interpolation_method='linear', gap_factor=([\d.]+)\) keeps (\d+) of the \d+ \w+"
    reached = re.compile(r"Data check: (\d+) (?:windows|rows) reach")

    def setting(label, call):
        texts = run(label, lambda: call(nmi.Continuous(data, timestamps=PAUSE)), about)
        [(gap, kept)] = {found.groups() for found in (re.search(about, text) for text in texts) if found}
        filled = nmi.Continuous(data, timestamps=PAUSE, interpolation_method='linear', gap_factor=float(gap))
        [n] = {int(m[1]) for m in map(reached.search, run("  the call with this setting", lambda: call(filled))) if m}
        print(f"      it keeps {n}{'' if n == int(kept) else ' | ANOTHER NUMBER'}")

    for settings in (dict(step_size=1), dict(step_size=1, lag=3), dict(step_size=3)):
        for training in (MOVES, STAYS):
            setting(f"mi(x, pairwise=True, window_size=5, {', '.join(f'{k}={v}' for k, v in settings.items())}), "
                    f"windows {'move' if training is MOVES else 'stay'}",
                    lambda x: nmi.mi(x, pairwise=True, window_size=5, training=training, **settings, **GAUSSIAN))
    setting("conditional_mi(x, given=spikes, pairwise=True, window_size=5, step_size=1), windows move",
            lambda x: nmi.conditional_mi(x, given=spikes, pairwise=True, window_size=5, step_size=1, training=MOVES,
                                         **KSG))
    setting("transfer_entropy(x, pairwise=[(0, 1)], history_window=3)",
            lambda x: nmi.transfer_entropy(x, pairwise=[(0, 1)], history_window=3, **GAUSSIAN))
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 6. The warning about filled values
# ---------------------------------------------------------------------------------------------------------------

def part_6() -> None:
    print("PART 6. The warning about filled values and the line of the log (R161, R200)")
    print("  the signals: recordings with a pause, 600 samples on a grid of 1000 steps. 'linear' fills the pause.")
    about = (r"(\d+ of the \d+ kept \w+ of the signal `\w+` have more than .*? periods\. \d+ kept \w+ hold no recorded "
             r"value\.|\d+ values of the kept .* are no recorded sample\b)")

    def filled(label, call, reads, rows):
        """``reads`` gives the steps that a row reads of each signal, from the last step of the row on, and ``rows`` the
        last steps of the kept rows that do not move."""
        run(label, call, about)
        pause = np.zeros(1000, dtype=bool)
        pause[300:700] = True
        counts = []
        for name, steps in reads.items():
            read = rows[:, None] + np.asarray(steps)
            share = pause[read].mean(axis=1)
            counts.append(f"{name}: {int((share > 0.3).sum())} of {len(rows)} above 0.3, {int((share == 1).sum())} "
                          f"without a recorded value, {int(pause[np.unique(read)].sum())} filled steps")
        print(f"      a count over the rows: {'; '.join(counts)}")

    def recording(seed, channels=1, **settings):
        return nmi.Continuous(values(600, channels, seed), timestamps=PAUSE, **settings)

    source, target = recording(40, **LINEAR), recording(41, **LINEAR)
    of_two = {'source': range(-3, 0), 'target': range(-3, 1)}
    filled("transfer_entropy(x, pairwise=[(0, 1)], history_window=3)",
           lambda: nmi.transfer_entropy(recording(42, 2, **LINEAR), pairwise=[(0, 1)], history_window=3, **GAUSSIAN),
           {'x': range(-3, 1)}, np.arange(3, 1000))
    filled("transfer_entropy(source, target, history_window=3)",
           lambda: nmi.transfer_entropy(source=source, target=target, history_window=3, **GAUSSIAN), of_two,
           np.arange(3, 1000))
    kept = np.array([t for t in range(3, 1000) if not any(300 <= t - k < 700 for k in range(4))])
    filled("the same, the target without an interpolation",
           lambda: nmi.transfer_entropy(source=source, target=recording(41), history_window=3, **GAUSSIAN), of_two,
           kept)
    for stride, training, rows in ((3, MOVES, np.arange(3, 999, 3)), (3, STAYS, np.arange(3, 1000, 3)),
                                   (10, MOVES, np.arange(3, 993, 10)), (10, STAYS, np.arange(3, 1000, 10))):
        filled(f"the same with both, stride={stride}, rows {'move' if training is MOVES else 'stay'}",
               lambda: nmi.transfer_entropy(source=source, target=target, history_window=3, stride=stride,
                                            training=training, **GAUSSIAN), of_two, rows)
    filled("active_information_storage(x, history_window=9)",
           lambda: nmi.active_information_storage(source, history_window=9, **GAUSSIAN), {'x': range(-9, 1)},
           np.arange(9, 1000))
    filled("mi(x, y, window_size=5), windows stay",
           lambda: nmi.mi(source, target, window_size=5, training=STAYS, **GAUSSIAN),
           {'x': range(-4, 1), 'y': range(-4, 1)}, np.arange(4, 1000, 5))

    def raised(label, call, about):
        """Print the warnings and how often the call raises the first of them."""
        texts = run(label, call, about)
        times = [re.search(r"was raised (\d+) times", text) for text in texts if re.match(r"'\d+ of the \d+ ", text)]
        n = max([int(m[1]) for m in times] or [1])
        print(f"      the call raises it {n} time{'s' if n > 1 else ''}")

    print("  the same warning (R200)")
    raised("mi(x, pairwise=True, window_size=5), three channels",
           lambda: nmi.mi(recording(43, 3, **LINEAR), pairwise=True, window_size=5, **GAUSSIAN), about)
    filled("mi(x, y, window_size=[5, 20], equalize_rows=True)",
           lambda: nmi.mi(source, target, window_size=[5, 20], equalize_rows=True, **KSG),
           {'x in the first 49 windows of 5': range(-4, 1)}, np.arange(4, 245, 5))
    filled("mi(x, y, window_size=20)", lambda: nmi.mi(source, target, window_size=20, **KSG),
           {'x': range(-19, 1)}, np.arange(19, 980, 20))
    print("  the warning about labels off their clock (R200)")
    print("  the signals: 1000 labels at random times from 0 to 1000 and 1000 samples")
    rng = np.random.default_rng(44)
    labels = nmi.Categorical(rng.integers(0, 3, 1000), timestamps=np.sort(rng.uniform(0, 1000, 1000)))
    beside, about = nmi.Continuous(values(1000, 1, 45), sample_rate=1.0), r"\d+ of the \d+ labels of the kept windows"
    for window, settings in ((5, {}), (20, {}), ([5, 20], {'equalize_rows': True})):
        raised(f"mi(labels, y, window_size={window}{', equalize_rows=True' if settings else ''})",
               lambda: nmi.mi(labels, beside, window_size=window, **settings, **KSG), about)
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 7. The warning of a random split
# ---------------------------------------------------------------------------------------------------------------

def part_7() -> None:
    print("PART 7. The rows that share samples with a held-out row under a random split (R176)")
    print("  the signals: 20000 samples for the steps of 200 and 50 and 2000 for the others, or trains of 4000 spikes")
    print("  from the time 0 to the time 2000")
    x, y = values(20000, 1, 50), values(20000, 1, 51)
    trains = [np.sort(np.random.default_rng(seed).uniform(0, 2000, 4000)) for seed in (52, 53)]
    about = r"A held-out row therefore shares samples with (the row before it|up to \d+ rows around it)"

    def split(label, signals, window, step, training):
        run(label, lambda: nmi.mi(*signals, window_size=window, step_size=step, training=training,
                                  split=nmi.Split(split_method='random'), **NETWORK), about)
        # A row takes in the rows that start before its reach ends. A row that moves reaches one step further. It adds
        # to the rows before a held-out row.
        reach = window + (step if training is MOVES else 0)
        before, after = (max(int(np.ceil(covers / step - 0.01)) - 1, 0) for covers in (reach, window))
        print(f"      a row reaches {reach / step:g} steps: {before} rows before it and {after} after it")

    for step, training in ((200, MOVES), (50, MOVES), (1, STAYS)):
        n = 20000 if step > 1 else 2000
        split(f"window_size=1, step_size={step}, windows {'move' if training is MOVES else 'stay'}", (x[:n], y[:n]), 1,
              step, training)
    spikes = [nmi.Spikes([at], max_spikes_per_window=8) for at in trains]
    for window in (1.005, 1.02):
        split(f"spikes, window_size={window}, step_size=1, windows stay", spikes, window, 1.0, STAYS)
    split("window_size=5, step_size=5, windows move", (x[:2000], y[:2000]), 5, 5, MOVES)
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 8. The rows of the pairs of a quantity over time
# ---------------------------------------------------------------------------------------------------------------

def part_8() -> None:
    print("PART 8. The rows of a pair of channels over time (R201)")
    print("  the signals: 400 samples of two channels. The pair is (0, 1).")
    x, y = values(400, 2, 60), values(400, 2, 61)
    about = r"(TE\(.*?: \d+ rows with every offset|Only \d+ rows reach the estimator|Data check: \d+ rows reach)"
    for stride, training in ((1, MOVES), (3, MOVES), (3, STAYS)):
        settings = dict(history_window=3, stride=stride, training=training, **GAUSSIAN)
        rows = f"stride={stride}, rows {'move' if training is MOVES and stride > 1 else 'stay'}"
        run(f"transfer_entropy, a pair of channels, {rows}",
            lambda: nmi.transfer_entropy(source=x, target=y, pairwise=[(0, 1)], **settings), about)
        run(f"transfer_entropy, the two channels as two signals, {rows}",
            lambda: nmi.transfer_entropy(source=x[:, [0]], target=y[:, [1]], **settings), about)
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 9. The line about training rows that move
# ---------------------------------------------------------------------------------------------------------------

def part_9() -> None:
    print("PART 9. The lines about training rows that move (R202)")
    print("  the signals: 600 samples in windows of 5. Windows that start one sample apart have no offset but 0.")
    x, y = values(600, 1, 70), values(600, 1, 71)
    about = (r"(The windows of the training rows move at each epoch"
             r"|No time inside one step of \d+ but 0 is a whole number"
             r"|Training\(use_random_window_offset=True\) has no effect here)")
    by_name = nmi.Training(use_random_window_offset=True, max_epochs=1)
    for name, settings in (('ksg', KSG), ('gaussian', GAUSSIAN), ('infonce', dict(training=MOVES, **NETWORK))):
        for step in (5, 1):
            run(f"mi, step_size={step}, estimator {name!r}",
                lambda: nmi.mi(x, y, window_size=5, step_size=step, **settings), about)
    for name, settings in (('gaussian', GAUSSIAN), ('infonce', NETWORK)):
        run(f"mi, step_size=1, estimator {name!r}, use_random_window_offset=True by name",
            lambda: nmi.mi(x, y, window_size=5, step_size=1, training=by_name, **settings), about)
    run("mi, step_size=5, a grid over the estimators 'gaussian' and 'infonce'",
        lambda: nmi.mi(x, y, window_size=5, sweep_grid={'estimator': ['gaussian', 'infonce']}, training=MOVES,
                       **NETWORK), about)
    print()


if __name__ == '__main__':
    logging.getLogger('neural_mi').handlers.clear()
    part_1()
    part_2()
    part_3()
    part_4()
    part_5()
    part_6()
    part_7()
    part_8()
    part_9()
    print(f"{TOTALS['calls']} calls, {TOTALS['stops']} stop with an error")
