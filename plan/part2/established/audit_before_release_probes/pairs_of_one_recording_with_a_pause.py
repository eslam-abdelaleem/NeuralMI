"""Which rows do the pairs of the channels of one recording read when rows of the recording have no sample?

The entry R152 of plan/part2/7_audit_before_release.md says that transfer_entropy(x, pairwise=True) kept a row that
reads a missing sample of the recording through the second channel of a pair. This script runs the pairs of one
recording in every form of the call and beside the same channels as two signals. For each call it prints what the call
returns, the rows that each pair builds and what the call says about dropped rows. An entry of "rows of each pair" is
the pair, the number of its rows, the number of its rows with a value that is no number, and the same two numbers for
the other direction of the pair. The line "says" gives the start of the message, the numbers of rows inside a pause
that it gives, how often it names a signal with a pause, the counts of its remedies and how often it says that values
are no recorded sample. Part 7 runs a permutation test of the pairs of two signals (the entry R155). Its trials build
their rows where the other calls build them, so their rows are in "rows of each pair" as well. The step F-79 repairs
that entry. Since that step the four calls of part 7 on the pairs of two signals of transfer_entropy return the trials
of the call of the two channels (trials_of_the_pairs_of_a_quantity_over_time.py). The two outputs below are the
outputs of the step F-78. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/pairs_of_one_recording_with_a_pause.py

OUTPUT_BEFORE (commit 7b539c3, before step F-78)

PART 1. A recording of two channels with a pause, history_window=5

[ksg] transfer_entropy(x, pairwise=True)
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 51, 1, None, None)]
  says: 374 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['374'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample

[ksg] transfer_entropy(x, pairwise=True, both_directions=True)
  returns: source 0 target 1 0.0000 0.0802
  rows of each pair: [((0, 1), 51, 1, 50, 0)]
  says: 374 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['374'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample

[ksg] transfer_entropy(x, pairwise=[(1, 0)])
  returns: source 1 target 0 0.0000
  rows of each pair: [((1, 0), 51, 1, None, None)]
  says: 374 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['374'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample

[ksg] transfer_entropy(x, pairwise=True, lag=2)
  returns: source 0 target 1 0.0572
  rows of each pair: [((0, 1), 46, 0, None, None)]
  says: 377 of 423 rows were dropped (89%). The signal `x` has a pause longer  | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['48 of the 423 rows', '49 of the 423 rows'] | says 0 times that values are no recorded sample
  says: the line of the data check describes the signal `x` 2 times

[ksg] transfer_entropy(x, pairwise=True, lag=[0, 2])
  returns: source 0 target 1 0.0000; source 0 target 1 0.0572
  rows of each pair: [((0, 1), 46, 0, None, None), ((0, 1), 51, 1, None, None)]
  says: 374 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['374'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample
  says: '374 of 425 rows were dropped (88%)' was raised 2 times in this call a | inside [] of them | names a signal with a pause 0 times | the remedy keeps no count | says 0 times that values are no recorded sample
  says: the line of the data check describes the signal `x` 2 times

[ksg] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.0044
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

[ksg] transfer_entropy(source=b, target=a)
  returns: 0.0802
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

[ksg] transfer_entropy(source=a, target=b, lag=2)
  returns: 0.0572
  says: 377 of 423 rows were dropped (89%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['48 of the 423 rows', '49 of the 423 rows'] | says 0 times that values are no recorded sample

[ksg] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=True)
  returns: source 0 target 0 0.0000; source 0 target 1 0.0044; source 1 target 0 0.0802; source 1 target 1 0.0000
  rows of each pair: [((0, 0), 50, 0, None, None), ((0, 1), 50, 0, None, None), ((1, 0), 50, 0, None, None), ((1, 1), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

[gaussian] transfer_entropy(x, pairwise=True)
  returns: source 0 target 1 nan
  rows of each pair: [((0, 1), 51, 1, None, None)]
  says: 374 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['374'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample
  says: invalid value encountered in slogdet
  says: 'invalid value encountered in slogdet' was raised 6 times in this call and shown once.

[gaussian] transfer_entropy(x, pairwise=True, both_directions=True)
  returns: source 0 target 1 nan 0.0560
  rows of each pair: [((0, 1), 51, 1, 50, 0)]
  says: 374 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['374'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample
  says: invalid value encountered in slogdet
  says: 'invalid value encountered in slogdet' was raised 6 times in this call and shown once.

[gaussian] transfer_entropy(x, pairwise=[(1, 0)])
  returns: source 1 target 0 nan
  rows of each pair: [((1, 0), 51, 1, None, None)]
  says: 374 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['374'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample
  says: invalid value encountered in slogdet
  says: 'invalid value encountered in slogdet' was raised 6 times in this call and shown once.

[gaussian] transfer_entropy(x, pairwise=True, lag=2)
  returns: source 0 target 1 0.2211
  rows of each pair: [((0, 1), 46, 0, None, None)]
  says: 377 of 423 rows were dropped (89%). The signal `x` has a pause longer  | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['48 of the 423 rows', '49 of the 423 rows'] | says 0 times that values are no recorded sample
  says: the line of the data check describes the signal `x` 2 times

[gaussian] transfer_entropy(x, pairwise=True, lag=[0, 2])
  returns: source 0 target 1 nan; source 0 target 1 0.2211
  rows of each pair: [((0, 1), 46, 0, None, None), ((0, 1), 51, 1, None, None)]
  says: 374 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['374'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample
  says: invalid value encountered in slogdet
  says: '374 of 425 rows were dropped (88%)' was raised 2 times in this call a | inside [] of them | names a signal with a pause 0 times | the remedy keeps no count | says 0 times that values are no recorded sample
  says: 'invalid value encountered in slogdet' was raised 6 times in this call and shown once.
  says: the line of the data check describes the signal `x` 2 times

[gaussian] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.1965
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

[gaussian] transfer_entropy(source=b, target=a)
  returns: 0.0560
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

[gaussian] transfer_entropy(source=a, target=b, lag=2)
  returns: 0.2211
  says: 377 of 423 rows were dropped (89%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['48 of the 423 rows', '49 of the 423 rows'] | says 0 times that values are no recorded sample

[gaussian] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=True)
  returns: source 0 target 0 0.0000; source 0 target 1 0.1965; source 1 target 0 0.0560; source 1 target 1 0.0000
  rows of each pair: [((0, 0), 50, 0, None, None), ((0, 1), 50, 0, None, None), ((1, 0), 50, 0, None, None), ((1, 1), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

PART 2. The setting that the message names, and a third signal

transfer_entropy(filled, pairwise=True)
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 425, 0, None, None)]
  says: The call keeps all 425 rows. 370 values of the kept rows of the signal | inside [] of them | names a signal with a pause 0 times | the remedy keeps no count | says 1 times that values are no recorded sample

transfer_entropy(filled, pairwise=True, lag=2)
  returns: source 0 target 1 0.0113
  rows of each pair: [((0, 1), 423, 0, None, None)]
  says: the line of the data check describes the signal `x` 2 times
  says: The call keeps all 423 rows. 370 values of the kept rows of the signal | inside [] of them | names a signal with a pause 0 times | the remedy keeps no count | says 2 times that values are no recorded sample

three channels, transfer_entropy(x, pairwise=True)
  returns: source 0 target 1 0.0000; source 0 target 2 0.0000; source 1 target 2 0.0189
  rows of each pair: [((0, 1), 51, 1, None, None), ((0, 2), 51, 1, None, None), ((1, 2), 51, 1, None, None)]
  says: 374 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['374'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample

conditional_transfer_entropy(x, given=w, pairwise=True)
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 51, 1, None, None)]
  says: 374 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['374', '374'] of them | names a signal with a pause 2 times | the remedy keeps ['51 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

conditional_transfer_entropy(source=a, target=b, given=w)
  returns: 0.0087
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375', '374'] of them | names a signal with a pause 3 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows', '50 of the 425 rows'] | says 0 times that values are no recorded sample

PART 3. The other rows without a sample

a recording at half the rate of the third signal, history_window=1, pairs of one recording
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 119, 119, None, None)]
  says: 119 of 238 rows were dropped (50%). The signal `x` has one sample ever | inside [] of them | names a signal with a pause 0 times | the remedy keeps ['238 of the 238 rows'] | says 0 times that values are no recorded sample

the same channels as two signals, history_window=1
  returns: ValueError: No row of the quantity is left, because every row reads a row of the grid that has no sample of its own in the signals `source` and `target`. The signal `source` has one sample every 1. The grid steps by 0.5, the shortest time step of the signals, so only some of its rows have a sample of their own.

a recording at half the rate of the third signal, history_window=3, pairs of one recording
  returns: ValueError: No row of the quantity is left, because every row reads a row of the grid that has no sample of its own in the signal `x`. The signal `x` has one sample every 1. The grid steps by 0.5, the shortest time step of the signals, so only some of its rows have a sample of their own. When the faster signals

the same channels as two signals, history_window=3
  returns: ValueError: No row of the quantity is left, because every row reads a row of the grid that has no sample of its own in the signals `source` and `target`. The signal `source` has one sample every 1. The grid steps by 0.5, the shortest time step of the signals, so only some of its rows have a sample of their own.

a third signal that is longer than the recording, pairs of one recording
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 57, 0, None, None)]

the same channels as two signals
  returns: 0.0000

a pause of 3 periods and a pause of 61 periods, no interpolation, pairs of one recording
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 131, 2, None, None)]
  says: 66 of 197 rows were dropped (34%). The signal `x` has a pause longer t | inside ['66'] of them | names a signal with a pause 1 times | the remedy keeps ['135 of the 197 rows'] | says 0 times that values are no recorded sample

the same channels as two signals, no interpolation
  returns: 0.0920
  says: 68 of 197 rows were dropped (35%). The signal `source` has a pause lon | inside ['66', '68'] of them | names a signal with a pause 2 times | the remedy keeps ['129 of the 197 rows', '130 of the 197 rows'] | says 0 times that values are no recorded sample

a pause of 3 periods and a pause of 61 periods, 'linear' with gap_factor=3.5, pairs of one recording
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 135, 1, None, None)]
  says: 62 of 197 rows were dropped (31%). The signal `x` has a pause longer t | inside ['62'] of them | names a signal with a pause 1 times | the remedy keeps ['197 of the 197 rows'] | says 1 times that values are no recorded sample

the same channels as two signals, 'linear' with gap_factor=3.5
  returns: 0.0870
  says: 63 of 197 rows were dropped (32%). The signal `source` has a pause lon | inside ['62', '63'] of them | names a signal with a pause 2 times | the remedy keeps ['134 of the 197 rows', '135 of the 197 rows'] | says 2 times that values are no recorded sample

Preprocessing(time_transform='ar'), pairs of one recording
  returns: source 0 target 1 nan
  rows of each pair: [((0, 1), 594, 1, None, None)]
  says: invalid value encountered in slogdet
  says: 'invalid value encountered in slogdet' was raised 6 times in this call and shown once.
  says: 403 of 997 rows were dropped (40%). The signal `x` has a pause longer  | inside ['403'] of them | names a signal with a pause 1 times | the remedy keeps ['about 997 of the 997 rows'] | says 0 times that values are no recorded sample

Preprocessing(time_transform='ar'), the same channels as two signals
  returns: 0.0036
  says: 404 of 997 rows were dropped (41%). The signal `source` has a pause lo | inside ['403', '404'] of them | names a signal with a pause 2 times | the remedy keeps ['about 593 of the 997 rows', 'about 594 of the 997 rows'] | says 0 times that values are no recorded sample

Preprocessing(time_transform='ar'), pairs of one recording, lag=2
  returns: source 0 target 1 0.0023
  rows of each pair: [((0, 1), 589, 0, None, None)]
  says: the line of the data check describes the signal `x` 2 times
  says: 406 of 995 rows were dropped (41%). The signal `x` has a pause longer  | inside ['403', '404'] of them | names a signal with a pause 2 times | the remedy keeps ['about 591 of the 995 rows', 'about 592 of the 995 rows'] | says 0 times that values are no recorded sample

Preprocessing(time_transform='ar'), the same channels as two signals, lag=2
  returns: 0.0023
  says: 406 of 995 rows were dropped (41%). The signal `source` has a pause lo | inside ['403', '404'] of them | names a signal with a pause 2 times | the remedy keeps ['about 591 of the 995 rows', 'about 592 of the 995 rows'] | says 0 times that values are no recorded sample

PART 4. The other settings of the call, on a recording of 600 samples with a pause of 401 periods

the default estimator of KSG, pairs of one recording
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 595, 1, None, None)]
  says: 402 of 997 rows were dropped (40%). The signal `x` has a pause longer  | inside ['402'] of them | names a signal with a pause 1 times | the remedy keeps ['997 of the 997 rows'] | says 0 times that values are no recorded sample

the default estimator of KSG, the same channels as two signals
  returns: 0.0269
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

stride=2, pairs of one recording
  returns: source 0 target 1 0.0169
  rows of each pair: [((0, 1), 594, 1, None, None)]
  says: 201 of 498 rows were dropped (40%). The signal `x` has a pause longer  | inside ['201'] of them | names a signal with a pause 1 times | the remedy keeps ['498 of the 498 rows'] | says 0 times that values are no recorded sample

stride=2, the same channels as two signals
  returns: 0.0169
  says: 201 of 498 rows were dropped (40%). The signal `source` has a pause lo | inside ['201', '201'] of them | names a signal with a pause 2 times | the remedy keeps ['297 of the 498 rows', '297 of the 498 rows'] | says 0 times that values are no recorded sample

history_window=[2, 4], equalize_rows=True, pairs of one recording
  returns: source 0 target 1 nan; source 0 target 1 nan
  rows of each pair: [((0, 1), 593, 1, None, None), ((0, 1), 597, 1, None, None)]
  says: invalid value encountered in slogdet
  says: 'invalid value encountered in slogdet' was raised 12 times in this call and shown once.
  says: 403 of 996 rows were dropped (40%). The signal `x` has a pause longer  | inside ['403'] of them | names a signal with a pause 1 times | the remedy keeps ['996 of the 996 rows'] | says 0 times that values are no recorded sample

history_window=[2, 4], equalize_rows=True, the same channels as two signals
  returns: 0.0038; 0.0037
  says: 404 of 996 rows were dropped (41%). The signal `source` has a pause lo | inside ['403', '404'] of them | names a signal with a pause 2 times | the remedy keeps ['592 of the 996 rows', '593 of the 996 rows'] | says 0 times that values are no recorded sample

rigorous=True, pairs of one recording
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 595, 1, None, None)]
  says: invalid value encountered in slogdet
  says: Fit for {'channel_source': 0, 'channel_target': 1}: 10 of 55 rungs of the gamma ladder produced nothing and are left out of the fit (gamma 1: 1 of 1, 
  says: 'invalid value encountered in slogdet' was raised 60 times in this call and shown once.
  says: 402 of 997 rows were dropped (40%). The signal `x` has a pause longer  | inside ['402'] of them | names a signal with a pause 1 times | the remedy keeps ['997 of the 997 rows'] | says 0 times that values are no recorded sample

rigorous=True, the same channels as two signals
  returns: 0.0000
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

a network trained for 3 epochs, pairs of one recording
  returns: source 0 target 1 nan
  rows of each pair: [((0, 1), 595, 1, None, None)]
  says: The network of channel_source=0, channel_target=1, term='mi_both_pasts_target_future' failed to train. Training stopped after 3 consecutive NaN values
  says: The network of channel_source=0, channel_target=1, term='mi_target_past_target_future' failed to train. Training stopped after 3 consecutive NaN value
  says: 402 of 997 rows were dropped (40%). The signal `x` has a pause longer  | inside ['402'] of them | names a signal with a pause 1 times | the remedy keeps ['997 of the 997 rows'] | says 0 times that values are no recorded sample

a network trained for 3 epochs, the same channels as two signals
  returns: 0.0000
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

PART 5. Recordings without a row that has no sample

spike trains, pairs of one recording
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 97, 0, None, None)]

the same trains as the pairs of two signals, pairwise=[(0, 1)]
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 97, 0, None, None)]

an array without time stamps, pairs of one recording
  returns: source 0 target 1 0.0168
  rows of each pair: [((0, 1), 297, 0, None, None)]

the same columns as two signals
  returns: 0.0168

PART 6. The functions that cut windows

mi(x, pairwise=True, window_size=5)
  returns: x 0 y 1 0.0000
  says: 80 of 199 windows were dropped (40%). The signal `x` has a pause longe | inside ['80'] of them | names a signal with a pause 1 times | the remedy keeps ['199 of the 199 windows'] | says 0 times that values are no recorded sample

mi(x, pairwise=True, window_size=5, lag=5)
  returns: x 0 y 1 0.0854; x 1 y 0 0.0606
  says: the line of the data check describes the signal `x` 2 times
  says: 81 of 198 windows were dropped (41%). The signal `x` has a pause longe | inside ['80', '80'] of them | names a signal with a pause 2 times | the remedy keeps ['118 of the 198 windows', '118 of the 198 windows'] | says 0 times that values are no recorded sample

the two channels as two signals, mi(a, b, window_size=5, lag=5)
  returns: 0.0854
  says: 81 of 198 windows were dropped (41%). The signal `x` has a pause longe | inside ['80', '80'] of them | names a signal with a pause 2 times | the remedy keeps ['118 of the 198 windows', '118 of the 198 windows'] | says 0 times that values are no recorded sample

mi(filled, pairwise=True, window_size=5, lag=5)
  returns: x 0 y 1 2.0330; x 1 y 0 2.0345
  says: the line of the data check describes the signal `x` 2 times
  says: The call keeps all 198 windows. 400 values of the kept windows of the  | inside [] of them | names a signal with a pause 0 times | the remedy keeps no count | says 2 times that values are no recorded sample

conditional_mi(x, given=w, pairwise=True, window_size=5)
  returns: x 0 y 1 0.0137
  says: 80 of 199 windows were dropped (40%). The signal `x` has a pause longe | inside ['80', '80'] of them | names a signal with a pause 2 times | the remedy keeps ['119 of the 199 windows', '119 of the 199 windows'] | says 0 times that values are no recorded sample

PART 7. A permutation test of four trials on the recording of 600 samples with a pause of 401 periods

[ksg, circular] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=[(0, 1)])
  returns: source 0 target 1 0.0311 | p_value 0.2000 | the values of the trials [0.0008, 0.0008, 0.0008, 0.0008]
  rows of each pair: [((0, 1), 594, 0, None, None), ((0, 1), 594, 121, None, None), ((0, 1), 594, 245, None, None), ((0, 1), 594, 399, None, None)]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[ksg, circular] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.0311 | p_value 0.2000 | the values of the trials [0.0, 0.0065, 0.0, 0.0136]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[ksg, block] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=[(0, 1)])
  returns: source 0 target 1 0.0311 | p_value 0.2000 | the values of the trials [0.0008, 0.0008, 0.0008, 0.0008]
  rows of each pair: [((0, 1), 594, 0, None, None), ((0, 1), 594, 287, None, None), ((0, 1), 594, 303, None, None), ((0, 1), 594, 305, None, None), ((0, 1), 594, 331, None, None)]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[ksg, block] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.0311 | p_value 0.2000 | the values of the trials [0.0136, 0.0, 0.0, 0.0268]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[gaussian, circular] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=[(0, 1)])
  returns: source 0 target 1 0.0035 | p_value nan | the values of the trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0, None, None), ((0, 1), 594, 121, None, None), ((0, 1), 594, 245, None, None), ((0, 1), 594, 399, None, None)]
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[gaussian, circular] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.0035 | p_value 0.4000 | the values of the trials [0.0019, 0.0031, 0.0051, 0.0029]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[gaussian, block] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=[(0, 1)])
  returns: source 0 target 1 0.0035 | p_value nan | the values of the trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0, None, None), ((0, 1), 594, 287, None, None), ((0, 1), 594, 303, None, None), ((0, 1), 594, 305, None, None), ((0, 1), 594, 331, None, None)]
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[gaussian, block] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.0035 | p_value 0.6000 | the values of the trials [0.0082, 0.0006, 0.011, 0.002]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[gaussian, circular] the pairs of two signals, mi(x, x, pairwise=[(0, 1)], window_size=5)
  returns: x 0 y 1 0.2332 | p_value 0.2000 | the values of the trials [0.1774, 0.175, 0.1501, 0.2239]
  says: 80 of 199 windows were dropped (40%). The signal `x` has a pause longe | inside ['80', '80'] of them | names a signal with a pause 2 times | the remedy keeps ['119 of the 199 windows', '119 of the 199 windows'] | says 0 times that values are no recorded sample

[gaussian, circular] the two channels as two signals, mi(a, b, window_size=5)
  returns: 0.2332 | p_value 0.2000 | the values of the trials [0.1774, 0.175, 0.1501, 0.2239]
  says: 80 of 199 windows were dropped (40%). The signal `x` has a pause longe | inside ['80', '80'] of them | names a signal with a pause 2 times | the remedy keeps ['119 of the 199 windows', '119 of the 199 windows'] | says 0 times that values are no recorded sample

OUTPUT_AFTER (step F-78)

PART 1. A recording of two channels with a pause, history_window=5

[ksg] transfer_entropy(x, pairwise=True)
  returns: source 0 target 1 0.0044
  rows of each pair: [((0, 1), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['375'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample

[ksg] transfer_entropy(x, pairwise=True, both_directions=True)
  returns: source 0 target 1 0.0044 0.0802
  rows of each pair: [((0, 1), 50, 0, 50, 0)]
  says: 375 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['375'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample

[ksg] transfer_entropy(x, pairwise=[(1, 0)])
  returns: source 1 target 0 0.0802
  rows of each pair: [((1, 0), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['375'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample

[ksg] transfer_entropy(x, pairwise=True, lag=2)
  returns: source 0 target 1 0.0572
  rows of each pair: [((0, 1), 46, 0, None, None)]
  says: 377 of 423 rows were dropped (89%). The signal `x` has a pause longer  | inside ['377'] of them | names a signal with a pause 1 times | the remedy keeps ['423 of the 423 rows'] | says 0 times that values are no recorded sample
  says: the line of the data check describes the signal `x` 2 times

[ksg] transfer_entropy(x, pairwise=True, lag=[0, 2])
  returns: source 0 target 1 0.0044; source 0 target 1 0.0572
  rows of each pair: [((0, 1), 46, 0, None, None), ((0, 1), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['375'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample
  says: '375 of 425 rows were dropped (88%)' was raised 2 times in this call a | inside [] of them | names a signal with a pause 0 times | the remedy keeps no count | says 0 times that values are no recorded sample
  says: the line of the data check describes the signal `x` 2 times

[ksg] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.0044
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

[ksg] transfer_entropy(source=b, target=a)
  returns: 0.0802
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

[ksg] transfer_entropy(source=a, target=b, lag=2)
  returns: 0.0572
  says: 377 of 423 rows were dropped (89%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['48 of the 423 rows', '49 of the 423 rows'] | says 0 times that values are no recorded sample

[ksg] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=True)
  returns: source 0 target 0 0.0000; source 0 target 1 0.0044; source 1 target 0 0.0802; source 1 target 1 0.0000
  rows of each pair: [((0, 0), 50, 0, None, None), ((0, 1), 50, 0, None, None), ((1, 0), 50, 0, None, None), ((1, 1), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

[gaussian] transfer_entropy(x, pairwise=True)
  returns: source 0 target 1 0.1965
  rows of each pair: [((0, 1), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['375'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample

[gaussian] transfer_entropy(x, pairwise=True, both_directions=True)
  returns: source 0 target 1 0.1965 0.0560
  rows of each pair: [((0, 1), 50, 0, 50, 0)]
  says: 375 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['375'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample

[gaussian] transfer_entropy(x, pairwise=[(1, 0)])
  returns: source 1 target 0 0.0560
  rows of each pair: [((1, 0), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['375'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample

[gaussian] transfer_entropy(x, pairwise=True, lag=2)
  returns: source 0 target 1 0.2211
  rows of each pair: [((0, 1), 46, 0, None, None)]
  says: 377 of 423 rows were dropped (89%). The signal `x` has a pause longer  | inside ['377'] of them | names a signal with a pause 1 times | the remedy keeps ['423 of the 423 rows'] | says 0 times that values are no recorded sample
  says: the line of the data check describes the signal `x` 2 times

[gaussian] transfer_entropy(x, pairwise=True, lag=[0, 2])
  returns: source 0 target 1 0.1965; source 0 target 1 0.2211
  rows of each pair: [((0, 1), 46, 0, None, None), ((0, 1), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['375'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample
  says: '375 of 425 rows were dropped (88%)' was raised 2 times in this call a | inside [] of them | names a signal with a pause 0 times | the remedy keeps no count | says 0 times that values are no recorded sample
  says: the line of the data check describes the signal `x` 2 times

[gaussian] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.1965
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

[gaussian] transfer_entropy(source=b, target=a)
  returns: 0.0560
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

[gaussian] transfer_entropy(source=a, target=b, lag=2)
  returns: 0.2211
  says: 377 of 423 rows were dropped (89%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['48 of the 423 rows', '49 of the 423 rows'] | says 0 times that values are no recorded sample

[gaussian] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=True)
  returns: source 0 target 0 0.0000; source 0 target 1 0.1965; source 1 target 0 0.0560; source 1 target 1 0.0000
  rows of each pair: [((0, 0), 50, 0, None, None), ((0, 1), 50, 0, None, None), ((1, 0), 50, 0, None, None), ((1, 1), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375'] of them | names a signal with a pause 2 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows'] | says 0 times that values are no recorded sample

PART 2. The setting that the message names, and a third signal

transfer_entropy(filled, pairwise=True)
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 425, 0, None, None)]
  says: The call keeps all 425 rows. 370 values of the kept rows of the signal | inside [] of them | names a signal with a pause 0 times | the remedy keeps no count | says 1 times that values are no recorded sample

transfer_entropy(filled, pairwise=True, lag=2)
  returns: source 0 target 1 0.0113
  rows of each pair: [((0, 1), 423, 0, None, None)]
  says: the line of the data check describes the signal `x` 2 times
  says: The call keeps all 423 rows. 370 values of the kept rows of the signal | inside [] of them | names a signal with a pause 0 times | the remedy keeps no count | says 1 times that values are no recorded sample

three channels, transfer_entropy(x, pairwise=True)
  returns: source 0 target 1 0.0000; source 0 target 2 0.0126; source 1 target 2 0.0000
  rows of each pair: [((0, 1), 50, 0, None, None), ((0, 2), 50, 0, None, None), ((1, 2), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['375'] of them | names a signal with a pause 1 times | the remedy keeps ['425 of the 425 rows'] | says 0 times that values are no recorded sample

conditional_transfer_entropy(x, given=w, pairwise=True)
  returns: source 0 target 1 0.0087
  rows of each pair: [((0, 1), 50, 0, None, None)]
  says: 375 of 425 rows were dropped (88%). The signal `x` has a pause longer  | inside ['375', '374'] of them | names a signal with a pause 2 times | the remedy keeps ['51 of the 425 rows', '50 of the 425 rows'] | says 0 times that values are no recorded sample

conditional_transfer_entropy(source=a, target=b, given=w)
  returns: 0.0087
  says: 375 of 425 rows were dropped (88%). The signal `source` has a pause lo | inside ['374', '375', '374'] of them | names a signal with a pause 3 times | the remedy keeps ['50 of the 425 rows', '51 of the 425 rows', '50 of the 425 rows'] | says 0 times that values are no recorded sample

PART 3. The other rows without a sample

a recording at half the rate of the third signal, history_window=1, pairs of one recording
  returns: ValueError: No row of the quantity is left, because every row reads a row of the grid that has no sample of its own in the signal `x`. The signal `x` has one sample every 1. The grid steps by 0.5, the shortest time step of the signals, so only some of its rows have a sample of their own. When the faster signals

the same channels as two signals, history_window=1
  returns: ValueError: No row of the quantity is left, because every row reads a row of the grid that has no sample of its own in the signals `source` and `target`. The signal `source` has one sample every 1. The grid steps by 0.5, the shortest time step of the signals, so only some of its rows have a sample of their own.

a recording at half the rate of the third signal, history_window=3, pairs of one recording
  returns: ValueError: No row of the quantity is left, because every row reads a row of the grid that has no sample of its own in the signal `x`. The signal `x` has one sample every 1. The grid steps by 0.5, the shortest time step of the signals, so only some of its rows have a sample of their own. When the faster signals

the same channels as two signals, history_window=3
  returns: ValueError: No row of the quantity is left, because every row reads a row of the grid that has no sample of its own in the signals `source` and `target`. The signal `source` has one sample every 1. The grid steps by 0.5, the shortest time step of the signals, so only some of its rows have a sample of their own.

a third signal that is longer than the recording, pairs of one recording
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 57, 0, None, None)]

the same channels as two signals
  returns: 0.0000

a pause of 3 periods and a pause of 61 periods, no interpolation, pairs of one recording
  returns: source 0 target 1 0.0920
  rows of each pair: [((0, 1), 129, 0, None, None)]
  says: 68 of 197 rows were dropped (35%). The signal `x` has a pause longer t | inside ['68'] of them | names a signal with a pause 1 times | the remedy keeps ['134 of the 197 rows'] | says 0 times that values are no recorded sample

the same channels as two signals, no interpolation
  returns: 0.0920
  says: 68 of 197 rows were dropped (35%). The signal `source` has a pause lon | inside ['66', '68'] of them | names a signal with a pause 2 times | the remedy keeps ['129 of the 197 rows', '130 of the 197 rows'] | says 0 times that values are no recorded sample

a pause of 3 periods and a pause of 61 periods, 'linear' with gap_factor=3.5, pairs of one recording
  returns: source 0 target 1 0.0870
  rows of each pair: [((0, 1), 134, 0, None, None)]
  says: 63 of 197 rows were dropped (32%). The signal `x` has a pause longer t | inside ['63'] of them | names a signal with a pause 1 times | the remedy keeps ['197 of the 197 rows'] | says 1 times that values are no recorded sample

the same channels as two signals, 'linear' with gap_factor=3.5
  returns: 0.0870
  says: 63 of 197 rows were dropped (32%). The signal `source` has a pause lon | inside ['62', '63'] of them | names a signal with a pause 2 times | the remedy keeps ['134 of the 197 rows', '135 of the 197 rows'] | says 2 times that values are no recorded sample

Preprocessing(time_transform='ar'), pairs of one recording
  returns: source 0 target 1 0.0036
  rows of each pair: [((0, 1), 593, 0, None, None)]
  says: 404 of 997 rows were dropped (41%). The signal `x` has a pause longer  | inside ['404'] of them | names a signal with a pause 1 times | the remedy keeps ['about 997 of the 997 rows'] | says 0 times that values are no recorded sample

Preprocessing(time_transform='ar'), the same channels as two signals
  returns: 0.0036
  says: 404 of 997 rows were dropped (41%). The signal `source` has a pause lo | inside ['403', '404'] of them | names a signal with a pause 2 times | the remedy keeps ['about 593 of the 997 rows', 'about 594 of the 997 rows'] | says 0 times that values are no recorded sample

Preprocessing(time_transform='ar'), pairs of one recording, lag=2
  returns: source 0 target 1 0.0023
  rows of each pair: [((0, 1), 589, 0, None, None)]
  says: the line of the data check describes the signal `x` 2 times
  says: 406 of 995 rows were dropped (41%). The signal `x` has a pause longer  | inside ['406'] of them | names a signal with a pause 1 times | the remedy keeps ['about 995 of the 995 rows'] | says 0 times that values are no recorded sample

Preprocessing(time_transform='ar'), the same channels as two signals, lag=2
  returns: 0.0023
  says: 406 of 995 rows were dropped (41%). The signal `source` has a pause lo | inside ['403', '404'] of them | names a signal with a pause 2 times | the remedy keeps ['about 591 of the 995 rows', 'about 592 of the 995 rows'] | says 0 times that values are no recorded sample

PART 4. The other settings of the call, on a recording of 600 samples with a pause of 401 periods

the default estimator of KSG, pairs of one recording
  returns: source 0 target 1 0.0269
  rows of each pair: [((0, 1), 594, 0, None, None)]
  says: 403 of 997 rows were dropped (40%). The signal `x` has a pause longer  | inside ['403'] of them | names a signal with a pause 1 times | the remedy keeps ['997 of the 997 rows'] | says 0 times that values are no recorded sample

the default estimator of KSG, the same channels as two signals
  returns: 0.0269
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

stride=2, pairs of one recording
  returns: source 0 target 1 0.0169
  rows of each pair: [((0, 1), 594, 0, None, None)]
  says: 201 of 498 rows were dropped (40%). The signal `x` has a pause longer  | inside ['201'] of them | names a signal with a pause 1 times | the remedy keeps ['498 of the 498 rows'] | says 0 times that values are no recorded sample

stride=2, the same channels as two signals
  returns: 0.0169
  says: 201 of 498 rows were dropped (40%). The signal `source` has a pause lo | inside ['201', '201'] of them | names a signal with a pause 2 times | the remedy keeps ['297 of the 498 rows', '297 of the 498 rows'] | says 0 times that values are no recorded sample

history_window=[2, 4], equalize_rows=True, pairs of one recording
  returns: source 0 target 1 0.0038; source 0 target 1 0.0037
  rows of each pair: [((0, 1), 592, 0, None, None), ((0, 1), 596, 0, None, None)]
  says: 404 of 996 rows were dropped (41%). The signal `x` has a pause longer  | inside ['404'] of them | names a signal with a pause 1 times | the remedy keeps ['996 of the 996 rows'] | says 0 times that values are no recorded sample

history_window=[2, 4], equalize_rows=True, the same channels as two signals
  returns: 0.0038; 0.0037
  says: 404 of 996 rows were dropped (41%). The signal `source` has a pause lo | inside ['403', '404'] of them | names a signal with a pause 2 times | the remedy keeps ['592 of the 996 rows', '593 of the 996 rows'] | says 0 times that values are no recorded sample

rigorous=True, pairs of one recording
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 594, 0, None, None)]
  says: 403 of 997 rows were dropped (40%). The signal `x` has a pause longer  | inside ['403'] of them | names a signal with a pause 1 times | the remedy keeps ['997 of the 997 rows'] | says 0 times that values are no recorded sample

rigorous=True, the same channels as two signals
  returns: 0.0000
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

a network trained for 3 epochs, pairs of one recording
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 594, 0, None, None)]
  says: 403 of 997 rows were dropped (40%). The signal `x` has a pause longer  | inside ['403'] of them | names a signal with a pause 1 times | the remedy keeps ['997 of the 997 rows'] | says 0 times that values are no recorded sample

a network trained for 3 epochs, the same channels as two signals
  returns: 0.0000
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

PART 5. Recordings without a row that has no sample

spike trains, pairs of one recording
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 97, 0, None, None)]

the same trains as the pairs of two signals, pairwise=[(0, 1)]
  returns: source 0 target 1 0.0000
  rows of each pair: [((0, 1), 97, 0, None, None)]

an array without time stamps, pairs of one recording
  returns: source 0 target 1 0.0168
  rows of each pair: [((0, 1), 297, 0, None, None)]

the same columns as two signals
  returns: 0.0168

PART 6. The functions that cut windows

mi(x, pairwise=True, window_size=5)
  returns: x 0 y 1 0.0000
  says: 80 of 199 windows were dropped (40%). The signal `x` has a pause longe | inside ['80'] of them | names a signal with a pause 1 times | the remedy keeps ['199 of the 199 windows'] | says 0 times that values are no recorded sample

mi(x, pairwise=True, window_size=5, lag=5)
  returns: x 0 y 1 0.0854; x 1 y 0 0.0606
  says: the line of the data check describes the signal `x` 2 times
  says: 81 of 198 windows were dropped (41%). The signal `x` has a pause longe | inside ['80', '80'] of them | names a signal with a pause 2 times | the remedy keeps ['118 of the 198 windows', '118 of the 198 windows'] | says 0 times that values are no recorded sample

the two channels as two signals, mi(a, b, window_size=5, lag=5)
  returns: 0.0854
  says: 81 of 198 windows were dropped (41%). The signal `x` has a pause longe | inside ['80', '80'] of them | names a signal with a pause 2 times | the remedy keeps ['118 of the 198 windows', '118 of the 198 windows'] | says 0 times that values are no recorded sample

mi(filled, pairwise=True, window_size=5, lag=5)
  returns: x 0 y 1 2.0330; x 1 y 0 2.0345
  says: the line of the data check describes the signal `x` 2 times
  says: The call keeps all 198 windows. 400 values of the kept windows of the  | inside [] of them | names a signal with a pause 0 times | the remedy keeps no count | says 2 times that values are no recorded sample

conditional_mi(x, given=w, pairwise=True, window_size=5)
  returns: x 0 y 1 0.0137
  says: 80 of 199 windows were dropped (40%). The signal `x` has a pause longe | inside ['80', '80'] of them | names a signal with a pause 2 times | the remedy keeps ['119 of the 199 windows', '119 of the 199 windows'] | says 0 times that values are no recorded sample

PART 7. A permutation test of four trials on the recording of 600 samples with a pause of 401 periods

[ksg, circular] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=[(0, 1)])
  returns: source 0 target 1 0.0311 | p_value 0.2000 | the values of the trials [0.0008, 0.0008, 0.0008, 0.0008]
  rows of each pair: [((0, 1), 594, 0, None, None), ((0, 1), 594, 121, None, None), ((0, 1), 594, 245, None, None), ((0, 1), 594, 399, None, None)]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[ksg, circular] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.0311 | p_value 0.2000 | the values of the trials [0.0, 0.0065, 0.0, 0.0136]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[ksg, block] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=[(0, 1)])
  returns: source 0 target 1 0.0311 | p_value 0.2000 | the values of the trials [0.0008, 0.0008, 0.0008, 0.0008]
  rows of each pair: [((0, 1), 594, 0, None, None), ((0, 1), 594, 287, None, None), ((0, 1), 594, 303, None, None), ((0, 1), 594, 305, None, None), ((0, 1), 594, 331, None, None)]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[ksg, block] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.0311 | p_value 0.2000 | the values of the trials [0.0136, 0.0, 0.0, 0.0268]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[gaussian, circular] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=[(0, 1)])
  returns: source 0 target 1 0.0035 | p_value nan | the values of the trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0, None, None), ((0, 1), 594, 121, None, None), ((0, 1), 594, 245, None, None), ((0, 1), 594, 399, None, None)]
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[gaussian, circular] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.0035 | p_value 0.4000 | the values of the trials [0.0019, 0.0031, 0.0051, 0.0029]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[gaussian, block] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=[(0, 1)])
  returns: source 0 target 1 0.0035 | p_value nan | the values of the trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0, None, None), ((0, 1), 594, 287, None, None), ((0, 1), 594, 303, None, None), ((0, 1), 594, 305, None, None), ((0, 1), 594, 331, None, None)]
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[gaussian, block] the two channels as two signals, transfer_entropy(source=a, target=b)
  returns: 0.0035 | p_value 0.6000 | the values of the trials [0.0082, 0.0006, 0.011, 0.002]
  says: 403 of 997 rows were dropped (40%). The signal `source` has a pause lo | inside ['402', '403'] of them | names a signal with a pause 2 times | the remedy keeps ['594 of the 997 rows', '595 of the 997 rows'] | says 0 times that values are no recorded sample

[gaussian, circular] the pairs of two signals, mi(x, x, pairwise=[(0, 1)], window_size=5)
  returns: x 0 y 1 0.2332 | p_value 0.2000 | the values of the trials [0.1774, 0.175, 0.1501, 0.2239]
  says: 80 of 199 windows were dropped (40%). The signal `x` has a pause longe | inside ['80', '80'] of them | names a signal with a pause 2 times | the remedy keeps ['119 of the 199 windows', '119 of the 199 windows'] | says 0 times that values are no recorded sample

[gaussian, circular] the two channels as two signals, mi(a, b, window_size=5)
  returns: 0.2332 | p_value 0.2000 | the values of the trials [0.1774, 0.175, 0.1501, 0.2239]
  says: 80 of 199 windows were dropped (40%). The signal `x` has a pause longe | inside ['80', '80'] of them | names a signal with a pause 2 times | the remedy keeps ['119 of the 199 windows', '119 of the 199 windows'] | says 0 times that values are no recorded sample
"""
import logging
import re
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi.analysis import pairwise

SEEN = []
_original = pairwise._plan_of_a_pair


def _traced(series, pair, cross, kind, params, ctx):
    plan, reverse, built = _original(series, pair, cross, kind, params, ctx)

    def without_number(p):
        if p is None:
            return None
        rows = p.rows()['windows']
        return int(sum(int(np.isnan(np.asarray(v)).any(axis=tuple(range(1, np.asarray(v).ndim))).sum())
                       for v in rows.values()))
    SEEN.append((pair, len(plan), without_number(plan), None if reverse is None else len(reverse),
                 without_number(reverse)))
    return plan, reverse, built


pairwise._plan_of_a_pair = _traced


def run(label, function, *args, **kwargs):
    """One call: what it returns, the rows of each pair and what it says about dropped rows."""
    SEEN.clear()
    logger, lines = logging.getLogger('neural_mi'), []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                result = function(*args, show_progress=False, seed=1, **kwargs)
                frame = result.dataframe
                names = [c for c in frame.columns if c.startswith('channel_')]
                values = [c for c in ('estimate_mean', 'estimate_reverse_mean') if c in frame.columns]
                outcome = '; '.join(
                    ' '.join([*(f"{name.split('_')[1]} {int(row[name])}" for name in names),
                              *(f"{row[c]:.4f}" for c in values)]) for _, row in frame.iterrows())
                if 'p_value' in frame.columns:
                    null = result.details[0]['null_distribution']
                    null = next(iter(null.values())) if isinstance(null, dict) else null
                    outcome += (f" | p_value {float(frame['p_value'].iloc[0]):.4f} | the values of the trials "
                                f"{[round(float(v), 4) for v in null]}")
            except Exception as error:  # a refusal is a line of the output
                outcome = f"{type(error).__name__}: {' '.join(str(error).split())[:300]}"
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    print(f"\n{label}\n  returns: {outcome}")
    if SEEN:
        print(f"  rows of each pair: {sorted(set(SEEN))}")
    said = [' '.join(str(w.message).split()) for w in caught] + [' '.join(line.split()) for line in lines]
    for text in said:
        if 'dropped (' in text or 'The call keeps all' in text:
            remedy = [part.split(' keeps ')[1].split('.')[0] for part in text.split('nmi.Continuous(data, ')[1:]
                      if ' keeps ' in part]
            print(f"  says: {text[:70]} | inside {re.findall(r'inside ([0-9]+) of them', text)} of them"
                  f" | names a signal with a pause {text.count('has a pause')} times"
                  f" | the remedy keeps {remedy if remedy else 'no count'}"
                  f" | says {text.count('are no recorded sample')} times that values are no recorded sample")
        elif 'failed to train' in text or 'slogdet' in text or 'trials gave no value' in text:
            print(f"  says: {text[:150]}")
        elif text.startswith('Data check for') and text.count('`x`: ') > 1:
            print(f"  says: the line of the data check describes the signal `x` {text.count('`x`: ')} times")


def recording(n_channels=2, seed=0, **settings):
    """A recording of 60 samples with one pause of 371 sample periods after its first 30 samples."""
    t = np.concatenate([np.arange(0, 30), np.arange(400, 430)]).astype(float)
    values = np.random.default_rng(seed).normal(size=(len(t), n_channels))
    return values, t, nmi.Continuous(values, timestamps=t, **settings)


if __name__ == '__main__':
    te, cte = nmi.transfer_entropy, nmi.conditional_transfer_entropy
    ksg, gaussian = nmi.Estimator('ksg', exclusion_window=0), nmi.Estimator('gaussian')

    print("PART 1. A recording of two channels with a pause, history_window=5")
    values, t, x = recording()
    a, b = nmi.Continuous(values[:, [0]], timestamps=t), nmi.Continuous(values[:, [1]], timestamps=t)
    for name, estimator in (('ksg', ksg), ('gaussian', gaussian)):
        own = dict(history_window=5, estimator=estimator)
        run(f"[{name}] transfer_entropy(x, pairwise=True)", te, x, pairwise=True, **own)
        run(f"[{name}] transfer_entropy(x, pairwise=True, both_directions=True)", te, x, pairwise=True,
            both_directions=True, **own)
        run(f"[{name}] transfer_entropy(x, pairwise=[(1, 0)])", te, x, pairwise=[(1, 0)], **own)
        run(f"[{name}] transfer_entropy(x, pairwise=True, lag=2)", te, x, pairwise=True, lag=2, **own)
        run(f"[{name}] transfer_entropy(x, pairwise=True, lag=[0, 2])", te, x, pairwise=True, lag=[0, 2], **own)
        run(f"[{name}] the two channels as two signals, transfer_entropy(source=a, target=b)", te, source=a, target=b,
            **own)
        run(f"[{name}] transfer_entropy(source=b, target=a)", te, source=b, target=a, **own)
        run(f"[{name}] transfer_entropy(source=a, target=b, lag=2)", te, source=a, target=b, lag=2, **own)
        run(f"[{name}] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=True)", te, source=x,
            target=x, pairwise=True, **own)

    print("\nPART 2. The setting that the message names, and a third signal")
    _, _, filled = recording(interpolation_method='linear', gap_factor=371.5)
    own = dict(history_window=5, estimator=ksg)
    run("transfer_entropy(filled, pairwise=True)", te, filled, pairwise=True, **own)
    run("transfer_entropy(filled, pairwise=True, lag=2)", te, filled, pairwise=True, lag=2, **own)
    _, _, three = recording(3)
    run("three channels, transfer_entropy(x, pairwise=True)", te, three, pairwise=True, **own)
    w = nmi.Continuous(np.random.default_rng(5).normal(size=(len(t), 1)), timestamps=t)
    run("conditional_transfer_entropy(x, given=w, pairwise=True)", cte, x, given=w, pairwise=True, **own)
    run("conditional_transfer_entropy(source=a, target=b, given=w)", cte, source=a, target=b, given=w, **own)

    print("\nPART 3. The other rows without a sample")
    slow_t, fast_t = np.arange(0, 120, 1.0), np.arange(0, 120, 0.5)
    slow_values = np.random.default_rng(1).normal(size=(len(slow_t), 2))
    slow = nmi.Continuous(slow_values, timestamps=slow_t)
    slow_a, slow_b = (nmi.Continuous(slow_values[:, [c]], timestamps=slow_t) for c in (0, 1))
    fast = nmi.Continuous(np.random.default_rng(2).normal(size=(len(fast_t), 1)), timestamps=fast_t)
    for history in (1, 3):
        own = dict(given=fast, history_window=history, estimator=ksg)
        run(f"a recording at half the rate of the third signal, history_window={history}, pairs of one recording",
            cte, slow, pairwise=True, **own)
        run(f"the same channels as two signals, history_window={history}", cte, source=slow_a, target=slow_b, **own)
    short_t, long_t = np.arange(20, 80, 1.0), np.arange(0, 100, 1.0)
    short_values = np.random.default_rng(3).normal(size=(len(short_t), 2))
    longer = nmi.Continuous(np.random.default_rng(4).normal(size=(len(long_t), 1)), timestamps=long_t)
    own = dict(given=longer, history_window=3, estimator=ksg)
    run("a third signal that is longer than the recording, pairs of one recording", cte,
        nmi.Continuous(short_values, timestamps=short_t), pairwise=True, **own)
    run("the same channels as two signals", cte, source=nmi.Continuous(short_values[:, [0]], timestamps=short_t),
        target=nmi.Continuous(short_values[:, [1]], timestamps=short_t), **own)
    two_t = np.concatenate([np.arange(0, 40), np.arange(42, 80), np.arange(140, 200)]).astype(float)
    two_values = np.random.default_rng(8).normal(size=(len(two_t), 2))
    own = dict(history_window=3, estimator=ksg)
    for label, settings in (("no interpolation", {}),
                            ("'linear' with gap_factor=3.5", dict(interpolation_method='linear', gap_factor=3.5))):
        run(f"a pause of 3 periods and a pause of 61 periods, {label}, pairs of one recording", te,
            nmi.Continuous(two_values, timestamps=two_t, **settings), pairwise=True, **own)
        run(f"the same channels as two signals, {label}", te,
            source=nmi.Continuous(two_values[:, [0]], timestamps=two_t, **settings),
            target=nmi.Continuous(two_values[:, [1]], timestamps=two_t, **settings), **own)
    long_pause_t = np.concatenate([np.arange(0, 300), np.arange(700, 1000)]).astype(float)
    rng = np.random.default_rng(0)
    ar_values = rng.normal(size=(len(long_pause_t), 2))
    for i in range(1, len(long_pause_t)):
        ar_values[i] += 0.5 * ar_values[i - 1]
    y = nmi.Continuous(ar_values, timestamps=long_pause_t)
    y_a, y_b = (nmi.Continuous(ar_values[:, [c]], timestamps=long_pause_t) for c in (0, 1))
    own = dict(history_window=3, estimator=gaussian, preprocessing=nmi.Preprocessing(time_transform='ar'))
    run("Preprocessing(time_transform='ar'), pairs of one recording", te, y, pairwise=True, **own)
    run("Preprocessing(time_transform='ar'), the same channels as two signals", te, source=y_a, target=y_b, **own)
    run("Preprocessing(time_transform='ar'), pairs of one recording, lag=2", te, y, pairwise=True, lag=2, **own)
    run("Preprocessing(time_transform='ar'), the same channels as two signals, lag=2", te, source=y_a, target=y_b,
        lag=2, **own)

    print("\nPART 4. The other settings of the call, on a recording of 600 samples with a pause of 401 periods")
    for label, settings in (("the default estimator of KSG", dict(history_window=3, estimator=nmi.Estimator('ksg'))),
                            ("stride=2", dict(history_window=3, estimator=gaussian, stride=2)),
                            ("history_window=[2, 4], equalize_rows=True",
                             dict(history_window=[2, 4], estimator=gaussian, equalize_rows=True)),
                            ("rigorous=True", dict(history_window=3, estimator=gaussian, rigorous=True)),
                            ("a network trained for 3 epochs",
                             dict(history_window=3, training=nmi.Training(max_epochs=3, batch_size=64),
                                  model=nmi.Model(hidden_dim=16, embedding_dim=4, n_layers=1)))):
        run(f"{label}, pairs of one recording", te, y, pairwise=True, **settings)
        run(f"{label}, the same channels as two signals", te, source=y_a, target=y_b, **settings)

    print("\nPART 5. Recordings without a row that has no sample")
    rng = np.random.default_rng(7)
    trains = [np.sort(rng.uniform(0, 100, size=300)) for _ in range(2)]
    own = dict(history_window=3, estimator=ksg)
    spikes = nmi.Spikes(trains, bin_size=1.0)
    run("spike trains, pairs of one recording", te, spikes, pairwise=True, **own)
    # Two records of one train each cover other stretches of time than the record of both, so the pairs of two
    # signals are the call that reads the same bins.
    run("the same trains as the pairs of two signals, pairwise=[(0, 1)]", te, source=spikes, target=spikes,
        pairwise=[(0, 1)], **own)
    plain = np.random.default_rng(9).normal(size=(300, 2))
    run("an array without time stamps, pairs of one recording", te, plain, pairwise=True, **own)
    run("the same columns as two signals", te, source=plain[:, [0]], target=plain[:, [1]], **own)

    print("\nPART 6. The functions that cut windows")
    own = dict(window_size=5, estimator=ksg)
    run("mi(x, pairwise=True, window_size=5)", nmi.mi, y, pairwise=True, **own)
    run("mi(x, pairwise=True, window_size=5, lag=5)", nmi.mi, y, pairwise=True, lag=5, **own)
    run("the two channels as two signals, mi(a, b, window_size=5, lag=5)", nmi.mi, y_a, y_b, lag=5, **own)
    y_filled = nmi.Continuous(ar_values, timestamps=long_pause_t, interpolation_method='linear', gap_factor=401.5)
    run("mi(filled, pairwise=True, window_size=5, lag=5)", nmi.mi, y_filled, pairwise=True, lag=5, **own)
    run("conditional_mi(x, given=w, pairwise=True, window_size=5)", nmi.conditional_mi, y,
        given=nmi.Continuous(np.random.default_rng(3).normal(size=(len(long_pause_t), 1)), timestamps=long_pause_t),
        pairwise=True, **own)

    print("\nPART 7. A permutation test of four trials on the recording of 600 samples with a pause of 401 periods")
    for name, estimator in (('ksg', ksg), ('gaussian', gaussian)):
        for method in ('circular', 'block'):
            own = dict(history_window=3, estimator=estimator,
                       permutation=nmi.Permutation(n_permutations=4, shuffle_method=method))
            run(f"[{name}, {method}] the pairs of two signals, transfer_entropy(source=x, target=x, pairwise=[(0, 1)])",
                te, source=y, target=y, pairwise=[(0, 1)], **own)
            run(f"[{name}, {method}] the two channels as two signals, transfer_entropy(source=a, target=b)", te,
                source=y_a, target=y_b, **own)
    own = dict(window_size=5, estimator=gaussian, permutation=nmi.Permutation(n_permutations=4))
    run("[gaussian, circular] the pairs of two signals, mi(x, x, pairwise=[(0, 1)], window_size=5)", nmi.mi, y, y,
        pairwise=[(0, 1)], **own)
    run("[gaussian, circular] the two channels as two signals, mi(a, b, window_size=5)", nmi.mi, y_a, y_b, **own)
