"""Which labels the warning of F-40 counts, and what the setting that it names does to the rows (step F-51 of
plan/part2/6_audit_fixes.md).

A call that reads a categorical signal on a clock warns when held labels are stamped far from the time of their slot.
The warning names reading_method='timestamps'. The time of a slot is counted on the grid of the call, as the start of
the window plus a whole number of label periods. The script measures three things.

Part 1 runs the call on every kind of time stamps of the audit and prints three numbers for each call. The first is the
number in the warning of the call. The second is the count of F-40, built here by hand: the held labels that are
stamped more than 0.8 slots before the time of their slot or more than 0.7 slots after it. The third is the count of
step F-51. It takes a label out of the second count when every other signal of the call that is read on a clock holds,
in the same window at the place of the slot, a sample with the time stamp of the label. A slot is one label period long
and at most as long as the window. The last line says in how many calls the warning gives each of the two counts.

Part 2 takes the 14 calls in which X and the labels share their time stamps. Each sample holds its own number, so a row
shows which samples it holds. The part counts the rows that hold the labels of the samples of X, under each value of
reading_method. Its last two lines give the labels the time stamps of X plus 0.3 periods, on a clock that drifts.

Part 3 gives the estimate of nmi.mi under each value of reading_method. Its first three lines use white noise as X and
its sign as the label, on shared time stamps. The exact value is 1 bit. The other lines use one label of two classes
about every 2 s beside X at 100 Hz, with window_size=0.5. X answers each label for 0.3 s, so a row that holds the right
label carries 1 bit. Each line also gives the number in the warning and the count with a quarter of a label period in
the place of a quarter of a slot.

Run it with

    python plan/part2/established/labels_far_from_their_slot.py

It takes about 45 seconds. A part runs alone with its number, as in `... 1`.

Output after step F-51 (14 Dec 2026):

Part 1 | the number in the warning of the call, the count of F-40 by hand and the count of F-51 by hand
labels on a clock | the stamps of X, window 0.5 s | the call warns for 0 of 20000 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a second clock -0.5 periods off, window 0.5 s | the call warns for 0 of 20000 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a second clock -0.3 periods off, window 0.5 s | the call warns for 0 of 20000 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a second clock +0.3 periods off, window 0.5 s | the call warns for 0 of 19950 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a second clock +0.44 periods off, window 0.5 s | the call warns for 0 of 19950 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a second clock +0.46 periods off, window 0.5 s | the call warns for 0 of 19950 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a clock at 100.02 Hz, window 0.5 s | the call warns for 0 of 20349 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | the stamps of X with 3 labels missing in every 500, window 0.5 s | the call warns for 0 of 19883 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a clock with a jitter of 5 % of a period, window 0.5 s | the call warns for 0 of 19950 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | the stamps of X, window 0.01 s | the call warns for 0 of 20000 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a second clock -0.5 periods off, window 0.01 s | the call warns for 0 of 20000 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a second clock -0.3 periods off, window 0.01 s | the call warns for 0 of 20000 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a second clock +0.3 periods off, window 0.01 s | the call warns for 0 of 19999 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a second clock +0.44 periods off, window 0.01 s | the call warns for 0 of 19999 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a second clock +0.46 periods off, window 0.01 s | the call warns for 0 of 19999 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a clock at 100.02 Hz, window 0.01 s | the call warns for 0 of 19995 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | the stamps of X with 3 labels missing in every 500, window 0.01 s | the call warns for 0 of 19883 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a clock with a jitter of 5 % of a period, window 0.01 s | the call warns for 0 of 19999 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a clock at 30 Hz, window 0.5 s | the call warns for 0 of 5985 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | a clock at 40 Hz, window 0.0625 s | the call warns for 0 of 9597 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | one label every 2 s, window 0.5 s | the call warns for 0 of 100 held labels | the count of F-40: 0 | the count of F-51: 0
labels on a clock | one label every 2 s, window 3 s | the call warns for 0 of 132 held labels | the count of F-40: 0 | the count of F-51: 0
labels on no clock | a clock at 10 Hz with one more label a third of a period after another, window 0.5 s | the call warns for 25 of 1995 held labels | the count of F-40: 25 | the count of F-51: 25
labels on no clock | one label every 0.3 s with a jitter of 20 % of a period, window 0.5 s | the call warns for 19 of 782 held labels | the count of F-40: 19 | the count of F-51: 19
labels on no clock | one label every 1 to 3 s, window 0.5 s | the call warns for 52 of 63 held labels | the count of F-40: 52 | the count of F-51: 52
labels on no clock | one label every 1 to 3 s, window 3 s | the call warns for 25 of 130 held labels | the count of F-40: 25 | the count of F-51: 25
labels on no clock | labels at random times, about one every 0.3 s, window 0.5 s | the call warns for 42 of 647 held labels | the count of F-40: 42 | the count of F-51: 42
labels on no clock | labels at random times, about one every 0.3 s, window 1 s | the call warns for 91 of 661 held labels | the count of F-40: 91 | the count of F-51: 91
X and the labels share their stamps | a regular clock at 100 Hz, window 0.01 s | the call warns for 0 of 20000 held labels | the count of F-40: 0 | the count of F-51: 0
X and the labels share their stamps | a regular clock at 100 Hz, window 0.05 s | the call warns for 0 of 20000 held labels | the count of F-40: 0 | the count of F-51: 0
X and the labels share their stamps | 100 Hz with a jitter of 5 % of a period, window 0.01 s | the call warns for 0 of 20000 held labels | the count of F-40: 0 | the count of F-51: 0
X and the labels share their stamps | 100 Hz with a jitter of 5 % of a period, window 0.05 s | the call warns for 0 of 20000 held labels | the count of F-40: 0 | the count of F-51: 0
X and the labels share their stamps | 100.02 Hz with a jitter of 1 % of a period, window 0.01 s | the call warns for 0 of 19996 held labels | the count of F-40: 0 | the count of F-51: 0
X and the labels share their stamps | 100.02 Hz with a jitter of 1 % of a period, window 0.05 s | the call warns for 0 of 19995 held labels | the count of F-40: 0 | the count of F-51: 0
X and the labels share their stamps | each interval is 10 ms with a noise of 1 %, window 0.01 s | the call warns for 0 of 20000 held labels | the count of F-40: 927 | the count of F-51: 0
X and the labels share their stamps | each interval is 10 ms with a noise of 1 %, window 0.05 s | the call warns for 0 of 20000 held labels | the count of F-40: 927 | the count of F-51: 0
X and the labels share their stamps | each interval is 10 ms with a noise of 2 %, window 0.01 s | the call warns for 0 of 19995 held labels | the count of F-40: 2128 | the count of F-51: 0
X and the labels share their stamps | each interval is 10 ms with a noise of 2 %, window 0.05 s | the call warns for 0 of 19995 held labels | the count of F-40: 2132 | the count of F-51: 0
X and the labels share their stamps | a rate that falls by 0.04 % over the recording, window 0.01 s | the call warns for 0 of 20003 held labels | the count of F-40: 1137 | the count of F-51: 0
X and the labels share their stamps | a rate that falls by 0.04 % over the recording, window 0.05 s | the call warns for 0 of 20000 held labels | the count of F-40: 1140 | the count of F-51: 0
X and the labels share their stamps | a rate that falls by 0.2 % over the recording, window 0.01 s | the call warns for 0 of 20019 held labels | the count of F-40: 3236 | the count of F-51: 0
X and the labels share their stamps | a rate that falls by 0.2 % over the recording, window 0.05 s | the call warns for 0 of 20015 held labels | the count of F-40: 3215 | the count of F-51: 0
three signals | X on a regular clock, the labels and W share stamps whose rate falls by 0.2 %, window 0.01 s | the call warns for 3217 of 20000 held labels | the count of F-40: 3217 | the count of F-51: 3217
three signals | X, W and the labels share stamps whose rate falls by 0.2 %, window 0.01 s | the call warns for 0 of 20019 held labels | the count of F-40: 3236 | the count of F-51: 0
the labels twice as fast as X on its clock | X has every second stamp of the labels, with a rate that falls by 0.2 %, window 0.05 s | the call warns for 1859 of 20015 held labels | the count of F-40: 3215 | the count of F-51: 1859
the labels 0.3 periods after X on its clock | both with a rate that falls by 0.2 %, window 0.05 s | the call warns for 3736 of 20015 held labels | the count of F-40: 3736 | the count of F-51: 3736
the labels 0.3 periods after X on its clock | both with a noise of 2 % in each interval, window 0.05 s | the call warns for 2891 of 19990 held labels | the count of F-40: 2891 | the count of F-51: 2891
the labels alone on a clock that drifts | X on a regular clock, the labels with a rate that falls by 0.2 %, window 0.05 s | the call warns for 3236 of 19995 held labels | the count of F-40: 3236 | the count of F-51: 3236
the labels alone on a clock that drifts | X on a regular clock, the labels with a noise of 2 % in each interval, window 0.05 s | the call warns for 2236 of 19990 held labels | the count of F-40: 2236 | the count of F-51: 2236
X alone on a clock that drifts | X with a rate that falls by 0.2 %, the labels on a regular clock, window 0.05 s | the call warns for 0 of 20000 held labels | the count of F-40: 0 | the count of F-51: 0
labels on no clock beside an X that drifts | X with a rate that falls by 0.2 %, labels at random times, window 0.5 s | the call warns for 42 of 646 held labels | the count of F-40: 42 | the count of F-51: 42
labels on no clock beside an X that drifts | X with a rate that falls by 0.2 %, one label every 1 to 3 s, window 0.5 s | the call warns for 52 of 63 held labels | the count of F-40: 52 | the count of F-51: 52
slow labels | one label every 2 s with a jitter of 5% of a period, window 0.5 s | the call warns for 0 of 100 held labels | the count of F-40: 0 | the count of F-51: 0
slow labels | one label every 2 s with a jitter of 10% of a period, window 0.5 s | the call warns for 3 of 100 held labels | the count of F-40: 3 | the count of F-51: 3
slow labels | one label every 2 s with a jitter of 20% of a period, window 0.5 s | the call warns for 32 of 100 held labels | the count of F-40: 32 | the count of F-51: 32
slow labels | each interval drawn from 1.9 to 2.1 s, window 0.5 s | the call warns for 0 of 99 held labels | the count of F-40: 0 | the count of F-51: 0
slow labels | each interval drawn from 1.8 to 2.2 s, window 0.5 s | the call warns for 22 of 99 held labels | the count of F-40: 22 | the count of F-51: 22
slow labels | each interval drawn from 1.5 to 2.5 s, window 0.5 s | the call warns for 47 of 99 held labels | the count of F-40: 47 | the count of F-51: 47
labels on a clock: 22 calls | the call warns in 0 | the count of F-40 is above 0 in 0 | the count of F-51 is above 0 in 0
labels on no clock: 6 calls | the call warns in 6 | the count of F-40 is above 0 in 6 | the count of F-51 is above 0 in 6
X and the labels share their stamps: 14 calls | the call warns in 0 | the count of F-40 is above 0 in 8 | the count of F-51 is above 0 in 0
three signals: 2 calls | the call warns in 1 | the count of F-40 is above 0 in 2 | the count of F-51 is above 0 in 1
the labels twice as fast as X on its clock: 1 calls | the call warns in 1 | the count of F-40 is above 0 in 1 | the count of F-51 is above 0 in 1
the labels 0.3 periods after X on its clock: 2 calls | the call warns in 2 | the count of F-40 is above 0 in 2 | the count of F-51 is above 0 in 2
the labels alone on a clock that drifts: 2 calls | the call warns in 2 | the count of F-40 is above 0 in 2 | the count of F-51 is above 0 in 2
X alone on a clock that drifts: 1 calls | the call warns in 0 | the count of F-40 is above 0 in 0 | the count of F-51 is above 0 in 0
labels on no clock beside an X that drifts: 2 calls | the call warns in 2 | the count of F-40 is above 0 in 2 | the count of F-51 is above 0 in 2
slow labels: 6 calls | the call warns in 4 | the count of F-40 is above 0 in 4 | the count of F-51 is above 0 in 4
58 calls | the number in the warning is the count of F-40 in 48 | it is the count of F-51 in 58
Part 2 | X and the labels share their time stamps: the rows that hold the labels of the samples of X, under each reading
a regular clock at 100 Hz, window of 1 sample | clock: 20000 of 20000 rows, no warning | timestamps: 20000 of 20000 rows, no warning
a regular clock at 100 Hz, window of 5 samples | clock: 4000 of 4000 rows, no warning | timestamps: 4000 of 4000 rows, no warning
100 Hz with a jitter of 5 % of a period, window of 1 sample | clock: 20000 of 20000 rows, no warning | timestamps: 12543 of 16727 rows, no warning
100 Hz with a jitter of 5 % of a period, window of 5 samples | clock: 4000 of 4000 rows, no warning | timestamps: 941 of 4000 rows, no warning
100.02 Hz with a jitter of 1 % of a period, window of 1 sample | clock: 19996 of 19996 rows, no warning | timestamps: 8896 of 19887 rows, no warning
100.02 Hz with a jitter of 1 % of a period, window of 5 samples | clock: 3999 of 3999 rows, no warning | timestamps: 1750 of 3999 rows, no warning
each interval is 10 ms with a noise of 1 %, window of 1 sample | clock: 20000 of 20000 rows, no warning | timestamps: 7201 of 19906 rows, no warning
each interval is 10 ms with a noise of 1 %, window of 5 samples | clock: 4000 of 4000 rows, no warning | timestamps: 1399 of 4000 rows, no warning
each interval is 10 ms with a noise of 2 %, window of 1 sample | clock: 19995 of 19995 rows, no warning | timestamps: 9402 of 19838 rows, no warning
each interval is 10 ms with a noise of 2 %, window of 5 samples | clock: 3999 of 3999 rows, no warning | timestamps: 1813 of 3999 rows, no warning
a rate that falls by 0.04 % over the recording, window of 1 sample | clock: 20003 of 20003 rows, no warning | timestamps: 10288 of 20000 rows, no warning
a rate that falls by 0.04 % over the recording, window of 5 samples | clock: 4000 of 4000 rows, no warning | timestamps: 2001 of 4000 rows, no warning
a rate that falls by 0.2 % over the recording, window of 1 sample | clock: 20019 of 20019 rows, no warning | timestamps: 8263 of 20000 rows, no warning
a rate that falls by 0.2 % over the recording, window of 5 samples | clock: 4003 of 4003 rows, no warning | timestamps: 1591 of 4003 rows, no warning
the labels 0.3 periods after X, both with a rate that falls by 0.2 %, window of 1 sample | clock: 14943 of 20018 rows, the call warns for 3746 of 20018 labels | timestamps: 11096 of 19998 rows, no warning
the labels 0.3 periods after X, both with a rate that falls by 0.2 %, window of 5 samples | clock: 2990 of 4003 rows, the call warns for 3736 of 20015 labels | timestamps: 2213 of 4003 rows, no warning
Part 3 | nmi.mi under each reading. A row that holds the right label carries 1 bit
X and its sign share their stamps, a regular clock at 100 Hz, window 0.01 s | clock: 0.99 bits on 20000 of 20000 windows | timestamps: 0.94 bits on 19999 of 19999 windows
X and its sign share their stamps, each interval is 10 ms with a noise of 2 %, window 0.01 s | clock: 0.99 bits on 19998 of 19998 windows | timestamps: 0.18 bits on 19858 of 19998 windows
X and its sign share their stamps, a rate that falls by 0.2 % over the recording, window 0.01 s | clock: 0.99 bits on 20019 of 20019 windows | timestamps: 0.12 bits on 20000 of 20019 windows
slow labels on the start of a window, a jitter of 0.1% of a period | clock: 1.00 bits, the call warns for 0 of 1500 labels, 0 with a quarter of a period | timestamps: 0.00 bits
slow labels on the start of a window, a jitter of 5.0% of a period | clock: 0.93 bits, the call warns for 1 of 1500 labels, 0 with a quarter of a period | timestamps: 0.54 bits
slow labels on the start of a window, a jitter of 10.0% of a period | clock: 0.71 bits, the call warns for 97 of 1500 labels, 1 with a quarter of a period | timestamps: 0.65 bits
slow labels on the start of a window, a jitter of 20.0% of a period | clock: 0.34 bits, the call warns for 487 of 1500 labels, 77 with a quarter of a period | timestamps: 0.68 bits
slow labels on the start of a window, each interval drawn from 1.9 to 2.1 s | clock: 0.13 bits, the call warns for 618 of 1499 labels, 165 with a quarter of a period | timestamps: 0.64 bits
slow labels on the start of a window, each interval drawn from 1.8 to 2.2 s | clock: 0.01 bits, the call warns for 1038 of 1486 labels, 638 with a quarter of a period | timestamps: 0.67 bits
slow labels on the start of a window, each interval drawn from 1.5 to 2.5 s | clock: 0.09 bits, the call warns for 700 of 894 labels, 511 with a quarter of a period | timestamps: 0.73 bits
slow labels 0.15 s after the start of a window, a jitter of 0.1% of a period | clock: 0.99 bits, the call warns for 0 of 1499 labels, 0 with a quarter of a period | timestamps: 0.99 bits
slow labels 0.15 s after the start of a window, a jitter of 5.0% of a period | clock: 0.93 bits, the call warns for 39 of 1499 labels, 0 with a quarter of a period | timestamps: 0.81 bits
slow labels 0.15 s after the start of a window, a jitter of 10.0% of a period | clock: 0.67 bits, the call warns for 254 of 1499 labels, 4 with a quarter of a period | timestamps: 0.70 bits
slow labels 0.15 s after the start of a window, a jitter of 20.0% of a period | clock: 0.37 bits, the call warns for 519 of 1500 labels, 95 with a quarter of a period | timestamps: 0.68 bits
slow labels 0.15 s after the start of a window, each interval drawn from 1.9 to 2.1 s | clock: 0.07 bits, the call warns for 548 of 1498 labels, 190 with a quarter of a period | timestamps: 0.71 bits
slow labels 0.15 s after the start of a window, each interval drawn from 1.8 to 2.2 s | clock: 0.04 bits, the call warns for 1015 of 1478 labels, 588 with a quarter of a period | timestamps: 0.66 bits
slow labels 0.15 s after the start of a window, each interval drawn from 1.5 to 2.5 s | clock: 0.09 bits, the call warns for 750 of 929 labels, 576 with a quarter of a period | timestamps: 0.72 bits

21 lines changed with F-51: the 8 lines of part 1 for X and labels that share stamps that drift, the
line of three signals on shared stamps, the line of labels twice as fast as X, the two summary lines of these
groups, the last line of part 1 and the 8 lines of part 2 for stamps that drift. On b542968 they printed:

X and the labels share their stamps | each interval is 10 ms with a noise of 1 %, window 0.01 s | the call warns for 927 of 20000 held labels | the count of F-40: 927 | the count of F-51: 0
X and the labels share their stamps | each interval is 10 ms with a noise of 1 %, window 0.05 s | the call warns for 927 of 20000 held labels | the count of F-40: 927 | the count of F-51: 0
X and the labels share their stamps | each interval is 10 ms with a noise of 2 %, window 0.01 s | the call warns for 2128 of 19995 held labels | the count of F-40: 2128 | the count of F-51: 0
X and the labels share their stamps | each interval is 10 ms with a noise of 2 %, window 0.05 s | the call warns for 2132 of 19995 held labels | the count of F-40: 2132 | the count of F-51: 0
X and the labels share their stamps | a rate that falls by 0.04 % over the recording, window 0.01 s | the call warns for 1137 of 20003 held labels | the count of F-40: 1137 | the count of F-51: 0
X and the labels share their stamps | a rate that falls by 0.04 % over the recording, window 0.05 s | the call warns for 1140 of 20000 held labels | the count of F-40: 1140 | the count of F-51: 0
X and the labels share their stamps | a rate that falls by 0.2 % over the recording, window 0.01 s | the call warns for 3236 of 20019 held labels | the count of F-40: 3236 | the count of F-51: 0
X and the labels share their stamps | a rate that falls by 0.2 % over the recording, window 0.05 s | the call warns for 3215 of 20015 held labels | the count of F-40: 3215 | the count of F-51: 0
three signals | X, W and the labels share stamps whose rate falls by 0.2 %, window 0.01 s | the call warns for 3236 of 20019 held labels | the count of F-40: 3236 | the count of F-51: 0
the labels twice as fast as X on its clock | X has every second stamp of the labels, with a rate that falls by 0.2 %, window 0.05 s | the call warns for 3215 of 20015 held labels | the count of F-40: 3215 | the count of F-51: 1859
X and the labels share their stamps: 14 calls | the call warns in 8 | the count of F-40 is above 0 in 8 | the count of F-51 is above 0 in 0
three signals: 2 calls | the call warns in 2 | the count of F-40 is above 0 in 2 | the count of F-51 is above 0 in 1
58 calls | the number in the warning is the count of F-40 in 58 | it is the count of F-51 in 48
each interval is 10 ms with a noise of 1 %, window of 1 sample | clock: 20000 of 20000 rows, the call warns for 927 of 20000 labels | timestamps: 7201 of 19906 rows, no warning
each interval is 10 ms with a noise of 1 %, window of 5 samples | clock: 4000 of 4000 rows, the call warns for 927 of 20000 labels | timestamps: 1399 of 4000 rows, no warning
each interval is 10 ms with a noise of 2 %, window of 1 sample | clock: 19995 of 19995 rows, the call warns for 2128 of 19995 labels | timestamps: 9402 of 19838 rows, no warning
each interval is 10 ms with a noise of 2 %, window of 5 samples | clock: 3999 of 3999 rows, the call warns for 2132 of 19995 labels | timestamps: 1813 of 3999 rows, no warning
a rate that falls by 0.04 % over the recording, window of 1 sample | clock: 20003 of 20003 rows, the call warns for 1137 of 20003 labels | timestamps: 10288 of 20000 rows, no warning
a rate that falls by 0.04 % over the recording, window of 5 samples | clock: 4000 of 4000 rows, the call warns for 1140 of 20000 labels | timestamps: 2001 of 4000 rows, no warning
a rate that falls by 0.2 % over the recording, window of 1 sample | clock: 20019 of 20019 rows, the call warns for 3236 of 20019 labels | timestamps: 8263 of 20000 rows, no warning
a rate that falls by 0.2 % over the recording, window of 5 samples | clock: 4003 of 4003 rows, the call warns for 3215 of 20015 labels | timestamps: 1591 of 4003 rows, no warning
"""
import re
import sys
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi.data.grid import _fitted_clock, nearest_samples, sample_clock, samples_in, slotted_samples, stretches

RATE, P, N, K = 100.0, 0.01, 20000, 50
BEFORE, AFTER = 0.8, 0.7                     # the two bounds of the count of F-40, in slots


def clock_of(stamps):
    """The period of a signal, the stretch of each sample and the time of each sample on the clock of its stretch."""
    period = sample_clock(len(stamps), stamps)[1]
    stretch = stretches(stamps, period, 1.5)
    return period, stretch, _fitted_clock(stamps, stretch, period)


def warned(caught):
    """The two numbers of the warning that names reading_method, or None."""
    said = [str(w.message) for w in caught if 'reading_method' in str(w.message)]
    return re.match(r"(\d+) of the (\d+) labels", said[0]).groups() if said else None


def counts(others, label_stamps, window):
    """The number in the warning of the call, the count of F-40 and the count of F-51, with the held labels. ``others``
    lists the time stamps of the continuous signals of the call. The first one is X."""
    values = np.arange(len(label_stamps)) % 7
    signals = {name: nmi.Continuous(np.zeros((len(stamps), 1)), timestamps=stamps) for name, stamps in zip('xwv', others)}
    signals = {'x': signals.pop('x'), 'y': nmi.Categorical(values, timestamps=label_stamps), **signals}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rows = nmi.data.create_dataset(signals, window_size=window)
    said = warned(caught)
    starts = np.asarray(rows.window_times, dtype=float)
    period, stretch, clock = clock_of(label_stamps)
    window_of, slot, sample = slotted_samples(label_stamps, starts, samples_in(window, period), period, stretch, clock,
                                              window_size=window)
    length = min(period, window)                                              # one slot
    away = label_stamps[sample] - (starts[window_of] + slot * period)
    far = (away < -BEFORE * length) | (away > AFTER * length)
    of_f40 = int(far.sum())
    # The sample that each other signal holds at the place of the slot: the first sample of its window and the samples
    # after it. A label with the time stamp of that sample in every other signal is not counted.
    shared = np.ones(len(sample), dtype=bool)
    for stamps in others:
        p, s, c = clock_of(stamps)
        head, hit = nearest_samples(stamps, starts, p, s, c)
        at = head[window_of] + np.clip(np.rint(slot * period / p).astype(int), 0, samples_in(window, p) - 1)
        there = hit[window_of] & (at < len(stamps))
        at = np.clip(at, 0, len(stamps) - 1)
        there &= s[at] == s[np.clip(head[window_of], 0, len(stamps) - 1)]
        shared &= there & (np.abs(label_stamps[sample] - stamps[at]) <= 1e-6 * period)
    return (int(said[0]) if said else 0), of_f40, int((far & ~shared).sum()), len(sample)


def the_shared_stamps():
    """The seven kinds of time stamps of part 1 of labels_beside_their_samples.py."""
    rng = np.random.default_rng(5)
    k = np.arange(N)
    return [("a regular clock at 100 Hz", k * P),
            ("100 Hz with a jitter of 5 % of a period", k * P + rng.normal(0, 0.05 * P, N)),
            ("100.02 Hz with a jitter of 1 % of a period", k / 100.02 + rng.normal(0, 0.01 / 100.02, N)),
            ("each interval is 10 ms with a noise of 1 %", np.concatenate([[0.0], np.cumsum(P * (1 + rng.normal(0, 0.01, N - 1)))])),
            ("each interval is 10 ms with a noise of 2 %", np.concatenate([[0.0], np.cumsum(P * (1 + rng.normal(0, 0.02, N - 1)))])),
            ("a rate that falls by 0.04 % over the recording", P * k * (1 + 2e-4 * k / N)),
            ("a rate that falls by 0.2 % over the recording", P * k * (1 + 1e-3 * k / N))]


def part_1():
    print("Part 1 | the number in the warning of the call, the count of F-40 by hand and the count of F-51 by hand")
    rng = np.random.default_rng(5)
    k = np.arange(N)
    x = k / RATE + rng.normal(0, 0.0002, N)
    lines = []

    def case(group, name, x_stamps, label_stamps, window, also=()):
        said, of_f40, of_f51, held = counts([x_stamps, *also], label_stamps, window)
        lines.append((group, said, of_f40, of_f51))
        print(f"{group} | {name}, window {window:g} s | the call warns for {said} of {held} held labels | the count of F-40: {of_f40} | "
              f"the count of F-51: {of_f51}", flush=True)

    # The 22 cases on a clock and the 6 cases on no clock of part 4 of labels_under_each_reading.py.
    missing = np.delete(np.arange(N), np.concatenate([np.arange(j, j + 3) for j in range(500, N, 500)]))
    draw = np.random.default_rng(9)
    on_a_clock = [("the stamps of X", x.copy())]
    on_a_clock += [(f"a second clock {d:+g} periods off", (np.arange(N) + d) / RATE + rng.normal(0, 0.0002, N)) for d in (-0.5, -0.3, 0.3, 0.44, 0.46)]
    on_a_clock += [("a clock at 100.02 Hz", np.arange(N) / 100.02 + rng.normal(0, 0.0002, N)), ("the stamps of X with 3 labels missing in every 500", x[missing]),
                   ("a clock with a jitter of 5 % of a period", np.arange(N) / RATE + rng.normal(0, 0.0005, N))]
    for window in (0.5, 0.01):
        for name, stamps in on_a_clock:
            case("labels on a clock", name, x, stamps, window)
    slow = np.arange(100) * 2.0 + 0.15 + draw.normal(0, 0.002, 100)
    case("labels on a clock", "a clock at 30 Hz", x, np.arange(6000) / 30.0 + rng.normal(0, 0.0006, 6000), 0.5)
    case("labels on a clock", "a clock at 40 Hz", x, np.arange(8000) / 40.0 + rng.normal(0, 0.0005, 8000), 0.0625)
    case("labels on a clock", "one label every 2 s", x, slow, 0.5)
    case("labels on a clock", "one label every 2 s", x, slow, 3.0)
    trials = np.cumsum(draw.uniform(1.0, 3.0, 100))
    events = np.sort(draw.uniform(0, 200.0, 666))
    case("labels on no clock", "a clock at 10 Hz with one more label a third of a period after another", x,
         np.sort(np.concatenate([np.arange(2000) / 10.0, [50.033]])), 0.5)
    case("labels on no clock", "one label every 0.3 s with a jitter of 20 % of a period", x, np.sort(np.arange(0.05, 200.0, 0.3) + draw.normal(0, 0.06, 667)), 0.5)
    case("labels on no clock", "one label every 1 to 3 s", x, trials, 0.5)
    case("labels on no clock", "one label every 1 to 3 s", x, trials, 3.0)
    case("labels on no clock", "labels at random times, about one every 0.3 s", x, events, 0.5)
    case("labels on no clock", "labels at random times, about one every 0.3 s", x, events, 1.0)
    # X and the labels share their time stamps: the 14 calls of part 1 of labels_beside_their_samples.py.
    shared = the_shared_stamps()
    for name, stamps in shared:
        for window in (0.01, 0.05):
            case("X and the labels share their stamps", name, stamps, stamps, window)
    # Two clocks, of which one or both drift.
    drift, wander = shared[6][1], shared[4][1]
    case("three signals", "X on a regular clock, the labels and W share stamps whose rate falls by 0.2 %", k * P, drift, 0.01, also=[drift])
    case("three signals", "X, W and the labels share stamps whose rate falls by 0.2 %", drift, drift, 0.01, also=[drift])
    case("the labels twice as fast as X on its clock", "X has every second stamp of the labels, with a rate that falls by 0.2 %", drift[::2], drift, 0.05)
    case("the labels 0.3 periods after X on its clock", "both with a rate that falls by 0.2 %", drift, drift + 0.3 * P, 0.05)
    case("the labels 0.3 periods after X on its clock", "both with a noise of 2 % in each interval", wander, wander + 0.3 * P, 0.05)
    case("the labels alone on a clock that drifts", "X on a regular clock, the labels with a rate that falls by 0.2 %", x, drift, 0.05)
    case("the labels alone on a clock that drifts", "X on a regular clock, the labels with a noise of 2 % in each interval", x, wander, 0.05)
    case("X alone on a clock that drifts", "X with a rate that falls by 0.2 %, the labels on a regular clock", drift, k * P, 0.05)
    case("labels on no clock beside an X that drifts", "X with a rate that falls by 0.2 %, labels at random times", drift, events, 0.5)
    case("labels on no clock beside an X that drifts", "X with a rate that falls by 0.2 %, one label every 1 to 3 s", drift, trials, 0.5)
    # One label about every 2 s, slower than the window.
    jitter, walk = np.random.default_rng(7), np.random.default_rng(13)
    for share in (0.05, 0.1, 0.2):
        case("slow labels", f"one label every 2 s with a jitter of {share:.0%} of a period", x, np.arange(100) * 2.0 + 0.15 + jitter.normal(0, share * 2.0, 100), 0.5)
    for low, high in ((1.9, 2.1), (1.8, 2.2), (1.5, 2.5)):
        case("slow labels", f"each interval drawn from {low:g} to {high:g} s", x, np.cumsum(walk.uniform(low, high, 99)), 0.5)
    groups = {}
    for group, said, of_f40, of_f51 in lines:
        g = groups.setdefault(group, [0, 0, 0, 0])
        g[0] += 1
        g[1] += said > 0
        g[2] += of_f40 > 0
        g[3] += of_f51 > 0
    for group, (n, said, of_f40, of_f51) in groups.items():
        print(f"{group}: {n} calls | the call warns in {said} | the count of F-40 is above 0 in {of_f40} | the count of F-51 is above 0 in {of_f51}")
    print(f"{len(lines)} calls | the number in the warning is the count of F-40 in {sum(s == a for _, s, a, _ in lines)} | "
          f"it is the count of F-51 in {sum(s == b for _, s, _, b in lines)}")


def part_2():
    print("Part 2 | X and the labels share their time stamps: the rows that hold the labels of the samples of X, under each reading")
    shared = [(name, stamps, stamps) for name, stamps in the_shared_stamps()]
    drift = shared[6][1]
    # The last two lines give the labels the stamps of X plus 0.3 periods. Label i then belongs to sample i of X.
    shared.append(("the labels 0.3 periods after X, both with a rate that falls by 0.2 %", drift, drift + 0.3 * P))
    for name, stamps, label_stamps in shared:
        for window, words in ((0.01, "1 sample"), (0.05, "5 samples")):
            line = f"{name}, window of {words}"
            for reading in ('clock', 'timestamps'):
                x = nmi.Continuous(np.arange(N, dtype=float)[:, None], timestamps=stamps)
                y = nmi.Categorical(np.arange(N) % K, timestamps=label_stamps, encoding_method='full_trajectory', reading_method=reading)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    rows = nmi.data.create_dataset(x, y, window_size=window)
                said = warned(caught)
                samples = np.rint(np.asarray(rows.stream('x').data)[:, 0, :]).astype(int)
                data = np.asarray(rows.stream('y').data)[:, 0, :]
                slots = data.reshape(len(data), -1, K)
                right = (slots == np.eye(K, dtype=np.float32)[samples[:, :slots.shape[1]] % K]).all(axis=(1, 2))
                line += (f" | {reading}: {int(right.sum())} of {len(right)} rows, "
                         + (f"the call warns for {said[0]} of {said[1]} labels" if said else "no warning"))
            print(line, flush=True)


def part_3():
    print("Part 3 | nmi.mi under each reading. A row that holds the right label carries 1 bit")
    rng = np.random.default_rng(11)
    k = np.arange(N)
    values = rng.normal(size=N)
    shared = [("a regular clock at 100 Hz", k * P),
              ("each interval is 10 ms with a noise of 2 %", np.concatenate([[0.0], np.cumsum(P * (1 + rng.normal(0, 0.02, N - 1)))])),
              ("a rate that falls by 0.2 % over the recording", P * k * (1 + 1e-3 * k / N))]
    for name, stamps in shared:
        line = f"X and its sign share their stamps, {name}, window 0.01 s"
        for reading in ('clock', 'timestamps'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                result = nmi.mi(nmi.Continuous(values[:, None], timestamps=stamps),
                                nmi.Categorical((values > 0).astype(int), timestamps=stamps, reading_method=reading), window_size=0.01,
                                training=nmi.Training(max_epochs=40, patience=10), seed=0, show_progress=False, verbose=False)
            row = result.repeats.iloc[0]
            line += f" | {reading}: {result.estimate:.2f} bits on {int(row['n_windows_retained'])} of {int(row['n_windows_built'])} windows"
        print(line, flush=True)
    window, every, n_labels = 0.5, 2.0, 1500
    n = int(n_labels * every * RATE)
    training = nmi.Training(max_epochs=40, patience=10, use_random_window_offset=False)
    kinds = [(f"a jitter of {share:.1%} of a period", lambda r, share=share: np.arange(n_labels) * every + r.normal(0, share * every, n_labels))
             for share in (0.001, 0.05, 0.1, 0.2)]
    kinds += [(f"each interval drawn from {low:g} to {high:g} s",
               lambda r, low=low, high=high: np.concatenate([[0.0], np.cumsum(r.uniform(low, high, n_labels - 1))]))
              for low, high in ((1.9, 2.1), (1.8, 2.2), (1.5, 2.5))]
    for place, x_starts in (("on the start of a window", 0.0), ("0.15 s after the start of a window", 0.4)):
        for name, make in kinds:
            rng = np.random.default_rng(4)
            clean = x_starts + np.arange(n) / RATE
            t = clean + rng.normal(0, 0.0002, n)
            stamps = np.sort(0.05 + make(rng))
            stamps = stamps[stamps < clean[-1] - 1.0]
            labels = rng.integers(0, 2, len(stamps))
            x = rng.normal(size=n)
            for stamp, label in zip(stamps, labels):
                a, b = np.searchsorted(clean, [stamp, stamp + 0.3])
                x[a:b] += 0.5 * (2 * label - 1)
            signal = nmi.Continuous(x[:, None], timestamps=t)
            period = sample_clock(len(stamps), stamps)[1]
            line = f"slow labels {place}, {name}"
            for reading in ('clock', 'timestamps'):
                # The labels that each window holds, with a number for each label.
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    rows = nmi.data.create_dataset(signal, nmi.Categorical(np.arange(len(stamps)), timestamps=stamps, encoding_method='full_trajectory',
                                                                             reading_method=reading), window_size=window)
                said = warned(caught)
                held = np.asarray(rows.stream('y').data)[:, 0, :].argmax(1)
                away = stamps[held] - np.asarray(rows.window_times)
                wide = int(((away < -(0.55 * window + 0.25 * period)) | (away > 0.45 * window + 0.25 * period)).sum())
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    result = nmi.mi(signal, nmi.Categorical(labels, timestamps=stamps, reading_method=reading), window_size=window, training=training,
                                    seed=0, show_progress=False, verbose=False)
                if reading == 'clock':
                    line += (f" | clock: {result.estimate:.2f} bits, the call warns for {said[0] if said else 0} of {len(held)} labels, "
                             f"{wide} with a quarter of a period")
                else:
                    line += f" | timestamps: {result.estimate:.2f} bits"
            print(line, flush=True)


if __name__ == '__main__':
    parts = {'1': part_1, '2': part_2, '3': part_3}
    for number in (sys.argv[1:] or list(parts)):
        parts[number]()
