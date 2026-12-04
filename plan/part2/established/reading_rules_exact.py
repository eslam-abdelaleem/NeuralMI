"""Two ways to read a continuous stream between its samples, compared with exact numbers.

The owner asked on 4 Dec 2026 for a comparison of the reading of today with the reading that the
plan suggested, before one of them becomes the default.

    today     each value of a window lies on the straight line between the two samples around
              its time (`numpy.interp`, data/temporal.py, `move_data_to_windows`)
    nearest   a window is a run of recorded samples that follow each other, and the run starts
              at the sample nearest to the start of the window, the earlier one at a tie
    previous  the same run, started at the last sample before the start of the window

The model has an exact answer, so no estimator and no training enters a number. X and Y see one
signal z with variance 1. Each recorded sample is z at its time plus white noise. Everything is
Gaussian, so the information between two groups of values follows from their covariance. Time is
counted in sample periods. The signal is `smooth` (covariance exp(-d^2 / 2 l^2)) or `rough`
(covariance exp(-|d| / l)). It changes over l periods.

The yardstick of parts 1 and 4 is a recording of both streams on the clock of the window, the
reading that only a simulation has. It is one choice of the right value. A value on the line is a
weighted mean of two samples, so it has less noise than a sample, and the information above the
yardstick is information that the two samples have. The nearest sample is a recorded value that
was taken up to half a period away from the time that the window asks for.

Run `python plan/part2/established/reading_rules_exact.py` for the tables below (about 15 seconds), and
add `--all` for every combination (about 90 seconds). An independent reader checked the formulas and
reproduced the first version of the tables on 4 Dec 2026. Parts 1 b), 1 c), 3 b) and 4 b) and the
noise variance 0.01 answer the gaps that the reader found. `--check` compares one case of each of
these four parts with a simulation.

Result on 4 Dec 2026 (commit 3696ca1):

Part 1. Two clocks: the information between a window of X and a window of Y, as a deviation in %
        from a recording of both streams on the clock of the window. Each cell is the mean over
        the phase between the clocks, with the lowest and the highest value over the phase.
  a) Y is recorded on the clock of the window, and X is read off it.
        noise  signal  over  values per   exact |         today          |        nearest         | previous
     variance                    window    bits |   mean  lowest highest |   mean  lowest highest |     mean
            1  smooth    10           1   0.208 |   +25.3    +2.9  +40.7 |    -0.1    -0.3   -0.0 |     -0.4
            1  smooth    10           5   0.850 |    +3.1    +0.3   +5.7 |    -0.1    -0.3   -0.0 |     -0.5
            1  smooth    10          15   1.867 |    +1.3    +0.1   +2.4 |    -0.1    -0.1   -0.0 |     -0.2
            1  smooth    10          50   5.380 |    +0.4    +0.0   +0.8 |    -0.0    -0.0   -0.0 |     -0.1
            1  smooth     2           1   0.208 |   +22.9    +2.6  +37.0 |    -2.3    -6.3   -0.0 |     -8.8
            1  smooth     2           5   0.960 |    +3.9    +0.4   +6.9 |    -0.7    -1.9   -0.0 |     -2.8
            1  smooth     2          15   2.810 |    +1.4    +0.1   +2.5 |    -0.2    -0.7   -0.0 |     -0.9
            1  smooth     2          50   9.283 |    +0.4    +0.0   +0.7 |    -0.1    -0.2   -0.0 |     -0.3
            1   rough     2           1   0.208 |    -5.9    -7.9   -1.1 |   -23.6   -41.3   -2.8 |    -39.7
            1   rough     2           5   0.969 |   -14.5   -21.1   -2.2 |   -17.9   -27.9   -2.6 |    -21.5
            1   rough     2          15   2.846 |   -15.9   -23.3   -2.4 |   -17.0   -25.7   -2.5 |    -18.3
            1   rough     2          50   9.416 |   -16.4   -24.2   -2.5 |   -16.7   -24.9   -2.5 |    -17.1
          0.1  smooth    10           1   1.263 |    +9.4    +1.2  +14.6 |    -0.2    -0.6   -0.0 |     -0.9
          0.1  smooth    10           5   2.529 |    +2.5    +0.3   +4.4 |    -0.2    -0.5   -0.0 |     -0.8
          0.1  smooth    10          15   5.076 |    +1.1    +0.1   +2.1 |    -0.1    -0.2   -0.0 |     -0.3
          0.1  smooth    10          50  13.462 |    +0.4    +0.0   +0.8 |    -0.0    -0.1   -0.0 |     -0.1
          0.1  smooth     2           1   1.263 |    +8.3    +1.1  +12.9 |    -5.1   -13.2   -0.0 |    -16.4
          0.1  smooth     2           5   4.002 |    +3.0    +0.3   +5.2 |    -1.0    -2.8   -0.0 |     -3.7
          0.1  smooth     2          15  10.846 |    +1.1    +0.1   +2.0 |    -0.4    -1.0   -0.0 |     -1.4
          0.1  smooth     2          50  34.803 |    +0.4    +0.0   +0.6 |    -0.1    -0.3   -0.0 |     -0.4
          0.1   rough     2           1   1.263 |   -29.1   -40.6   -5.6 |   -37.8   -58.8   -6.3 |    -54.4
          0.1   rough     2           5   5.389 |   -35.5   -49.4   -6.9 |   -37.5   -53.6   -7.1 |    -41.4
          0.1   rough     2          15  15.698 |   -36.8   -51.2   -7.2 |   -37.5   -52.6   -7.2 |    -38.8
          0.1   rough     2          50  51.780 |   -37.3   -51.8   -7.3 |   -37.5   -52.3   -7.3 |    -37.9
         0.01  smooth    10           1   2.833 |    +4.7    +0.6   +7.2 |    -1.0    -2.7   -0.0 |     -3.7
         0.01  smooth    10           5   5.216 |    +2.1    +0.2   +3.6 |    -0.2    -0.6   -0.0 |     -0.9
         0.01  smooth    10          15   9.694 |    +1.0    +0.1   +1.8 |    -0.1    -0.3   -0.0 |     -0.4
         0.01  smooth    10          50  24.445 |    +0.4    +0.0   +0.7 |    -0.0    -0.1   -0.0 |     -0.1
         0.01  smooth     2           1   2.833 |    +2.7    +0.5   +3.7 |   -15.4   -33.5   -0.2 |    -33.0
         0.01  smooth     2           5   9.020 |    +2.1    +0.3   +3.4 |    -1.6    -4.0   -0.0 |     -5.0
         0.01  smooth     2          15  23.501 |    +0.8    +0.1   +1.4 |    -0.6    -1.5   -0.0 |     -1.9
         0.01  smooth     2          50  74.179 |    +0.3    +0.0   +0.4 |    -0.2    -0.5   -0.0 |     -0.6
         0.01   rough     2           1   2.833 |   -53.2   -65.3  -20.0 |   -58.1   -76.0  -20.4 |    -70.9
         0.01   rough     2           5  12.889 |   -58.5   -71.9  -22.1 |   -59.6   -74.3  -22.2 |    -62.4
         0.01   rough     2          15  38.030 |   -59.5   -73.2  -22.5 |   -59.9   -74.0  -22.5 |    -60.9
         0.01   rough     2          50 126.022 |   -59.9   -73.6  -22.6 |   -60.0   -73.8  -22.6 |    -60.3
     Check by simulation (400000 windows of 5 values, smooth signal over 10 periods, noise
     variance 1): bits from the simulated windows, and bits from the formula.
       phase |      ideal      |      today      |     nearest     |    previous    
        0.50 | 0.8493  0.8502  | 0.8983  0.8989  | 0.8468  0.8470  | 0.8491  0.8470 
        0.70 | 0.8534  0.8502  | 0.8822  0.8813  | 0.8491  0.8490  | 0.8421  0.8441 
  b) As a), and Y sees the signal half a sample period after X.
        noise  signal  over  values per   exact |         today          |        nearest         |
     variance                    window    bits |   mean  lowest highest |   mean  lowest highest |
            1  smooth    10           1   0.207 |   +25.3    +2.9  +40.6 |    -0.1    -0.8   +0.3 |
            1  smooth    10          15   1.864 |    +1.3    +0.1   +2.4 |    -0.1    -0.4   +0.2 |
            1   rough     2           1   0.119 |   +35.5    +1.2  +72.6 |    +5.5   -39.8  +70.0 |
            1   rough     2          15   2.111 |   +11.8    +0.1  +31.4 |   +10.2    -0.1  +31.4 |
          0.1  smooth    10           1   1.255 |    +9.3    +1.2  +14.5 |    -0.2    -1.9   +0.7 |
          0.1  smooth    10          15   5.066 |    +1.1    +0.1   +2.1 |    -0.1    -0.6   +0.2 |
          0.1   rough     2           1   0.502 |   +29.0    -0.2  +66.7 |   +14.7   -46.3 +135.8 |
          0.1   rough     2          15   7.405 |   +30.5    +0.2  +91.6 |   +29.7    -0.1  +96.7 |
  c) Both streams are read off the clock of the window. `two clocks`: each stream has a phase of
     its own. `one clock`: the two streams share their clock, and the windows start between its
     samples.
        noise  signal  over  values per   exact |   two clocks: today    |  two clocks: nearest   |  one clock: mean 
     variance                    window    bits |   mean  lowest highest |   mean  lowest highest |   today   nearest
            1  smooth    10           1   0.208 |   +58.8    +5.9 +103.4 |    -0.2    -1.0   +0.0 |   +61.0      +0.0
            1  smooth    10          15   1.867 |    +2.7    +0.3   +5.1 |    -0.1    -0.6   +0.0 |    +2.7      +0.0
            1  smooth     2           1   0.208 |   +52.7    +5.2  +92.9 |    -4.5   -22.6   +0.0 |   +54.6      +0.0
            1  smooth     2          15   2.810 |    +3.1    +0.3   +6.2 |    -0.5    -2.5   +0.0 |    +3.2      -0.0
            1   rough     2           1   0.208 |   +14.6    -6.0  +65.8 |   -28.8   -64.7   +0.0 |   +38.4      +0.0
            1   rough     2          15   2.846 |   -14.6   -23.2   +5.2 |   -17.4   -25.9   +0.0 |    +2.6      -0.0
          0.1  smooth    10           1   1.263 |   +21.2    +2.5  +35.4 |    -0.4    -2.4   +0.0 |   +21.8      +0.0
          0.1  smooth    10          15   5.076 |    +2.4    +0.2   +4.6 |    -0.1    -0.8   +0.0 |    +2.4      +0.0
          0.1  smooth     2           1   1.263 |   +19.2    +2.2  +32.3 |    -9.0   -38.5   +0.0 |   +19.8      +0.0
          0.1  smooth     2          15  10.846 |    +2.8    +0.3   +5.9 |    -0.7    -3.5   +0.0 |    +3.0      +0.0
          0.1   rough     2           1   1.263 |   -20.8   -39.4  +24.0 |   -42.8   -78.0   +0.0 |   +14.5      +0.0
          0.1   rough     2          15  15.698 |   -36.1   -51.2   +3.1 |   -37.7   -52.8   +0.0 |    +1.4      +0.0
         0.01  smooth    10           1   2.833 |   +10.5    +1.2  +17.3 |    -1.9    -9.4   +0.0 |   +10.8      +0.0
         0.01  smooth    10          15   9.694 |    +2.1    +0.2   +4.2 |    -0.2    -1.0   +0.0 |    +2.2      -0.0
         0.01  smooth     2           1   2.833 |    +8.8    +1.1  +15.9 |   -21.4   -61.2   +0.0 |    +9.8      +0.0
         0.01  smooth     2          15  23.501 |    +2.5    +0.2   +5.8 |    -1.0    -4.4   +0.0 |    +2.8      +0.0
         0.01   rough     2           1   2.833 |   -48.3   -64.7  +11.9 |   -61.0   -87.9   +0.0 |    +7.2      +0.0
         0.01   rough     2          15  38.030 |   -58.5   -73.2   +1.6 |   -59.4   -74.1   +0.0 |    +0.7      -0.0

Part 2. Rows of one value in time order, as a quantity over time builds them. X has the rate of
        the grid and is read `phase` periods off it.
  a) X is white noise. Its active information storage is 0 bits.
      history   phase |   today   nearest  previous
            1    0.25 |   0.068     0.000     0.000
            1    0.50 |   0.208     0.000     0.000
            3    0.25 |   0.076     0.000     0.000
            3    0.50 |   0.339     0.000     0.000
           10    0.25 |   0.076     0.000     0.000
           10    0.50 |   0.437     0.000     0.000
  b) X and Y see one signal, Y one period later, each with white noise. History of 3 rows. Bits,
     with the mean over the phase for the three readings.
      noise    signal    over |   quantity   on the grid   today   nearest  previous
          1    smooth      10 |   AIS of X         0.322   0.631     0.322     0.322
          1    smooth      10 |    TE X->Y         0.070   0.076     0.070     0.066
          1    smooth      10 |    TE Y->X         0.051   0.039     0.051     0.056
          1     rough       2 |   AIS of X         0.078   0.308     0.078     0.078
          1     rough       2 |    TE X->Y         0.166   0.142     0.128     0.078
          1     rough       2 |    TE Y->X         0.003   0.002     0.003     0.010
        0.1    smooth      10 |   AIS of X         1.374   1.774     1.374     1.374
        0.1    smooth      10 |    TE X->Y         0.164   0.180     0.163     0.129
        0.1    smooth      10 |    TE Y->X         0.040   0.032     0.041     0.064
        0.1     rough       2 |   AIS of X         0.263   0.567     0.263     0.263
        0.1     rough       2 |    TE X->Y         1.017   0.639     0.586     0.322
        0.1     rough       2 |    TE Y->X         0.000   0.002     0.000     0.003

Part 3. Missing samples in a window of X, with a complete window of Y. `line` is the reading of
        today: a missing value lies on the straight line between the two samples around it.
  a) A hole in the middle of the window. Information in % of a complete window. Noise variance 1.
     `slip` is a run of recorded samples that continues after the hole, so its later samples are late.
      noise   signal    over  values per   missing |    line    slip
          1   smooth      10          15         1 |    98.5   100.9
          1   smooth      10          15         7 |    82.7    91.2
          1   smooth      10          15        12 |    49.8    63.9
          1   smooth      10          50         1 |    99.5   100.3
          1   smooth      10          50        25 |    65.3    68.1
          1   smooth      10          50        40 |    36.3    39.8
          1    rough       2          15         1 |    95.2    95.9
          1    rough       2          15         7 |    56.6    57.5
          1    rough       2          15        12 |    23.4    24.3
          1    rough       2          50         1 |    98.5    98.8
          1    rough       2          50        25 |    51.0    51.3
          1    rough       2          50        40 |    21.1    21.4
  b) Each sample of X is missing with the given probability, on its own. `line`: the information of
     a window in % of a complete window, mean over 300 draws of the missing samples. Every window
     is kept. `complete windows`: the share of the windows without a missing sample, the windows
     that a reading of recorded samples keeps.
      missing  noise   signal    over  values per |    line  complete windows
           1%      1   smooth      10           5 |    99.7             95.1%
           1%      1   smooth      10          15 |    99.8             86.0%
           1%      1   smooth      10          50 |    99.8             60.5%
           1%      1    rough       2           5 |    99.4             95.1%
           1%      1    rough       2          15 |    99.2             86.0%
           1%      1    rough       2          50 |    99.2             60.5%
           5%      1   smooth      10           5 |    98.8             77.4%
           5%      1   smooth      10          15 |    98.8             46.3%
           5%      1   smooth      10          50 |    98.7              7.7%
           5%      1    rough       2           5 |    96.7             77.4%
           5%      1    rough       2          15 |    96.4             46.3%
           5%      1    rough       2          50 |    96.3              7.7%
          20%      1   smooth      10           5 |    94.4             32.8%
          20%      1   smooth      10          15 |    95.0              3.5%
          20%      1   smooth      10          50 |    94.1              0.0%
          20%      1    rough       2           5 |    85.3             32.8%
          20%      1    rough       2          15 |    84.8              3.5%
          20%      1    rough       2          50 |    84.7              0.0%
     The share of complete windows for longer windows:
      missing |   50 values  200 values  500 values
         0.1% |       95.1%       81.9%       60.6%
         1.0% |       60.5%       13.4%        0.7%
         5.0% |        7.7%        0.0%        0.0%

Part 4. One clock with jitter: each time stamp is off by up to `jitter` periods. Deviation in %
        from a recording without jitter, mean over 400 draws. `samples` reads the recorded samples
        as they are.
  a) The samples were taken at the times of their stamps.
     jitter   noise    signal    over  values per |   today   samples
       0.05       1    smooth      10           1 |    +2.7      -0.0
       0.05       1    smooth      10          15 |    +0.1      -0.0
       0.05       1     rough       2           1 |    -1.1      -2.7
       0.05       1     rough       2          15 |    -2.4      -2.5
       0.05     0.1    smooth      10           1 |    +1.1      -0.0
       0.05     0.1    smooth      10          15 |    +0.1      +0.0
       0.05     0.1     rough       2           1 |    -5.8      -6.3
       0.05     0.1     rough       2          15 |    -7.0      -7.1
       0.20       1    smooth      10           1 |   +10.5      -0.0
       0.20       1    smooth      10          15 |    +0.5      +0.0
       0.20       1     rough       2           1 |    -4.7     -10.8
       0.20       1     rough       2          15 |    -8.8      -9.3
       0.20     0.1    smooth      10           1 |    +4.3      -0.0
       0.20     0.1    smooth      10          15 |    +0.4      +0.0
       0.20     0.1     rough       2           1 |   -17.7     -20.2
       0.20     0.1     rough       2          15 |   -22.3     -22.3
  b) The samples were taken on a regular clock, and the stamps are wrong.
     jitter   noise    signal    over  values per |   today   samples
       0.05       1    smooth      10           1 |    +2.7      +0.0
       0.05       1    smooth      10          15 |    +0.1      +0.0
       0.05       1     rough       2           1 |    +1.7      +0.0
       0.05       1     rough       2          15 |    +0.1      +0.0
       0.05     0.1    smooth      10           1 |    +1.1      +0.0
       0.05     0.1    smooth      10          15 |    +0.1      +0.0
       0.05     0.1     rough       2           1 |    +0.6      +0.0
       0.05     0.1     rough       2          15 |    +0.0      +0.0
       0.20       1    smooth      10           1 |   +10.6      +0.0
       0.20       1    smooth      10          15 |    +0.5      +0.0
       0.20       1     rough       2           1 |    +5.5      +0.0
       0.20       1     rough       2          15 |    +0.4      +0.0
       0.20     0.1    smooth      10           1 |    +4.3      +0.0
       0.20     0.1    smooth      10          15 |    +0.4      +0.0
       0.20     0.1     rough       2           1 |    +0.6      +0.0
       0.20     0.1     rough       2          15 |    +0.1      +0.0

Result of `--check` on 4 Dec 2026:

Check by simulation (400000 draws for each line): bits from the simulated windows, and bits from the formula.
  1 c) 1 value, the phases 0.3 and 0.7: today 0.3684  0.3684, nearest 0.2066  0.2067
  1 c) 5 values, the phases 0.3 and 0.7: today 0.9145  0.9149, nearest 0.8455  0.8457
  1 b) 1 value, rough signal, the phase 0.5: today 0.2046  0.2052, nearest 0.2081  0.2075
  3 b) 5 values, the sample of the first slot is missing: 0.8503  0.8494
  4 b) 5 values, one draw of the errors of the stamps: 0.8535  0.8526

What the numbers say.

1. The line changes how noisy a value is, and the nearest sample changes when it was taken.
2. With 15 values or more in a window the two readings agree. Their means differ by at most 1.6
   points in every combination of part 1 a), and by at most 3.6 points when both streams are read
   off the clock (part 1 c), also with `--all`.
3. With one value in a window neither reading is closer everywhere. In part 1 a) the line is
   closer in 13 of the 24 combinations of `--all`, and the nearest sample in 11. Three cases show
   what decides.
   A signal that moves little between two samples: the line is 5 to 25 % too high, because it
   lowers the noise, and the nearest sample is within 1 %.
   A smooth signal that moves between two samples, with little noise: the line is 3 % too high.
   The nearest sample is 15 % too low on average and 34 % too low at a phase near half a period.
   A rough signal that changes over two sample periods: both readings are too low, because the
   recording is too slow for the signal, and the line is 5 to 18 points closer.
4. In part 1 a) the nearest sample reads no combination above the yardstick, at any phase, and the
   line reads up to 41 % above it. This is true only while both streams see the signal at the
   same time. With a delay of half a period (part 1 b) both readings lie above or below the
   yardstick, and the phase decides.
5. When both streams are read off the clock of the window (part 1 c), the excess of the line about
   doubles, to 59 % for a slow signal with noise variance 1. When the two streams share one clock
   and the windows start between its samples, the nearest sample gives the exact value in every
   row, and the line is 2 to 61 % too high for rows of one value.
6. In time order the line makes two neighbouring rows share a sample (part 2). White noise then
   has a storage of up to 0.44 bits, where the truth is 0, and the storage of a signal is 1.2 to
   4 times the value on the grid. The run of samples gives the exact storage. The transfer
   entropy from X to Y is between 60 % too low and 11 % too high with the line, and between 63 %
   too low and exact with the nearest sample. In the direction without a link the nearest sample
   is within 0.007 bits of the value on the grid, and the line is within 0.03 bits. Part 2 is
   true for a stream that has the rate of the grid. A slower stream has fewer samples than the
   grid has rows, so no reading gives every row a sample of its own.
7. A line across missing samples loses little information and creates none between a window of
   X and a complete window of Y (part 3). A window with a line is a function of its recorded
   samples. With one value missing it keeps 93 to 100 % of the information of a complete window.
   With 5 % of the samples missing one at a time the windows keep 94 to 100 % on average. A
   reading of recorded samples then keeps 77 % of the windows of 5 values, 46 % of the windows of
   15 and 8 % of the windows of 50. A long hole loses more: 21 to 36 % is left in the table when
   40 of 50 values are missing.
8. Jitter of the sampling times repeats point 3 on a small scale (part 4 a). When the samples
   were taken on a regular clock and only the stamps are wrong (part 4 b), the samples are exact,
   and the line is up to 11 % away for a jitter of 0.2 periods. A jitter of w periods makes
   pauses of up to 1 + 2 w periods, so the rows of `--all` with a jitter of 0.45 contain pauses of
   1.9 periods.

The reading `today` of part 1 is the reading of the library
(`plan/part2/established/reading_rules_library.py`, part 1). That script also measures the cases
that this model does not cover: missing samples in a quantity over time, and an estimator on
windows with missing samples.
"""
import sys

import numpy as np

LOG2 = np.log(2.0)
RULES = ('today', 'nearest', 'previous')
PHASES = (np.arange(20) + 0.5) / 20          # the phase spread evenly, as it is with two rates
ALL = '--all' in sys.argv
SIGNALS = [(k, l) for k in ('smooth', 'rough') for l in (0.5, 2.0, 10.0, 50.0)] if ALL \
    else [('smooth', 10.0), ('smooth', 2.0), ('rough', 2.0)]


def kernel(kind, ell):
    """The covariance of the shared signal z at a distance d, in sample periods. z has variance 1."""
    if kind == 'none':
        return lambda d: 0.0 * np.asarray(d, dtype=float)
    if kind == 'rough':
        return lambda d: np.exp(-np.abs(d) / ell)
    if kind == 'smooth':
        return lambda d: np.exp(-0.5 * (np.asarray(d, dtype=float) / ell) ** 2)
    raise ValueError(kind)


def logdet(m):
    sign, value = np.linalg.slogdet(m)
    if sign <= 0:
        raise ValueError("the covariance is singular")
    return value


def mi_bits(s, a, b):
    """I(A; B) in bits for a Gaussian with covariance s, where a and b list the indices of the groups."""
    a, b = list(a), list(b)
    ab = a + b
    return 0.5 * (logdet(s[np.ix_(a, a)]) + logdet(s[np.ix_(b, b)]) - logdet(s[np.ix_(ab, ab)])) / LOG2


def cmi_bits(s, a, b, c):
    """I(A; B | C) in bits for a Gaussian with covariance s."""
    a, b, c = list(a), list(b), list(c)
    ac, bc, abc = a + c, b + c, a + b + c
    return 0.5 * (logdet(s[np.ix_(ac, ac)]) + logdet(s[np.ix_(bc, bc)])
                  - logdet(s[np.ix_(c, c)]) - logdet(s[np.ix_(abc, abc)])) / LOG2


def joint(tx, a, ty, kern, var_noise, delay=0.0, b=None):
    """Covariance of (a @ x, b @ y), with x = z(tx) + noise and y = z(ty - delay) + noise."""
    tx, ty = np.asarray(tx, dtype=float), np.asarray(ty, dtype=float)
    b = np.eye(len(ty)) if b is None else b
    cxx = kern(tx[:, None] - tx[None, :]) + var_noise * np.eye(len(tx))
    cyy = kern(ty[:, None] - ty[None, :]) + var_noise * np.eye(len(ty))
    cxy = a @ kern(tx[:, None] - ty[None, :] + delay) @ b.T
    return np.block([[a @ cxx @ a.T, cxy], [cxy.T, b @ cyy @ b.T]])


def row_space(a):
    """Rows that span the space of the rows of a. A window with dependent values is an invertible
    function of this basis, so the two have the same information."""
    _, s, vt = np.linalg.svd(a, full_matrices=False)
    return vt[s > 1e-9 * s.max()]


def info_bits(tx, a, ty, kern, var_noise, delay=0.0, b=None):
    """The information between the windows a @ x and b @ y, also when a window has dependent values."""
    a = row_space(a)
    b = np.eye(len(ty)) if b is None else row_space(b)
    s = joint(tx, a, ty, kern, var_noise, delay, b)
    return mi_bits(s, range(len(a)), range(len(a), len(a) + len(b)))


def deviation(values, yardstick):
    """Mean, lowest and highest deviation in % from the yardstick."""
    d = 100 * (np.asarray(values) - yardstick) / yardstick
    return d.mean(), d.min(), d.max()


# ------------------------------------------------------------------------------------------------
# Part 1. Two clocks. A window of n values of a stream starts `phase` periods after one of its samples.
# ------------------------------------------------------------------------------------------------

def reading(rule, n, phase):
    """The times of the samples that a window uses, and the map from those samples to the window.
    Sample j of the stream lies at j - phase, and the window asks for the times 0 to n - 1."""
    if rule == 'ideal':                      # a recording on the clock of the window
        return np.arange(n, dtype=float), np.eye(n)
    if rule == 'previous':
        return np.arange(n) - phase, np.eye(n)
    if rule == 'nearest':                    # at a phase of 0.5 the earlier sample
        first = 0 if phase <= 0.5 else 1
        return np.arange(n) + first - phase, np.eye(n)
    if rule == 'today':
        a = np.zeros((n, n + 1))
        for slot in range(n):
            a[slot, slot], a[slot, slot + 1] = 1.0 - phase, phase
        return np.arange(n + 1) - phase, a
    raise ValueError(rule)


def window_mi(rule, n, phase, kern, var_noise, delay=0.0, rule_y='ideal', phase_y=0.0):
    tx, a = reading(rule, n, phase)
    ty, b = reading(rule_y, n, phase_y)
    return info_bits(tx, a, ty, kern, var_noise, delay, b)


def part_1():
    print("Part 1. Two clocks: the information between a window of X and a window of Y, as a deviation in %")
    print("        from a recording of both streams on the clock of the window. Each cell is the mean over")
    print("        the phase between the clocks, with the lowest and the highest value over the phase.")
    head = (f"     {'noise':>8} {'signal':>7} {'over':>5} {'values per':>11} {'exact':>7} | "
            f"{'today':^22} | {'nearest':^22} |")
    print("  a) Y is recorded on the clock of the window, and X is read off it.")
    print(head + f" {'previous':>8}")
    print(f"     {'variance':>8} {'':>7} {'':>5} {'window':>11} {'bits':>7} | {'mean  lowest highest':>22} | "
          f"{'mean  lowest highest':>22} | {'mean':>8}")
    for var_noise in (1.0, 0.1, 0.01):
        for kind, ell in SIGNALS:
            kern = kernel(kind, ell)
            for n in (1, 5, 15, 50):
                ideal = window_mi('ideal', n, 0.0, kern, var_noise)
                d = {r: deviation([window_mi(r, n, f, kern, var_noise) for f in PHASES], ideal) for r in RULES}
                print(f"     {var_noise:8g} {kind:>7} {ell:5g} {n:11d} {ideal:7.3f} | "
                      + " | ".join(f"{d[r][0]:+7.1f} {d[r][1]:+7.1f} {d[r][2]:+6.1f}" for r in ('today', 'nearest'))
                      + f" | {d['previous'][0]:+8.1f}")
    check_by_simulation()

    print("  b) As a), and Y sees the signal half a sample period after X.")
    print(head)
    print(f"     {'variance':>8} {'':>7} {'':>5} {'window':>11} {'bits':>7} | {'mean  lowest highest':>22} | "
          f"{'mean  lowest highest':>22} |")
    for var_noise in ((1.0, 0.1, 0.01) if ALL else (1.0, 0.1)):
        for kind, ell in (SIGNALS if ALL else [('smooth', 10.0), ('rough', 2.0)]):
            kern = kernel(kind, ell)
            for n in (1, 15):
                ideal = window_mi('ideal', n, 0.0, kern, var_noise, delay=0.5)
                d = {r: deviation([window_mi(r, n, f, kern, var_noise, delay=0.5) for f in PHASES], ideal)
                     for r in ('today', 'nearest')}
                print(f"     {var_noise:8g} {kind:>7} {ell:5g} {n:11d} {ideal:7.3f} | "
                      + " | ".join(f"{d[r][0]:+7.1f} {d[r][1]:+7.1f} {d[r][2]:+6.1f}" for r in ('today', 'nearest')) + " |")

    print("  c) Both streams are read off the clock of the window. `two clocks`: each stream has a phase of")
    print("     its own. `one clock`: the two streams share their clock, and the windows start between its")
    print("     samples.")
    print(f"     {'noise':>8} {'signal':>7} {'over':>5} {'values per':>11} {'exact':>7} | "
          f"{'two clocks: today':^22} | {'two clocks: nearest':^22} | {'one clock: mean':^17}")
    print(f"     {'variance':>8} {'':>7} {'':>5} {'window':>11} {'bits':>7} | {'mean  lowest highest':>22} | "
          f"{'mean  lowest highest':>22} | {'today':>7} {'nearest':>9}")
    for var_noise in (1.0, 0.1, 0.01):
        for kind, ell in SIGNALS:
            kern = kernel(kind, ell)
            for n in (1, 15):
                ideal = window_mi('ideal', n, 0.0, kern, var_noise)
                two = {r: deviation([window_mi(r, n, fx, kern, var_noise, rule_y=r, phase_y=fy)
                                     for fx in PHASES for fy in PHASES], ideal) for r in ('today', 'nearest')}
                one = {r: deviation([window_mi(r, n, f, kern, var_noise, rule_y=r, phase_y=f) for f in PHASES], ideal)
                       for r in ('today', 'nearest')}
                print(f"     {var_noise:8g} {kind:>7} {ell:5g} {n:11d} {ideal:7.3f} | "
                      + " | ".join(f"{two[r][0]:+7.1f} {two[r][1]:+7.1f} {two[r][2]:+6.1f}" for r in ('today', 'nearest'))
                      + f" | {one['today'][0]:+7.1f} {one['nearest'][0]:+9.1f}")


def check_by_simulation(n=5, kind='smooth', ell=10.0, var_noise=1.0, draws=400000, seed=0):
    """The numbers of a) from simulated recordings: draw z at the times of both streams, add the
    noise, read the window by the rule, and compute the information from the sample covariance."""
    rng = np.random.default_rng(seed)
    kern = kernel(kind, ell)
    print(f"     Check by simulation ({draws} windows of {n} values, {kind} signal over {ell:g} periods, noise")
    print(f"     variance {var_noise:g}): bits from the simulated windows, and bits from the formula.")
    print(f"       {'phase':>5} | " + " | ".join(f"{rule:^15}" for rule in ('ideal',) + RULES))
    for phase in (0.5, 0.7):
        cells = []
        for rule in ('ideal',) + RULES:
            tx, a = reading(rule, n, phase)
            times = np.concatenate([tx, np.arange(n)])
            chol = np.linalg.cholesky(kern(times[:, None] - times[None, :]) + 1e-10 * np.eye(len(times)))
            z = rng.standard_normal((draws, len(times))) @ chol.T
            x = (z[:, :len(tx)] + np.sqrt(var_noise) * rng.standard_normal((draws, len(tx)))) @ a.T
            y = z[:, len(tx):] + np.sqrt(var_noise) * rng.standard_normal((draws, n))
            s = np.cov(np.hstack([x, y]).T)
            cells.append(f"{mi_bits(s, range(n), range(n, 2 * n)):.4f}  {window_mi(rule, n, phase, kern, var_noise):.4f}")
        print(f"       {phase:5.2f} | " + " | ".join(f"{c:^15}" for c in cells))


# ------------------------------------------------------------------------------------------------
# Part 2. Rows of one value in time order. X is read off the grid, and Y is recorded on it.
# ------------------------------------------------------------------------------------------------

def rows_cov(rule, k, phase, kern, var_noise, delay):
    """Covariance of (the rows -k to 0 of X, the rows -k to 0 of Y). Y follows the shared signal
    with `delay`. Sample j of X lies at j - phase."""
    rows = np.arange(-k, 1, dtype=float)
    if rule == 'ideal':
        tx, a = rows, np.eye(k + 1)
    else:
        tx = np.arange(-k, 2) - phase
        a = np.zeros((k + 1, k + 2))
        for r in range(k + 1):
            if rule == 'today':
                a[r, r], a[r, r + 1] = 1.0 - phase, phase
            elif rule == 'previous' or (rule == 'nearest' and phase <= 0.5):
                a[r, r] = 1.0
            else:
                a[r, r + 1] = 1.0
    return joint(tx, a, rows, kern, var_noise, delay)


def time_quantities(rule, k, phase, kern, var_noise, delay):
    s = rows_cov(rule, k, phase, kern, var_noise, delay)
    x_past, x_now = list(range(k)), [k]
    y_past, y_now = list(range(k + 1, 2 * k + 1)), [2 * k + 1]
    return dict(ais=mi_bits(s, x_past, x_now),
                te_xy=cmi_bits(s, x_past, y_now, y_past),
                te_yx=cmi_bits(s, y_past, x_now, x_past))


def part_2():
    print("\nPart 2. Rows of one value in time order, as a quantity over time builds them. X has the rate of")
    print("        the grid and is read `phase` periods off it.")
    print("  a) X is white noise. Its active information storage is 0 bits.")
    print(f"     {'history':>8} {'phase':>7} | {'today':>7} {'nearest':>9} {'previous':>9}")
    for k in (1, 3, 10):
        for phase in ((0.1, 0.25, 0.5) if ALL else (0.25, 0.5)):
            v = {r: time_quantities(r, k, phase, kernel('none', 1.0), 1.0, 0.0)['ais'] for r in RULES}
            print(f"     {k:8d} {phase:7.2f} | {v['today']:7.3f} {v['nearest']:9.3f} {v['previous']:9.3f}")
    print("  b) X and Y see one signal, Y one period later, each with white noise. History of 3 rows. Bits,")
    print("     with the mean over the phase for the three readings.")
    print(f"     {'noise':>6} {'signal':>9} {'over':>7} | {'quantity':>10} {'on the grid':>13} "
          f"{'today':>7} {'nearest':>9} {'previous':>9}")
    signals = (('smooth', 10.0), ('smooth', 2.0), ('rough', 10.0), ('rough', 2.0)) if ALL \
        else (('smooth', 10.0), ('rough', 2.0))
    for var_noise in ((1.0, 0.1, 0.01) if ALL else (1.0, 0.1)):
        for kind, ell in signals:
            kern = kernel(kind, ell)
            ideal = time_quantities('ideal', 3, 0.0, kern, var_noise, 1.0)
            mean = {r: {q: np.mean([time_quantities(r, 3, f, kern, var_noise, 1.0)[q] for f in PHASES])
                        for q in ideal} for r in RULES}
            for q, label in (('ais', 'AIS of X'), ('te_xy', 'TE X->Y'), ('te_yx', 'TE Y->X')):
                print(f"     {var_noise:6g} {kind:>9} {ell:7g} | {label:>10} {ideal[q]:13.3f} "
                      f"{mean['today'][q]:7.3f} {mean['nearest'][q]:9.3f} {mean['previous'][q]:9.3f}")


# ------------------------------------------------------------------------------------------------
# Part 3. Missing samples inside a window of X. The window of Y is complete.
# ------------------------------------------------------------------------------------------------

def hole_reading(kind, n, hole):
    """A window of n slots where `hole` slots in the middle were not recorded."""
    start = (n - hole) // 2
    recorded = [i for i in range(n) if not start <= i < start + hole]
    if kind == 'complete':
        return np.arange(n, dtype=float), np.eye(n)
    if kind == 'line':                       # today: the hole is filled by the line between its edges
        a = np.zeros((n, n - hole))
        for col, slot in enumerate(recorded):
            a[slot, col] = 1.0
        left, right = recorded.index(start - 1), recorded.index(start + hole)
        for i in range(hole):
            share = (i + 1) / (hole + 1)
            a[start + i, left], a[start + i, right] = 1.0 - share, share
        return np.array(recorded, dtype=float), a
    if kind == 'slip':                       # n recorded samples in a row, the run continues after the hole
        return np.array(list(range(start)) + list(range(start + hole, n + hole)), dtype=float), np.eye(n)
    raise ValueError(kind)


def scattered_reading(n, missing, margin):
    """A window of n slots read by the line of today, when the samples marked in `missing` were not
    recorded. `missing` covers the samples -margin to n + margin - 1."""
    recorded = np.arange(-margin, n + margin)[~missing]
    a = np.zeros((n, len(recorded)))
    for slot in range(n):
        right = int(np.searchsorted(recorded, slot))
        if recorded[right] == slot:
            a[slot, right] = 1.0
        else:
            share = (slot - recorded[right - 1]) / (recorded[right] - recorded[right - 1])
            a[slot, right - 1], a[slot, right] = 1.0 - share, share
    used = np.flatnonzero(np.abs(a).sum(axis=0) > 0)
    return recorded[used].astype(float), a[:, used]


def part_3(draws=300, seed=1, margin=4):
    print("\nPart 3. Missing samples in a window of X, with a complete window of Y. `line` is the reading of")
    print("        today: a missing value lies on the straight line between the two samples around it.")
    print("  a) A hole in the middle of the window. Information in % of a complete window." + ("" if ALL else " Noise variance 1."))
    print("     `slip` is a run of recorded samples that continues after the hole, so its later samples are late.")
    print(f"     {'noise':>6} {'signal':>8} {'over':>7} {'values per':>11} {'missing':>9} | {'line':>7} {'slip':>7}")
    sizes = ((15, 1), (15, 3), (15, 7), (15, 12), (50, 1), (50, 10), (50, 25), (50, 40)) if ALL \
        else ((15, 1), (15, 7), (15, 12), (50, 1), (50, 25), (50, 40))
    signals = SIGNALS if ALL else (('smooth', 10.0), ('rough', 2.0))
    for var_noise in ((1.0, 0.1, 0.01) if ALL else (1.0,)):
        for kind, ell in signals:
            kern = kernel(kind, ell)
            for n, hole in sizes:
                full = info_bits(*hole_reading('complete', n, hole), np.arange(n), kern, var_noise)
                line = info_bits(*hole_reading('line', n, hole), np.arange(n), kern, var_noise)
                slip = info_bits(*hole_reading('slip', n, hole), np.arange(n), kern, var_noise)
                print(f"     {var_noise:6g} {kind:>8} {ell:7g} {n:11d} {hole:9d} | {100 * line / full:7.1f} {100 * slip / full:7.1f}")

    rng = np.random.default_rng(seed)
    print("  b) Each sample of X is missing with the given probability, on its own. `line`: the information of")
    print(f"     a window in % of a complete window, mean over {draws} draws of the missing samples. Every window")
    print("     is kept. `complete windows`: the share of the windows without a missing sample, the windows")
    print("     that a reading of recorded samples keeps.")
    print(f"     {'missing':>8} {'noise':>6} {'signal':>8} {'over':>7} {'values per':>11} | {'line':>7} {'complete windows':>17}")
    for share in (0.01, 0.05, 0.2):
        for var_noise in ((1.0, 0.1, 0.01) if ALL else (1.0,)):
            for kind, ell in signals:
                kern = kernel(kind, ell)
                for n in (5, 15, 50):
                    full = info_bits(np.arange(n, dtype=float), np.eye(n), np.arange(n), kern, var_noise)
                    kept = []
                    for _ in range(draws):
                        missing = rng.random(n + 2 * margin) < share
                        missing[[0, -1]] = False
                        kept.append(info_bits(*scattered_reading(n, missing, margin), np.arange(n), kern, var_noise) / full)
                    print(f"     {share:8.0%} {var_noise:6g} {kind:>8} {ell:7g} {n:11d} | {100 * np.mean(kept):7.1f} "
                          f"{100 * (1 - share) ** n:16.1f}%")
    print("     The share of complete windows for longer windows:")
    print(f"     {'missing':>8} | " + " ".join(f"{f'{n} values':>11}" for n in (50, 200, 500)))
    for share in (0.001, 0.01, 0.05):
        print(f"     {share:8.1%} | " + " ".join(f"{100 * (1 - share) ** n:10.1f}%" for n in (50, 200, 500)))


# ------------------------------------------------------------------------------------------------
# Part 4. One clock with jitter. The window asks for the times 0 to n - 1.
# ------------------------------------------------------------------------------------------------

def jitter_reading(rule, n, e, stamps_are_true=True):
    """`e` are the errors of the time stamps of the samples -1 to n. With `stamps_are_true` sample j
    was taken at j + e_j, as its stamp says. Without it sample j was taken at j, and its stamp is
    wrong by e_j. Returns the true times of the samples that the window uses, and the map from
    them to the window."""
    stamps = np.arange(-1, n + 1) + e
    true = stamps if stamps_are_true else np.arange(-1, n + 1, dtype=float)
    if rule == 'samples':
        return true[1:n + 1], np.eye(n)
    a = np.zeros((n, n + 2))                 # today: every value on the line between two stamps
    for slot in range(n):
        right = int(np.searchsorted(stamps, slot, side='right'))
        left = right - 1
        share = (slot - stamps[left]) / (stamps[right] - stamps[left])
        a[slot, left], a[slot, right] = 1.0 - share, share
    used = np.flatnonzero(np.abs(a).sum(axis=0) > 0)
    return true[used], a[:, used]


def part_4(draws=400):
    print("\nPart 4. One clock with jitter: each time stamp is off by up to `jitter` periods. Deviation in %")
    print(f"        from a recording without jitter, mean over {draws} draws. `samples` reads the recorded samples")
    print("        as they are.")
    signals = SIGNALS if ALL else (('smooth', 10.0), ('rough', 2.0))
    for label, stamps_are_true, seed in (("  a) The samples were taken at the times of their stamps.", True, 0),
                                         ("  b) The samples were taken on a regular clock, and the stamps are wrong.", False, 1)):
        rng = np.random.default_rng(seed)
        print(label)
        print(f"     {'jitter':>6} {'noise':>7} {'signal':>9} {'over':>7} {'values per':>11} | {'today':>7} {'samples':>9}")
        for width in ((0.05, 0.2, 0.45) if ALL else (0.05, 0.2)):
            for var_noise in ((1.0, 0.1, 0.01) if ALL else (1.0, 0.1)):
                for kind, ell in signals:
                    kern = kernel(kind, ell)
                    for n in (1, 15):
                        ideal = window_mi('ideal', n, 0.0, kern, var_noise)
                        dev = {}
                        for rule in ('today', 'samples'):
                            values = []
                            for _ in range(draws):
                                tx, a = jitter_reading(rule, n, rng.uniform(-width, width, n + 2), stamps_are_true)
                                values.append(info_bits(tx, a, np.arange(n), kern, var_noise))
                            dev[rule] = 100 * (np.mean(values) - ideal) / ideal
                        print(f"     {width:6.2f} {var_noise:7g} {kind:>9} {ell:7g} {n:11d} | "
                              f"{dev['today']:+7.1f} {dev['samples']:+9.1f}")


# ------------------------------------------------------------------------------------------------
# A check of the parts that the first simulation does not cover. It runs with `--check`.
# ------------------------------------------------------------------------------------------------

def check_more_by_simulation(draws=400000, seed=7):
    """One case of parts 1 b), 1 c), 3 b) and 4 b) from simulated recordings. The line is computed
    from the two samples around a time and compared with `numpy.interp`."""
    rng = np.random.default_rng(seed)

    def simulate(times_x, times_y, kern, var_noise, delay=0.0):
        t = np.concatenate([np.asarray(times_x, dtype=float), np.asarray(times_y, dtype=float) - delay])
        chol = np.linalg.cholesky(kern(t[:, None] - t[None, :]) + 1e-10 * np.eye(len(t)))
        z = rng.standard_normal((draws, len(t))) @ chol.T
        x = z[:, :len(times_x)] + np.sqrt(var_noise) * rng.standard_normal((draws, len(times_x)))
        y = z[:, len(times_x):] + np.sqrt(var_noise) * rng.standard_normal((draws, len(times_y)))
        return x, y

    def bits(wx, wy):
        s = np.cov(np.hstack([wx, wy]).T)
        return mi_bits(s, range(wx.shape[1]), range(wx.shape[1], wx.shape[1] + wy.shape[1]))

    def line(samples, stamps, slots):
        right = np.searchsorted(stamps, slots, side='right')
        share = (slots - stamps[right - 1]) / (stamps[right] - stamps[right - 1])
        values = samples[:, right - 1] * (1 - share) + samples[:, right] * share
        assert np.allclose(values[:50], np.stack([np.interp(slots, stamps, row) for row in samples[:50]]))
        return values

    smooth, rough = kernel('smooth', 10.0), kernel('rough', 2.0)
    print(f"Check by simulation ({draws} draws for each line): bits from the simulated windows, and bits from the formula.")
    for n in (1, 5):
        slots = np.arange(n, dtype=float)
        stamps_x, stamps_y = np.arange(-1, n + 2) - 0.3, np.arange(-1, n + 2) - 0.7
        x, y = simulate(stamps_x, stamps_y, smooth, 1.0)
        today = bits(line(x, stamps_x, slots), line(y, stamps_y, slots))
        nearest = bits(x[:, 1:n + 1], y[:, 2:n + 2])
        print(f"  1 c) {n} value{'s' if n > 1 else ''}, the phases 0.3 and 0.7: today {today:.4f}  "
              f"{window_mi('today', n, 0.3, smooth, 1.0, rule_y='today', phase_y=0.7):.4f}, nearest {nearest:.4f}  "
              f"{window_mi('nearest', n, 0.3, smooth, 1.0, rule_y='nearest', phase_y=0.7):.4f}")
    x, y = simulate([-0.5, 0.5], [0.0], rough, 1.0, delay=0.5)
    print(f"  1 b) 1 value, rough signal, the phase 0.5: today {bits(0.5 * (x[:, :1] + x[:, 1:]), y):.4f}  "
          f"{window_mi('today', 1, 0.5, rough, 1.0, delay=0.5):.4f}, nearest {bits(x[:, :1], y):.4f}  "
          f"{window_mi('nearest', 1, 0.5, rough, 1.0, delay=0.5):.4f}")
    n, margin = 5, 4
    missing = np.zeros(n + 2 * margin, dtype=bool)
    missing[margin] = True                   # the sample of the first slot
    x, y = simulate(np.arange(-1, n), np.arange(n), smooth, 1.0)
    window = np.column_stack([0.5 * (x[:, 0] + x[:, 2]), x[:, 2:]])
    print(f"  3 b) 5 values, the sample of the first slot is missing: {bits(window, y):.4f}  "
          f"{info_bits(*scattered_reading(n, missing, margin), np.arange(n), smooth, 1.0):.4f}")
    errors = np.random.default_rng(3).uniform(-0.2, 0.2, n + 2)
    x, y = simulate(np.arange(-1, n + 1), np.arange(n), smooth, 1.0)
    window = line(x, np.arange(-1, n + 1) + errors, np.arange(n, dtype=float))
    print(f"  4 b) 5 values, one draw of the errors of the stamps: {bits(window, y):.4f}  "
          f"{info_bits(*jitter_reading('today', n, errors, False), np.arange(n), smooth, 1.0):.4f}")


if __name__ == '__main__':
    if '--check' in sys.argv:
        check_more_by_simulation()
    else:
        part_1()
        part_2()
        part_3()
        part_4()
