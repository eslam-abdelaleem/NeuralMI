"""Which kinds of interpolation the library could offer by name, compared with exact numbers.

The owner decided on 4 Dec 2026 that a window contains recorded samples only by default, and that
a user can ask for an interpolation with the setting `interpolation_method`. The owner then asked
which kinds the library should offer by name beside the line of today. This script compares five
ways to read a continuous stream at a time that lies between two of its samples.

    linear    the value on the straight line between the two samples around the time, the reading
              of the library today
    cubic     the value of a cubic spline through every sample (`scipy.interpolate.CubicSpline`)
    sinc      a weighted sum of the 32 samples around the time. The weights are a sinc function
              under a Lanczos window that reaches 16 periods to each side. A signal without
              frequencies above half the sample rate is read almost exactly.
    previous  the last sample before the time
    nearest   the sample nearest to the time, the earlier one at a tie. A window of recorded
              samples reads this value, so this column is the default after the decision.

Part 4 adds `pchip`, a cubic curve that stays inside the range of its two neighbours
(`scipy.interpolate.PchipInterpolator`). Part 5 moves the time stamps off their regular places.

The model is the model of `reading_rules_exact.py`. X and Y see one signal z with variance 1, and
each recorded sample is z at its time plus white noise. Everything is Gaussian, so the information
between two groups of values follows from their covariance, and no estimator and no training
enters a number. Time is counted in sample periods. The signal is `smooth` (covariance
exp(-d^2 / 2 l^2)) or `rough` (covariance exp(-|d| / l)), and it changes over l periods. Every
kind but pchip is linear in the samples, so a value is a weighted sum of samples and the model
has a formula for it.

The yardstick of part 2 is a recording of both streams on the clock of the window. A value that
keeps less noise than a sample reads above the yardstick, and a value that was taken at another
time reads below it.

Run `python plan/part2/established/interpolation_kinds_exact.py` for the tables below (about 10
seconds), and add `--all` for more signals. `--check` runs the check by simulation (about 10
seconds). The columns `linear`, `nearest` and `previous` of parts 2 and 3 repeat the columns
`today`, `nearest` and `previous` of `reading_rules_exact.py`. The script uses no code of the
package.

Result on 4 Dec 2026:

Part 1. How much of the noise of a sample a value keeps: the variance of white noise after the
        reading, for a value that lies `phase` periods after a sample.
  a) The five kinds.
     phase |    linear     cubic      sinc  previous   nearest
      0.10 |     0.820     0.973     0.996     1.000     1.000
      0.25 |     0.625     0.871     0.979     1.000     1.000
      0.50 |     0.500     0.756     0.958     1.000     1.000
  b) The length of the sinc kernel. `storage` is the active information storage of white noise
     that is read half a period off its samples, with a history of 3 rows. Its truth is 0 bits.
     `two clocks` is the first row of part 2 a).
       reaches | noise kept   storage  two clocks
             4 |      0.829     0.081       +5.4%
             8 |      0.916     0.019       +2.5%
            16 |      0.958     0.004       +1.2%
            32 |      0.979     0.001       +0.6%

Part 2. Two clocks: the information between a window of X and a window of Y, as a deviation in %
        from a recording of both streams on the clock of the window. Mean over the phase.
  a) Y is recorded on the clock of the window, and X is read off it.
        noise  signal  over  values per |    linear     cubic      sinc  previous   nearest
            1  smooth    10           1 |     +25.3      +8.2      +1.2      -0.4      -0.1
            1  smooth    10          15 |      +1.3      +0.3      +0.0      -0.2      -0.1
            1  smooth     2           1 |     +22.9      +8.1      +1.2      -8.8      -2.3
            1  smooth     2          15 |      +1.4      +0.4      +0.1      -0.9      -0.2
            1   rough     2           1 |      -5.9     -14.9     -20.0     -39.7     -23.6
            1   rough     2          15 |     -15.9     -16.5     -16.8     -18.3     -17.0
          0.1  smooth    10           1 |      +9.4      +3.3      +0.5      -0.9      -0.2
          0.1  smooth    10          15 |      +1.1      +0.3      +0.0      -0.3      -0.1
          0.1  smooth     2           1 |      +8.3      +3.3      +0.5     -16.4      -5.1
          0.1  smooth     2          15 |      +1.1      +0.4      +0.1      -1.4      -0.4
          0.1   rough     2           1 |     -29.1     -31.9     -34.4     -54.4     -37.8
          0.1   rough     2          15 |     -36.8     -37.1     -37.3     -38.8     -37.5
         0.01  smooth    10           1 |      +4.7      +1.7      +0.3      -3.7      -1.0
         0.01  smooth    10          15 |      +1.0      +0.2      +0.0      -0.4      -0.1
         0.01  smooth     2           1 |      +2.7      +1.6      +0.3     -33.0     -15.4
         0.01  smooth     2          15 |      +0.8      +0.4      +0.1      -1.9      -0.6
         0.01   rough     2           1 |     -53.2     -54.3     -55.7     -70.9     -58.1
         0.01   rough     2          15 |     -59.5     -59.6     -59.8     -60.9     -59.9
  b) The two streams share one clock, and the window starts between its samples. Rows of one value.
        noise  signal  over  values per |    linear     cubic      sinc  previous   nearest
            1  smooth    10           1 |     +61.0     +17.6      +2.5      +0.0      +0.0
            1  smooth     2           1 |     +54.6     +17.5      +2.5      +0.0      +0.0
            1   rough     2           1 |     +38.4     +12.8      +1.9      +0.0      +0.0
          0.1  smooth    10           1 |     +21.8      +7.0      +1.1      +0.0      +0.0
          0.1  smooth     2           1 |     +19.8      +6.9      +1.1      +0.0      +0.0
          0.1   rough     2           1 |     +14.5      +5.2      +0.8      +0.0      +0.0
         0.01  smooth    10           1 |     +10.8      +3.5      +0.5      +0.0      +0.0
         0.01  smooth     2           1 |      +9.8      +3.5      +0.5      +0.0      +0.0
         0.01   rough     2           1 |      +7.2      +2.6      +0.4      +0.0      +0.0

Part 3. Rows of one value in time order. X has the rate of the grid and is read `phase` periods off it.
  a) X is white noise. Its active information storage is 0 bits.
      history   phase |    linear     cubic      sinc  previous   nearest
            1    0.25 |     0.068     0.011     0.000     0.000     0.000
            1    0.50 |     0.208     0.051     0.001     0.000     0.000
            3    0.25 |     0.076     0.017     0.001     0.000     0.000
            3    0.50 |     0.339     0.117     0.004     0.000     0.000
           10    0.25 |     0.076     0.018     0.003     0.000     0.000
           10    0.50 |     0.437     0.185     0.016     0.000     0.000
  b) X and Y see one signal, Y one period later, each with white noise. History of 3 rows. Bits,
     with the mean over the phase.
      noise    signal  over |   quantity  on the grid |    linear     cubic      sinc  previous   nearest
          1    smooth    10 |   AIS of X        0.322 |     0.631     0.421     0.335     0.322     0.322
          1    smooth    10 |    TE X->Y        0.070 |     0.076     0.072     0.070     0.066     0.070
          1    smooth    10 |    TE Y->X        0.051 |     0.039     0.045     0.049     0.056     0.051
          1     rough     2 |   AIS of X        0.078 |     0.308     0.152     0.085     0.078     0.078
          1     rough     2 |    TE X->Y        0.166 |     0.142     0.135     0.131     0.078     0.128
          1     rough     2 |    TE Y->X        0.003 |     0.002     0.003     0.003     0.010     0.003
        0.1    smooth    10 |   AIS of X        1.374 |     1.774     1.502     1.390     1.374     1.374
        0.1    smooth    10 |    TE X->Y        0.164 |     0.180     0.168     0.164     0.129     0.163
        0.1    smooth    10 |    TE Y->X        0.040 |     0.032     0.036     0.039     0.064     0.041
        0.1     rough     2 |   AIS of X        0.263 |     0.567     0.364     0.275     0.263     0.263
        0.1     rough     2 |    TE X->Y        1.017 |     0.639     0.621     0.605     0.322     0.586
        0.1     rough     2 |    TE Y->X        0.000 |     0.002     0.002     0.001     0.003     0.000

Part 4. Missing samples of X that a kind fills.
  a) One sample in the middle of a window is missing, and Y is complete. The information of the
     window in % of a complete window. `without` is the window without the value.
        noise  signal  over  values per |   without    linear     cubic  previous
            1  smooth    10           5 |      92.5      92.5     100.4      92.5
            1  smooth    10          15 |      98.5      98.5      99.6      98.5
            1  smooth     2           5 |      90.6      90.6      94.3      90.6
            1  smooth     2          15 |      96.7      96.7      98.2      96.7
            1   rough     2           5 |      85.6      85.6      87.5      85.6
            1   rough     2          15 |      95.2      95.2      95.7      95.2
         0.01  smooth    10           5 |      98.3      98.3      99.8      98.3
         0.01  smooth    10          15 |      99.3      99.3     100.6      99.3
         0.01  smooth     2           5 |      96.0      96.0      97.6      96.0
         0.01  smooth     2          15 |      98.6      98.6      99.4      98.6
         0.01   rough     2           5 |      82.2      82.2      82.2      82.2
         0.01   rough     2          15 |      94.0      94.0      94.0      94.0
  b) A pause of several missing samples. The mean squared distance between a filled value and the
     value that the sample would have had, in units of the variance of a sample. A fill cannot
     know the noise of the absent sample, so `floor` is the lowest value that any fill can reach.
     pchip is not linear in the samples, so its column comes from 20000 simulated recordings.
        noise  signal  over  missing |   floor |    linear     cubic  previous |     pchip
            1  smooth    10        1 |   0.500 |     0.750     1.161     1.005 |     0.795
            1  smooth    10        2 |   0.500 |     0.778     1.553     1.012 |     0.862
            1  smooth    10        5 |   0.500 |     0.807     3.087     1.053 |     0.895
            1  smooth    10       20 |   0.500 |     0.935    21.803     1.424 |     1.063
            1  smooth     2        1 |   0.500 |     0.769     1.162     1.118 |     0.820
            1  smooth     2        2 |   0.500 |     0.837     1.562     1.255 |     0.907
            1  smooth     2        5 |   0.500 |     1.071     3.255     1.601 |     1.169
            1  smooth     2       20 |   0.500 |     1.469    23.563     1.900 |     1.605
            1   rough     2        1 |   0.500 |     0.985     1.468     1.393 |     1.039
            1   rough     2        2 |   0.500 |     1.078     2.016     1.513 |     1.172
            1   rough     2        5 |   0.500 |     1.252     4.166     1.717 |     1.378
            1   rough     2       20 |   0.500 |     1.515    29.475     1.923 |     1.676
          0.1  smooth    10        1 |   0.091 |     0.136     0.211     0.191 |     0.145
          0.1  smooth    10        2 |   0.091 |     0.142     0.282     0.204 |     0.157
          0.1  smooth    10        5 |   0.091 |     0.150     0.561     0.278 |     0.176
          0.1  smooth    10       20 |   0.091 |     0.349     3.996     0.952 |     0.390
          0.1  smooth     2        1 |   0.091 |     0.171     0.213     0.395 |     0.171
          0.1  smooth     2        2 |   0.091 |     0.249     0.298     0.646 |     0.237
          0.1  smooth     2        5 |   0.091 |     0.630     0.866     1.275 |     0.612
          0.1  smooth     2       20 |   0.091 |     1.320     7.197     1.818 |     1.408
          0.1   rough     2        1 |   0.091 |     0.564     0.769     0.897 |     0.593
          0.1   rough     2        2 |   0.091 |     0.688     1.123     1.114 |     0.720
          0.1   rough     2        5 |   0.091 |     0.959     2.523     1.485 |     1.022
          0.1   rough     2       20 |   0.091 |     1.404    17.945     1.860 |     1.532
         0.01  smooth    10        1 |   0.010 |     0.015     0.023     0.030 |     0.017
         0.01  smooth    10        2 |   0.010 |     0.016     0.031     0.044 |     0.018
         0.01  smooth    10        5 |   0.010 |     0.020     0.061     0.124 |     0.024
         0.01  smooth    10       20 |   0.010 |     0.233     0.470     0.859 |     0.201
         0.01  smooth     2        1 |   0.010 |     0.053     0.025     0.252 |     0.035
         0.01  smooth     2        2 |   0.010 |     0.133     0.048     0.526 |     0.093
         0.01  smooth     2        5 |   0.010 |     0.542     0.393     1.211 |     0.483
         0.01  smooth     2       20 |   0.010 |     1.290     3.956     1.801 |     1.359
         0.01   rough     2        1 |   0.010 |     0.481     0.631     0.799 |     0.505
         0.01   rough     2        2 |   0.010 |     0.610     0.946     1.035 |     0.646
         0.01   rough     2        5 |   0.010 |     0.901     2.197     1.440 |     0.956
         0.01   rough     2       20 |   0.010 |     1.382    15.662     1.847 |     1.511
     The kind with the lowest error, in the 36 rows. Of the three kinds with a formula: linear 33, cubic 3, previous 0.
     With pchip counted: linear 29, cubic 3, previous 0, pchip 4.
     The largest error of a kind, as a multiple of the lowest error of its row: linear 2.8, cubic 23.3, previous 11.1, pchip 2.0.
     The error of pchip as a multiple of the error of the line: 0.67 to 1.25.

Part 5. A clock with jitter. Every time stamp lies up to `jitter` periods off its regular place, and
        the stamps are right. A value is read half a period after a regular place. The mean squared
        distance between the value and the signal at its time, in units of the noise variance of a
        sample. A recorded sample at that time would have 1. From 40 clocks with 500 recordings each.
        noise  signal  over  jitter |   nearest    linear     cubic      sinc     pchip
            1  smooth    10    0.00 |     1.003     0.500     0.756     0.958     0.560
            1  smooth    10    0.10 |     1.002     0.503     0.763     0.962     0.567
            1  smooth    10    0.25 |     1.007     0.525     0.812     1.026     0.606
            1  smooth    10    0.40 |     1.004     0.561     0.915     1.744     0.661
         0.01  smooth    10    0.00 |     1.248     0.502     0.758     0.961     0.592
         0.01  smooth    10    0.10 |     1.215     0.502     0.760     0.959     0.595
         0.01  smooth    10    0.25 |     1.183     0.522     0.803     1.048     0.630
         0.01  smooth    10    0.40 |     1.172     0.562     0.916     2.482     0.689
         0.01  smooth     2    0.00 |     7.131     0.777     0.755     0.955     0.700
         0.01  smooth     2    0.10 |     6.413     0.785     0.764     0.983     0.713
         0.01  smooth     2    0.25 |     5.598     0.845     0.808     1.488     0.771
         0.01  smooth     2    0.40 |     5.109     0.953     0.929    12.829     0.883

Result of `--check`. The kinds are written as functions `f(timestamps, values, target_times)`,
the form in which a user would pass a kind of their own. `values` has one row for each sample and
one column for each channel, and the result has one row for each target time.

Check by simulation, with the kinds as functions f(timestamps, values, target_times).
  a) Part 2 a) with windows of 5 values, from 200000 simulated windows: bits from the simulated
     windows, and bits from the formula.
      noise  signal  over  phase |     linear      |      cubic      |      sinc       |    previous
          1  smooth    10   0.50 | 0.8973  0.8989  | 0.8658  0.8672  | 0.8513  0.8528  | 0.8462  0.8470
          1  smooth    10   0.25 | 0.8735  0.8762  | 0.8526  0.8555  | 0.8482  0.8513  | 0.8465  0.8494
        0.1   rough     2   0.50 | 2.7242  2.7220  | 2.6763  2.6733  | 2.6216  2.6177  | 2.4782  2.4762
        0.1   rough     2   0.25 | 3.2100  3.2177  | 3.1663  3.1737  | 3.1222  3.1306  | 3.1108  3.1182
  b) Part 4 b), from 20000 simulated recordings: the error from the simulation, and the error
     from the formula.
      noise  signal  over  missing |     linear      |      cubic      |    previous
          1  smooth    10        1 |  0.742  0.750   |  1.176  1.161   |  1.012  1.005
          1  smooth    10        5 |  0.809  0.807   |  3.038  3.087   |  1.055  1.053
          1  smooth    10       20 |  0.939  0.935   | 21.600  21.803  |  1.408  1.424
       0.01  smooth     2        1 |  0.052  0.053   |  0.025  0.025   |  0.251  0.252
       0.01  smooth     2        5 |  0.539  0.542   |  0.389  0.393   |  1.216  1.211
       0.01  smooth     2       20 |  1.281  1.290   |  3.939  3.956   |  1.817  1.801
  c) The noise that a value keeps half a period after a sample, from white noise of 400000 samples.
     linear 0.501, cubic 0.757, sinc 0.958, previous 0.999, pchip 0.560

The simulated windows agree with the formulas within 0.009 bits, 0.4 % of a value. The four kinds
of a line come from the same simulated recordings, so they are off in the same direction. The
simulated errors of a filled value agree with the formulas within 2 %.

What the numbers say.

1. Two things separate the kinds: how much of the noise of a sample a value keeps, and when the
   value was taken. Half a period after a sample the line keeps 50 % of the noise, the spline
   76 % and the sinc kernel 96 %. A recorded sample keeps all of it (part 1 a). The sinc kernel
   needs its length. One that reaches 8 periods to each side keeps 92 %, and one that reaches 32
   periods keeps 98 % (part 1 b).
2. With 15 values in a window the kind hardly matters. The five kinds are within 2.8 points of
   each other in every combination of part 2 a), also with `--all`.
3. For rows of one value of a smooth signal on two clocks (part 2 a), the line reads 3 to 25 %
   above the yardstick, the spline 2 to 8 % and the sinc kernel 0.3 to 1.2 %. The nearest sample
   reads 0.1 to 15 % below it, and the previous sample 0.4 to 33 % below it. The sinc kernel is
   at most 1.2 % above the yardstick in every combination of `--all`. The nearest sample is
   closer to the yardstick than the sinc kernel in two of the six combinations: the signal that
   changes over 10 periods with a noise variance of 1 or 0.1. The kernel is closer in the other
   four, by most for the signal that changes over 2 periods. For rows of one value of a signal
   that changes over half a period (`--all`) every kind reads 17 to 91 % too low, and the
   previous sample 58 to 91 %.
4. For a rough signal that changes over two periods every kind reads too low, by 6 to 71 %. The
   recording is too slow for the signal, and no kind brings back what was not recorded. The line
   is closest there, because its lower noise makes up for a part of the loss.
5. When the two streams share one clock and the windows start between its samples (part 2 b), a
   recorded sample is exact. The line reads 7 to 61 % too high, the spline 3 to 18 % and the sinc
   kernel 0.4 to 2.5 %.
6. In time order (part 3) white noise has a storage of 0.07 to 0.44 bits with the line, of 0.01
   to 0.19 bits with the spline and of at most 0.016 bits with the sinc kernel. The truth is 0.
   The storage of a signal is 1.3 to 4 times the value on the grid with the line, 1.1 to 2 times
   with the spline and 1.01 to 1.10 times with the sinc kernel. For the smooth signal the transfer
   entropy from X to Y is 9 to 10 % too high with the line, 2 to 3 % with the spline and 0.3 to
   0.4 % with the sinc kernel. For the rough signal every kind reads it 14 to 68 % too low.
7. A filled value adds nothing to a window (part 4 a). With the line or with the previous sample
   a window with one filled value has the information of the window without that value, because
   the filled value is a function of the other values of the window. The spline adds up to 8
   points, because it also uses samples outside the window.
8. The kinds differ in how far a filled value lies from the sample that is missing (part 4 b).
   Of the three kinds with a formula the line has the lowest error in 33 of the 36 rows. The
   spline is lower in three rows, for a clean smooth signal that changes over two periods and a
   pause of 1 to 5 samples, where its error is 1.4 to 2.8 times lower. Across a longer pause the
   spline swings. With a noise variance of 1 its error is 3 to 4 times the variance of a sample
   for 5 missing samples and 22 to 29 times for 20, where the line has 0.8 to 1.5 times. The
   previous sample has 1.3 to 6 times the error of the line in every row.
9. This error is the distance to a sample with its noise. A fill that averages samples has less
   noise than a sample, and the error is lower for it. The error is therefore no measure of what
   a fill does to an estimate. Part 4 a) gives that for a window. No part of this script fills a
   sample of a quantity over time. `reading_rules_library.py` does it for the line (part 3 b).
10. pchip stays near the line. Its error is 0.67 to 1.25 times the error of the line. With pchip
    counted, the line has the lowest error in 29 rows, pchip in four and the spline in three. One
    of the four is level with the line at the precision of the simulation, about 1 %. The largest
    error of a kind, as a multiple of the lowest error of its row, is 2.0 for pchip, 2.8 for the
    line, 11 for the previous sample and 23 for the spline. pchip keeps 56 % of the noise half a
    period after a sample, where the line keeps 50 % (`--check`, part c). A value of pchip is no
    weighted sum of samples, so the formulas of parts 2 and 3 do not cover it. Its effect on an
    estimate between samples was not computed.
11. The previous sample is the one kind whose value never uses a sample after its time. The
    line, the spline and the sinc kernel give weight to the next sample at every time between
    two samples, and the nearest sample is the next sample in the second half of a period
    (`taps`).
12. The sinc kernel needs a regular clock (part 5). With time stamps up to 0.1 periods off their
    regular places it reads as on a regular clock, with an error of 0.96 to 0.98 where a
    recorded sample has 1. With 0.25 periods the error is 1.03 to 1.49. With 0.4 periods it is
    1.7 to 13 and changes much from clock to clock. The line, the spline and pchip change less.
    Their errors rise by 12 to 26 % at 0.4 periods.

The suggestion that follows from these numbers is in `plan/part2/README.md`, in the section "A
window contains recorded samples only".
"""
import sys

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from reading_rules_exact import PHASES, cmi_bits, deviation, info_bits, joint, kernel, mi_bits

ALL = '--all' in sys.argv
KINDS = ('linear', 'cubic', 'sinc', 'previous', 'nearest')
MARGIN = 40                                   # samples that a kind may use on each side of a value
HALF_WIDTH = 16                               # the sinc kernel reaches this many periods to each side


# ------------------------------------------------------------------------------------------------
# The kinds as weights. Every kind but pchip is linear in the samples, so a value is a weighted sum
# of samples, and the model has a formula for the information.
# ------------------------------------------------------------------------------------------------

def taps(kind, phase, half_width=HALF_WIDTH):
    """The weights that a kind gives to the samples around a time. The time lies `phase` periods
    after the sample 0, and the result maps the offset of a sample to its weight."""
    if kind == 'previous':
        return {0: 1.0}
    if kind == 'nearest':                    # at a phase of 0.5 the earlier sample
        return {0: 1.0} if phase <= 0.5 else {1: 1.0}
    if kind == 'linear':
        return {0: 1.0 - phase, 1: phase}
    offsets = np.arange(-MARGIN + 1, MARGIN + 1)
    if kind == 'cubic':                      # a cubic spline through every sample
        weights = CubicSpline(offsets, np.eye(len(offsets)))(phase)
    elif kind == 'sinc':                     # a sinc kernel under a Lanczos window
        d = phase - offsets
        weights = np.where(np.abs(d) < half_width, np.sinc(d) * np.sinc(d / half_width), 0.0)
        weights = weights / weights.sum()
    else:
        raise ValueError(kind)
    return {int(o): float(w) for o, w in zip(offsets, weights) if abs(w) > 1e-12}


def reading_from(weights, slots, phase):
    """The times of the samples that the values at `slots` use, and the map from the samples to the
    values. Sample j lies at j - phase, and `weights` is the result of `taps`."""
    first, last = slots[0] + min(weights), slots[-1] + max(weights)
    a = np.zeros((len(slots), last - first + 1))
    for row, slot in enumerate(slots):
        for offset, weight in weights.items():
            a[row, slot + offset - first] = weight
    return np.arange(first, last + 1) - phase, a


def kind_reading(kind, slots, phase):
    if kind == 'ideal':                      # a recording on the clock of the window
        return np.asarray(slots, dtype=float), np.eye(len(slots))
    return reading_from(taps(kind, phase), slots, phase)


def window_mi(kind, n, phase, kern, var_noise, both=False):
    """A window of X read by the kind, and a window of Y on the clock of the window. With `both`
    the two streams share one clock, and the window starts between its samples."""
    slots = list(range(n))
    tx, a = kind_reading(kind, slots, phase)
    ty, b = kind_reading(kind if both else 'ideal', slots, phase)
    return info_bits(tx, a, ty, kern, var_noise, 0.0, b)


def time_quantities(kind, k, phase, kern, var_noise, delay):
    """Storage of X and the two transfer entropies, from the rows -k to 0. X is read off the grid."""
    rows = list(range(-k, 1))
    tx, a = kind_reading(kind, rows, phase)
    s = joint(tx, a, np.asarray(rows, dtype=float), kern, var_noise, delay)
    x_past, x_now = list(range(k)), [k]
    y_past, y_now = list(range(k + 1, 2 * k + 1)), [2 * k + 1]
    return dict(ais=mi_bits(s, x_past, x_now), te_xy=cmi_bits(s, x_past, y_now, y_past),
                te_yx=cmi_bits(s, y_past, x_now, x_past))


def storage_of_white_noise(weights, k, phase):
    _, a = reading_from(weights, list(range(-k, 1)), phase)
    return mi_bits(a @ a.T, range(k), [k])


# ------------------------------------------------------------------------------------------------
# The kinds as functions, in the form that a user would pass: f(timestamps, values, target_times).
# `values` has one row for each sample and one column for each channel, and the result has one row
# for each target time. The check by simulation runs these functions on simulated recordings.
# ------------------------------------------------------------------------------------------------

def linear(timestamps, values, target_times):
    j = np.clip(np.searchsorted(timestamps, target_times, side='right') - 1, 0, len(timestamps) - 2)
    f = ((target_times - timestamps[j]) / (timestamps[j + 1] - timestamps[j]))[:, None]
    return (1.0 - f) * values[j] + f * values[j + 1]


def cubic(timestamps, values, target_times):
    return CubicSpline(timestamps, values)(target_times)


def previous(timestamps, values, target_times):
    return values[np.searchsorted(timestamps, target_times, side='right') - 1]


def sinc(timestamps, values, target_times, half_width=HALF_WIDTH):
    """Every target time needs `half_width` samples on each side. The weights are those of a regular
    clock, so the stamps must be regular (part 5)."""
    period = np.median(np.diff(timestamps))
    first = np.searchsorted(timestamps, target_times, side='right') - half_width
    if first.min() < 0 or first.max() + 2 * half_width > len(timestamps):
        raise ValueError(f"the sinc kernel needs {half_width} samples on each side of every target time")
    total, weight_sum = 0.0, 0.0
    for step in range(2 * half_width):
        d = (target_times - timestamps[first + step]) / period
        w = np.where(np.abs(d) < half_width, np.sinc(d) * np.sinc(d / half_width), 0.0)[:, None]
        total, weight_sum = total + w * values[first + step], weight_sum + w
    return total / weight_sum


def pchip(timestamps, values, target_times):
    return PchipInterpolator(timestamps, values)(target_times)


def nearest(timestamps, values, target_times):
    """The default reading as a function: the sample nearest to the time, the earlier one at a tie."""
    j = np.clip(np.searchsorted(timestamps, target_times), 1, len(timestamps) - 1)
    return values[np.where(target_times - timestamps[j - 1] <= timestamps[j] - target_times, j - 1, j)]


FUNCTIONS = dict(linear=linear, cubic=cubic, sinc=sinc, previous=previous, pchip=pchip)


def draw_recordings(times, kern, var_noise, draws, rng):
    """`draws` recordings at `times`: the signal plus white noise. One row for each time."""
    w, v = np.linalg.eigh(kern(times[:, None] - times[None, :]))
    root = v * np.sqrt(np.clip(w, 0.0, None))
    z = root @ rng.standard_normal((len(times), draws))
    return z, z + np.sqrt(var_noise) * rng.standard_normal(z.shape)


# ------------------------------------------------------------------------------------------------
# Part 1. How much of the noise of a sample a value keeps
# ------------------------------------------------------------------------------------------------

def part_1():
    print("Part 1. How much of the noise of a sample a value keeps: the variance of white noise after the")
    print("        reading, for a value that lies `phase` periods after a sample.")
    print("  a) The five kinds.")
    print(f"     {'phase':>5} | " + " ".join(f"{kind:>9}" for kind in KINDS))
    for phase in (0.1, 0.25, 0.5):
        print(f"     {phase:5.2f} | "
              + " ".join(f"{sum(w * w for w in taps(kind, phase).values()):9.3f}" for kind in KINDS))
    print("  b) The length of the sinc kernel. `storage` is the active information storage of white noise")
    print("     that is read half a period off its samples, with a history of 3 rows. Its truth is 0 bits.")
    print("     `two clocks` is the first row of part 2 a).")
    print(f"     {'reaches':>9} | {'noise kept':>10} {'storage':>9} {'two clocks':>11}")
    kern = kernel('smooth', 10.0)
    ideal = window_mi('ideal', 1, 0.0, kern, 1.0)
    for half_width in (4, 8, 16, 32):
        w = taps('sinc', 0.5, half_width)
        d = []
        for f in PHASES:
            tx, a = reading_from(taps('sinc', f, half_width), [0], f)
            d.append(info_bits(tx, a, np.zeros(1), kern, 1.0))
        print(f"     {half_width:9d} | {sum(x * x for x in w.values()):10.3f} {storage_of_white_noise(w, 3, 0.5):9.3f} "
              f"{deviation(d, ideal)[0]:+10.1f}%")


# ------------------------------------------------------------------------------------------------
# Part 2. Two clocks
# ------------------------------------------------------------------------------------------------

def part_2():
    print("\nPart 2. Two clocks: the information between a window of X and a window of Y, as a deviation in %")
    print("        from a recording of both streams on the clock of the window. Mean over the phase.")
    print("  a) Y is recorded on the clock of the window, and X is read off it.")
    head = f"     {'noise':>8} {'signal':>7} {'over':>5} {'values per':>11} | " + " ".join(f"{kind:>9}" for kind in KINDS)
    print(head)
    signals = [(k, l) for k in ('smooth', 'rough') for l in (0.5, 2.0, 10.0)] if ALL \
        else [('smooth', 10.0), ('smooth', 2.0), ('rough', 2.0)]
    for var_noise in (1.0, 0.1, 0.01):
        for kind_of_signal, ell in signals:
            kern = kernel(kind_of_signal, ell)
            for n in ((1, 5, 15) if ALL else (1, 15)):
                ideal = window_mi('ideal', n, 0.0, kern, var_noise)
                d = [deviation([window_mi(kind, n, f, kern, var_noise) for f in PHASES], ideal)[0] for kind in KINDS]
                print(f"     {var_noise:8g} {kind_of_signal:>7} {ell:5g} {n:11d} | " + " ".join(f"{v:+9.1f}" for v in d))
    print("  b) The two streams share one clock, and the window starts between its samples. Rows of one value.")
    print(head)
    for var_noise in (1.0, 0.1, 0.01):
        for kind_of_signal, ell in signals:
            kern = kernel(kind_of_signal, ell)
            ideal = window_mi('ideal', 1, 0.0, kern, var_noise)
            d = [deviation([window_mi(kind, 1, f, kern, var_noise, both=True) for f in PHASES], ideal)[0]
                 for kind in KINDS]
            print(f"     {var_noise:8g} {kind_of_signal:>7} {ell:5g} {1:11d} | " + " ".join(f"{v:+9.1f}" for v in d))


# ------------------------------------------------------------------------------------------------
# Part 3. Rows of one value in time order
# ------------------------------------------------------------------------------------------------

def part_3():
    print("\nPart 3. Rows of one value in time order. X has the rate of the grid and is read `phase` periods off it.")
    print("  a) X is white noise. Its active information storage is 0 bits.")
    print(f"     {'history':>8} {'phase':>7} | " + " ".join(f"{kind:>9}" for kind in KINDS))
    for k in (1, 3, 10):
        for phase in (0.25, 0.5):
            v = [storage_of_white_noise(taps(kind, phase), k, phase) for kind in KINDS]
            print(f"     {k:8d} {phase:7.2f} | " + " ".join(f"{x:9.3f}" for x in v))
    print("  b) X and Y see one signal, Y one period later, each with white noise. History of 3 rows. Bits,")
    print("     with the mean over the phase.")
    print(f"     {'noise':>6} {'signal':>9} {'over':>5} | {'quantity':>10} {'on the grid':>12} | "
          + " ".join(f"{kind:>9}" for kind in KINDS))
    for var_noise in (1.0, 0.1):
        for kind_of_signal, ell in (('smooth', 10.0), ('rough', 2.0)):
            kern = kernel(kind_of_signal, ell)
            ideal = time_quantities('ideal', 3, 0.0, kern, var_noise, 1.0)
            mean = {kind: {q: np.mean([time_quantities(kind, 3, f, kern, var_noise, 1.0)[q] for f in PHASES])
                           for q in ideal} for kind in KINDS}
            for q, label in (('ais', 'AIS of X'), ('te_xy', 'TE X->Y'), ('te_yx', 'TE Y->X')):
                print(f"     {var_noise:6g} {kind_of_signal:>9} {ell:5g} | {label:>10} {ideal[q]:12.3f} | "
                      + " ".join(f"{mean[kind][q]:9.3f}" for kind in KINDS))


# ------------------------------------------------------------------------------------------------
# Part 4. Missing samples that a kind fills
# ------------------------------------------------------------------------------------------------

def fill_weights(kind, missing, margin=30):
    """`missing` samples in a row are absent, at the times 0 to missing - 1. Returns the times of the
    recorded samples around them and the weights that the kind gives them for each absent sample."""
    nodes = np.array([i for i in range(-margin, missing + margin) if not 0 <= i < missing], dtype=float)
    before, after = int(np.flatnonzero(nodes == -1)[0]), int(np.flatnonzero(nodes == missing)[0])
    w = np.zeros((missing, len(nodes)))
    if kind == 'linear':
        for j in range(missing):
            f = (j + 1) / (missing + 1)
            w[j, before], w[j, after] = 1.0 - f, f
    elif kind == 'cubic':
        w = CubicSpline(nodes, np.eye(len(nodes)))(np.arange(missing, dtype=float))
    elif kind == 'previous':
        w[:, before] = 1.0
    else:
        raise ValueError(kind)
    return nodes, w


def window_with_a_filled_value(kind, n):
    """A window of n values whose middle sample is absent and filled by the kind. Returns the times
    of the recorded samples that the window uses and the map from them to the window."""
    slot = n // 2
    nodes, w = fill_weights(kind, 1)
    nodes = nodes + slot                                        # the absent sample lies at `slot`
    a = np.zeros((n, len(nodes)))
    for row in range(n):
        if row == slot:
            a[row] = w[0]
        else:
            a[row, int(np.flatnonzero(nodes == row)[0])] = 1.0
    used = np.flatnonzero(np.abs(a).sum(axis=0) > 0)
    return nodes[used], a[:, used]


def fill_error(kind, missing, kern, var_noise):
    """The mean squared distance between a filled value and the value that the sample would have
    had, as a mean over the absent samples and in units of the variance of a sample."""
    nodes, w = fill_weights(kind, missing)
    targets = np.arange(missing, dtype=float)
    cnn = kern(nodes[:, None] - nodes[None, :]) + var_noise * np.eye(len(nodes))
    ctn = kern(targets[:, None] - nodes[None, :])
    error = (1.0 + var_noise) - 2 * np.einsum('ij,ij->i', w, ctn) + np.einsum('ij,jk,ik->i', w, cnn, w)
    return error.mean() / (1.0 + var_noise)


def simulated_fill_error(function, missing, kern, var_noise, draws, rng, margin=30):
    """The same error from simulated recordings, with the kind as a function."""
    t = np.arange(-margin, missing + margin, dtype=float)
    absent = (t >= 0) & (t < missing)
    _, x = draw_recordings(t, kern, var_noise, draws, rng)
    filled = function(t[~absent], x[~absent], t[absent])
    return float(((filled - x[absent]) ** 2).mean() / (1.0 + var_noise))


def part_4(draws=20000, seed=5):
    print("\nPart 4. Missing samples of X that a kind fills.")
    print("  a) One sample in the middle of a window is missing, and Y is complete. The information of the")
    print("     window in % of a complete window. `without` is the window without the value.")
    fills = ('linear', 'cubic', 'previous')
    print(f"     {'noise':>8} {'signal':>7} {'over':>5} {'values per':>11} | {'without':>9} "
          + " ".join(f"{kind:>9}" for kind in fills))
    for var_noise in (1.0, 0.01):
        for kind_of_signal, ell in (('smooth', 10.0), ('smooth', 2.0), ('rough', 2.0)):
            kern = kernel(kind_of_signal, ell)
            for n in (5, 15):
                full = info_bits(np.arange(n, dtype=float), np.eye(n), np.arange(n), kern, var_noise)
                rest = np.array([i for i in range(n) if i != n // 2], dtype=float)
                v = [100 * info_bits(rest, np.eye(n - 1), np.arange(n), kern, var_noise) / full]
                v += [100 * info_bits(*window_with_a_filled_value(kind, n), np.arange(n), kern, var_noise) / full
                      for kind in fills]
                print(f"     {var_noise:8g} {kind_of_signal:>7} {ell:5g} {n:11d} | " + " ".join(f"{x:9.1f}" for x in v))
    print("  b) A pause of several missing samples. The mean squared distance between a filled value and the")
    print("     value that the sample would have had, in units of the variance of a sample. A fill cannot")
    print("     know the noise of the absent sample, so `floor` is the lowest value that any fill can reach.")
    print(f"     pchip is not linear in the samples, so its column comes from {draws} simulated recordings.")
    print(f"     {'noise':>8} {'signal':>7} {'over':>5} {'missing':>8} | {'floor':>7} | "
          + " ".join(f"{kind:>9}" for kind in fills) + f" | {'pchip':>9}")
    rng = np.random.default_rng(seed)
    rows = []
    for var_noise in (1.0, 0.1, 0.01):
        for kind_of_signal, ell in (('smooth', 10.0), ('smooth', 2.0), ('rough', 2.0)):
            kern = kernel(kind_of_signal, ell)
            for missing in (1, 2, 5, 20):
                v = [fill_error(kind, missing, kern, var_noise) for kind in fills]
                p = simulated_fill_error(pchip, missing, kern, var_noise, draws, rng)
                rows.append(dict(zip(fills, v), pchip=p))
                print(f"     {var_noise:8g} {kind_of_signal:>7} {ell:5g} {missing:8d} | {var_noise / (1.0 + var_noise):7.3f} | "
                      + " ".join(f"{x:9.3f}" for x in v) + f" | {p:9.3f}")
    lowest_of_three = [min(fills, key=row.get) for row in rows]
    lowest_of_four = [min(row, key=row.get) for row in rows]
    print(f"     The kind with the lowest error, in the {len(rows)} rows. Of the three kinds with a formula: "
          + ", ".join(f"{kind} {lowest_of_three.count(kind)}" for kind in fills) + ".")
    print("     With pchip counted: " + ", ".join(f"{kind} {lowest_of_four.count(kind)}" for kind in rows[0]) + ".")
    print("     The largest error of a kind, as a multiple of the lowest error of its row: "
          + ", ".join(f"{kind} {max(row[kind] / min(row.values()) for row in rows):.1f}" for kind in rows[0]) + ".")
    print("     The error of pchip as a multiple of the error of the line: "
          f"{min(row['pchip'] / row['linear'] for row in rows):.2f} to {max(row['pchip'] / row['linear'] for row in rows):.2f}.")


# ------------------------------------------------------------------------------------------------
# Part 5. A clock with jitter
# ------------------------------------------------------------------------------------------------

def part_5(clocks=40, draws=500, seed=7, margin=40, values=20):
    print("\nPart 5. A clock with jitter. Every time stamp lies up to `jitter` periods off its regular place, and")
    print("        the stamps are right. A value is read half a period after a regular place. The mean squared")
    print("        distance between the value and the signal at its time, in units of the noise variance of a")
    print(f"        sample. A recorded sample at that time would have 1. From {clocks} clocks with {draws} recordings each.")
    readings = dict(nearest=nearest, linear=linear, cubic=cubic, sinc=sinc, pchip=pchip)
    print(f"     {'noise':>8} {'signal':>7} {'over':>5} {'jitter':>7} | " + " ".join(f"{name:>9}" for name in readings))
    rng = np.random.default_rng(seed)
    regular = np.arange(-margin, values + margin, dtype=float)
    at = np.arange(values) + 0.5
    for var_noise, kind_of_signal, ell in ((1.0, 'smooth', 10.0), (0.01, 'smooth', 10.0), (0.01, 'smooth', 2.0)):
        kern = kernel(kind_of_signal, ell)
        for jitter in (0.0, 0.1, 0.25, 0.4):
            error = dict.fromkeys(readings, 0.0)
            for _ in range(clocks):
                stamps = regular + rng.uniform(-jitter, jitter, len(regular))
                z, x = draw_recordings(np.concatenate([stamps, at]), kern, var_noise, draws, rng)
                for name, function in readings.items():
                    read = function(stamps, x[:len(stamps)], at)
                    error[name] += float(((read - z[len(stamps):]) ** 2).mean()) / (clocks * var_noise)
            print(f"     {var_noise:8g} {kind_of_signal:>7} {ell:5g} {jitter:7.2f} | "
                  + " ".join(f"{error[name]:9.3f}" for name in readings))


# ------------------------------------------------------------------------------------------------
# The check by simulation
# ------------------------------------------------------------------------------------------------

def check_by_simulation(draws=200000, seed=3, n=5, margin=24):
    """Run the kinds as functions on simulated recordings and compare with the formulas."""
    rng = np.random.default_rng(seed)
    print(f"Check by simulation, with the kinds as functions f(timestamps, values, target_times).")
    print(f"  a) Part 2 a) with windows of {n} values, from {draws} simulated windows: bits from the simulated")
    print("     windows, and bits from the formula.")
    names = ('linear', 'cubic', 'sinc', 'previous')
    print(f"     {'noise':>6} {'signal':>7} {'over':>5} {'phase':>6} | " + " | ".join(f"{name:^15}" for name in names))
    slots = np.arange(n, dtype=float)
    for var_noise, kind_of_signal, ell in ((1.0, 'smooth', 10.0), (0.1, 'rough', 2.0)):
        kern = kernel(kind_of_signal, ell)
        for phase in (0.5, 0.25):
            tx = np.arange(-margin, n + margin) - phase
            times = np.concatenate([tx, slots])
            z, _ = draw_recordings(times, kern, var_noise, draws, rng)
            x = z[:len(tx)] + np.sqrt(var_noise) * rng.standard_normal((len(tx), draws))
            y = z[len(tx):] + np.sqrt(var_noise) * rng.standard_normal((n, draws))
            cells = []
            for name in names:
                wx = FUNCTIONS[name](tx, x, slots)
                s = np.cov(np.vstack([wx, y]))
                cells.append(f"{mi_bits(s, range(n), range(n, 2 * n)):.4f}  "
                             f"{window_mi(name, n, phase, kern, var_noise):.4f}")
            print(f"     {var_noise:6g} {kind_of_signal:>7} {ell:5g} {phase:6.2f} | " + " | ".join(f"{c:^15}" for c in cells))
    print(f"  b) Part 4 b), from {draws // 10} simulated recordings: the error from the simulation, and the error")
    print("     from the formula.")
    fills = ('linear', 'cubic', 'previous')
    print(f"     {'noise':>6} {'signal':>7} {'over':>5} {'missing':>8} | " + " | ".join(f"{name:^15}" for name in fills))
    for var_noise, kind_of_signal, ell in ((1.0, 'smooth', 10.0), (0.01, 'smooth', 2.0)):
        kern = kernel(kind_of_signal, ell)
        for missing in (1, 5, 20):
            cells = [f"{simulated_fill_error(FUNCTIONS[name], missing, kern, var_noise, draws // 10, rng):.3f}  "
                     f"{fill_error(name, missing, kern, var_noise):.3f}" for name in fills]
            print(f"     {var_noise:6g} {kind_of_signal:>7} {ell:5g} {missing:8d} | " + " | ".join(f"{c:^15}" for c in cells))
    print("  c) The noise that a value keeps half a period after a sample, from white noise of 400000 samples.")
    x = rng.standard_normal((400000, 1))
    t = np.arange(len(x), dtype=float)
    targets = t[50:-50] + 0.5
    print("     " + ", ".join(f"{name} {FUNCTIONS[name](t, x, targets).var():.3f}" for name in FUNCTIONS))


if __name__ == '__main__':
    if '--check' in sys.argv:
        check_by_simulation()
    else:
        part_1()
        part_2()
        part_3()
        part_4()
        part_5()
