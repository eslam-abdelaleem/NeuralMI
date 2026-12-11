"""Which samples each row holds, for every kind of signal and every way in which two clocks can differ.

The audit of 10 Dec 2026 had not tested the rows of a call against data with a known content. This script does.
The value of a continuous sample is its sample number, the label of a categorical sample is its sample number
modulo 50, and a spike signal has a known number of spikes in each bin. A row therefore shows which samples it
holds. For each case the script builds the rows with `nmi.data.create_dataset` and compares every row with the
written rule of its kind of signal:

- a continuous window starts with the sample nearest to its start, the earlier one within a twentieth of a period
  of the middle, and holds samples that follow each other inside one stretch (W-13, item 3);
- a categorical window holds in each slot the label whose stamp is nearest to the start of the slot, and the later
  slot takes a label at a tie (G-31);
- a window of binned spikes holds in each bin the number of the spikes inside that bin;
- a window of spike times holds the time of each spike since its start. A spike on the start is left out on both
  sides, because W-11 covers it.

The checker compares two times with a tolerance of a millionth of a period, as the plan asks (W-13, item 1). It
counts a window as wrongly dropped when it lies between the first and the last kept window and every signal has
its samples there. Part 1 takes two signals on a clock in eleven situations and three windows. Part 2 puts spikes
beside a signal on a clock. Part 3 counts the rows of a categorical signal that hold the labels of the samples of
the continuous signal beside it, when both have the same time stamps. Part 4 repeats part 3 with the default
encoding on a slow label at 30 Hz.

Run it with `python plan/part2/established/rows_of_every_path.py 2>/dev/null`. It takes about a minute. The lines
below are its output of 10 Dec 2026 on commit f2a49a2. That output used the earlier rule for a categorical window,
the slot that a stamp falls in. F-32 changed the rule of the script to G-31 on 11 Dec 2026. Its paragraph
**As executed** in `6_audit_fixes.md` gives the output after the change.

Part 1 | two signals on a clock
continuous beside continuous | the same stamps | right in 3 of 3 windows
continuous beside continuous | the second starts 3 samples later | right in 3 of 3 windows
continuous beside continuous | the second is 0.3 periods late | right in 3 of 3 windows
continuous beside continuous | the second is 0.7 periods late | right in 3 of 3 windows
continuous beside continuous | the second has half the rate | right in 3 of 3 windows
continuous beside continuous | one pause of 30 s in both | right in 3 of 3 windows
continuous beside continuous | the second misses 50 samples | right in 3 of 3 windows
continuous beside continuous | jitter of 5% of a period in both | right in 3 of 3 windows
continuous beside continuous | a sample_rate in place of stamps | right in 3 of 3 windows
continuous beside continuous | stamps that start at 1.7e9 | right in 3 of 3 windows
continuous beside continuous | both start 3 samples late (stamps from 0.03) | right in 3 of 3 windows
continuous beside categorical | the same stamps | right in 3 of 3 windows
continuous beside categorical | the second starts 3 samples later | WRONG in 3 of 3 windows | 1 sample: 1859 of 1997 windows kept, 1746 rows break the rule, 137 windows dropped with their samples present ; 5 samples: 399 of 399 windows kept, 93 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1993 of 1993 windows kept, 1880 rows break the rule, 0 windows dropped with their samples present
continuous beside categorical | the second is 0.3 periods late | right in 3 of 3 windows
continuous beside categorical | the second is 0.7 periods late | right in 3 of 3 windows
continuous beside categorical | the second has half the rate | WRONG in 3 of 3 windows | 1 sample: 1098 of 2000 windows kept, 98 rows break the rule, 0 windows dropped with their samples present ; 5 samples: 400 of 400 windows kept, 95 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1996 of 1996 windows kept, 220 rows break the rule, 0 windows dropped with their samples present
continuous beside categorical | one pause of 30 s in both | WRONG in 3 of 3 windows | 1 sample: 1864 of 5000 windows kept, 0 rows break the rule, 136 windows dropped with their samples present ; 5 samples: 400 of 1000 windows kept, 102 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1992 of 4996 windows kept, 136 rows break the rule, 0 windows dropped with their samples present
continuous beside categorical | the second misses 50 samples | WRONG in 2 of 3 windows | 5 samples: 391 of 400 windows kept, 65 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1951 of 1996 windows kept, 1 rows break the rule, 0 windows dropped with their samples present
continuous beside categorical | jitter of 5% of a period in both | right in 3 of 3 windows
continuous beside categorical | a sample_rate in place of stamps | right in 3 of 3 windows
continuous beside categorical | stamps that start at 1.7e9 | WRONG in 2 of 3 windows | 5 samples: 400 of 400 windows kept, 3 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1996 of 1996 windows kept, 11 rows break the rule, 0 windows dropped with their samples present
continuous beside categorical | both start 3 samples late (stamps from 0.03) | right in 3 of 3 windows
categorical beside continuous | the same stamps | right in 3 of 3 windows
categorical beside continuous | the second starts 3 samples later | WRONG in 3 of 3 windows | 1 sample: 1859 of 1997 windows kept, 1746 rows break the rule, 137 windows dropped with their samples present ; 5 samples: 399 of 399 windows kept, 93 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1993 of 1993 windows kept, 1880 rows break the rule, 0 windows dropped with their samples present
categorical beside continuous | the second is 0.3 periods late | right in 3 of 3 windows
categorical beside continuous | the second is 0.7 periods late | WRONG in 1 of 3 windows | 5 samples: 399 of 399 windows kept, 101 rows break the rule, 0 windows dropped with their samples present
categorical beside continuous | the second has half the rate | WRONG in 1 of 3 windows | 5 samples: 400 of 400 windows kept, 66 rows break the rule, 0 windows dropped with their samples present
categorical beside continuous | one pause of 30 s in both | WRONG in 3 of 3 windows | 1 sample: 1864 of 5000 windows kept, 0 rows break the rule, 136 windows dropped with their samples present ; 5 samples: 400 of 1000 windows kept, 102 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1992 of 4996 windows kept, 136 rows break the rule, 0 windows dropped with their samples present
categorical beside continuous | the second misses 50 samples | WRONG in 1 of 3 windows | 5 samples: 390 of 400 windows kept, 64 rows break the rule, 0 windows dropped with their samples present
categorical beside continuous | jitter of 5% of a period in both | right in 3 of 3 windows
categorical beside continuous | a sample_rate in place of stamps | right in 3 of 3 windows
categorical beside continuous | stamps that start at 1.7e9 | WRONG in 2 of 3 windows | 5 samples: 400 of 400 windows kept, 3 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1996 of 1996 windows kept, 11 rows break the rule, 0 windows dropped with their samples present
categorical beside continuous | both start 3 samples late (stamps from 0.03) | right in 3 of 3 windows
categorical beside categorical | the same stamps | right in 3 of 3 windows
categorical beside categorical | the second starts 3 samples later | WRONG in 3 of 3 windows | 1 sample: 1859 of 1997 windows kept, 3492 rows break the rule, 137 windows dropped with their samples present ; 5 samples: 399 of 399 windows kept, 186 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1993 of 1993 windows kept, 3760 rows break the rule, 0 windows dropped with their samples present
categorical beside categorical | the second is 0.3 periods late | right in 3 of 3 windows
categorical beside categorical | the second is 0.7 periods late | WRONG in 1 of 3 windows | 5 samples: 399 of 399 windows kept, 101 rows break the rule, 0 windows dropped with their samples present
categorical beside categorical | the second has half the rate | WRONG in 3 of 3 windows | 1 sample: 1098 of 2000 windows kept, 98 rows break the rule, 0 windows dropped with their samples present ; 5 samples: 400 of 400 windows kept, 161 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1996 of 1996 windows kept, 220 rows break the rule, 0 windows dropped with their samples present
categorical beside categorical | one pause of 30 s in both | WRONG in 3 of 3 windows | 1 sample: 1864 of 5000 windows kept, 0 rows break the rule, 136 windows dropped with their samples present ; 5 samples: 400 of 1000 windows kept, 204 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 2000 of 4996 windows kept, 272 rows break the rule, 0 windows dropped with their samples present
categorical beside categorical | the second misses 50 samples | WRONG in 2 of 3 windows | 5 samples: 391 of 400 windows kept, 129 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1951 of 1996 windows kept, 1 rows break the rule, 0 windows dropped with their samples present
categorical beside categorical | jitter of 5% of a period in both | WRONG in 2 of 3 windows | 5 samples: 400 of 400 windows kept, 3 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1996 of 1996 windows kept, 11 rows break the rule, 0 windows dropped with their samples present
categorical beside categorical | a sample_rate in place of stamps | right in 3 of 3 windows
categorical beside categorical | stamps that start at 1.7e9 | WRONG in 2 of 3 windows | 5 samples: 400 of 400 windows kept, 6 rows break the rule, 0 windows dropped with their samples present ; 5 samples that step by 1: 1996 of 1996 windows kept, 22 rows break the rule, 0 windows dropped with their samples present
categorical beside categorical | both start 3 samples late (stamps from 0.03) | right in 3 of 3 windows
Part 2 | spikes beside a signal on a clock
spikes beside continuous | bins of 0.01 s, the same clock | right in 3 of 3 windows
continuous beside spikes | bins of 0.01 s, the same clock | right in 3 of 3 windows
spikes beside continuous | bins of 0.01 s, the second starts 3 samples later | right in 3 of 3 windows
continuous beside spikes | bins of 0.01 s, the second starts 3 samples later | right in 3 of 3 windows
spikes beside continuous | bins of 0.01 s, the second is 0.3 periods late | WRONG in 3 of 3 windows | 2 samples: 999 of 999 windows kept, 16 rows break the rule, 0 windows dropped with their samples present ; 6 samples: 333 of 333 windows kept, 1 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 997 of 997 windows kept, 36 rows break the rule, 0 windows dropped with their samples present
continuous beside spikes | bins of 0.01 s, the second is 0.3 periods late | WRONG in 3 of 3 windows | 2 samples: 999 of 999 windows kept, 16 rows break the rule, 0 windows dropped with their samples present ; 6 samples: 333 of 333 windows kept, 1 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 997 of 997 windows kept, 36 rows break the rule, 0 windows dropped with their samples present
spikes beside continuous | bins of 0.02 s | right in 3 of 3 windows
continuous beside spikes | bins of 0.02 s | right in 3 of 3 windows
spikes beside continuous | bins of 0.01 s, one spike on the edge of each bin | WRONG in 3 of 3 windows | 2 samples: 1000 of 1000 windows kept, 660 rows break the rule, 0 windows dropped with their samples present ; 6 samples: 333 of 333 windows kept, 143 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 998 of 998 windows kept, 785 rows break the rule, 0 windows dropped with their samples present
continuous beside spikes | bins of 0.01 s, one spike on the edge of each bin | WRONG in 3 of 3 windows | 2 samples: 1000 of 1000 windows kept, 660 rows break the rule, 0 windows dropped with their samples present ; 6 samples: 333 of 333 windows kept, 143 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 998 of 998 windows kept, 785 rows break the rule, 0 windows dropped with their samples present
spikes beside continuous | bins of 0.01 s, one pause of 30 s in both | right in 3 of 3 windows
continuous beside spikes | bins of 0.01 s, one pause of 30 s in both | right in 3 of 3 windows
spikes beside continuous | bins of 0.01 s, times that start at 1.7e9 | right in 3 of 3 windows
continuous beside spikes | bins of 0.01 s, times that start at 1.7e9 | right in 3 of 3 windows
spikes beside continuous | spike times without bins, the same clock | right in 3 of 3 windows
continuous beside spikes | spike times without bins, the same clock | right in 3 of 3 windows
spikes beside continuous | spike times without bins, the second is 0.3 periods late | right in 3 of 3 windows
continuous beside spikes | spike times without bins, the second is 0.3 periods late | right in 3 of 3 windows
spikes beside categorical | bins of 0.01 s, the same clock | right in 3 of 3 windows
categorical beside spikes | bins of 0.01 s, the same clock | right in 3 of 3 windows
spikes beside categorical | bins of 0.01 s, the second starts 3 samples later | WRONG in 2 of 3 windows | 2 samples: 998 of 998 windows kept, 941 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 996 of 996 windows kept, 939 rows break the rule, 0 windows dropped with their samples present
categorical beside spikes | bins of 0.01 s, the second starts 3 samples later | WRONG in 2 of 3 windows | 2 samples: 998 of 998 windows kept, 941 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 996 of 996 windows kept, 939 rows break the rule, 0 windows dropped with their samples present
spikes beside categorical | bins of 0.01 s, the second is 0.3 periods late | WRONG in 3 of 3 windows | 2 samples: 999 of 999 windows kept, 16 rows break the rule, 0 windows dropped with their samples present ; 6 samples: 333 of 333 windows kept, 1 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 997 of 997 windows kept, 36 rows break the rule, 0 windows dropped with their samples present
categorical beside spikes | bins of 0.01 s, the second is 0.3 periods late | WRONG in 3 of 3 windows | 2 samples: 999 of 999 windows kept, 16 rows break the rule, 0 windows dropped with their samples present ; 6 samples: 333 of 333 windows kept, 1 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 997 of 997 windows kept, 36 rows break the rule, 0 windows dropped with their samples present
spikes beside categorical | bins of 0.02 s | right in 3 of 3 windows
categorical beside spikes | bins of 0.02 s | right in 3 of 3 windows
spikes beside categorical | bins of 0.01 s, one spike on the edge of each bin | WRONG in 3 of 3 windows | 2 samples: 1000 of 1000 windows kept, 660 rows break the rule, 0 windows dropped with their samples present ; 6 samples: 333 of 333 windows kept, 143 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 998 of 998 windows kept, 785 rows break the rule, 0 windows dropped with their samples present
categorical beside spikes | bins of 0.01 s, one spike on the edge of each bin | WRONG in 3 of 3 windows | 2 samples: 1000 of 1000 windows kept, 660 rows break the rule, 0 windows dropped with their samples present ; 6 samples: 333 of 333 windows kept, 143 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 998 of 998 windows kept, 785 rows break the rule, 0 windows dropped with their samples present
spikes beside categorical | bins of 0.01 s, one pause of 30 s in both | WRONG in 2 of 3 windows | 2 samples: 999 of 2499 windows kept, 68 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 999 of 2497 windows kept, 68 rows break the rule, 0 windows dropped with their samples present
categorical beside spikes | bins of 0.01 s, one pause of 30 s in both | WRONG in 2 of 3 windows | 2 samples: 999 of 2499 windows kept, 68 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 999 of 2497 windows kept, 68 rows break the rule, 0 windows dropped with their samples present
spikes beside categorical | bins of 0.01 s, times that start at 1.7e9 | WRONG in 2 of 3 windows | 6 samples: 333 of 333 windows kept, 2 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 997 of 997 windows kept, 5 rows break the rule, 0 windows dropped with their samples present
categorical beside spikes | bins of 0.01 s, times that start at 1.7e9 | WRONG in 2 of 3 windows | 6 samples: 333 of 333 windows kept, 2 rows break the rule, 0 windows dropped with their samples present ; 6 samples that step by 2: 997 of 997 windows kept, 5 rows break the rule, 0 windows dropped with their samples present
spikes beside categorical | spike times without bins, the same clock | right in 3 of 3 windows
categorical beside spikes | spike times without bins, the same clock | right in 3 of 3 windows
spikes beside categorical | spike times without bins, the second is 0.3 periods late | right in 3 of 3 windows
categorical beside spikes | spike times without bins, the second is 0.3 periods late | right in 3 of 3 windows
Parts 1 and 2 | 240 cases, 164 follow the rule of their kind of signal, 76 do not
Part 3 | a categorical signal that shares its time stamps with a continuous signal
jitter of 0.0% of a period, a window of 5 samples | 400 of 400 windows kept, 400 rows hold the labels of the samples of X, 0 rows have an empty slot
jitter of 0.1% of a period, a window of 5 samples | 400 of 400 windows kept, 0 rows hold the labels of the samples of X, 292 rows have an empty slot
jitter of 1.0% of a period, a window of 5 samples | 400 of 400 windows kept, 2 rows hold the labels of the samples of X, 353 rows have an empty slot
jitter of 5.0% of a period, a window of 5 samples | 400 of 400 windows kept, 1 rows hold the labels of the samples of X, 346 rows have an empty slot
jitter of 20.0% of a period, a window of 5 samples | 342 of 400 windows kept, 0 rows hold the labels of the samples of X, 262 rows have an empty slot
jitter of 5.0% of a period, a window of 1 sample | 1664 of 2000 windows kept, 1226 rows hold the labels of the samples of X, 0 rows have an empty slot
labels on a second clock that is 0.3 periods late, jitter of 5.0% in both, a window of 5 samples | 399 of 399 windows kept, 399 rows hold the labels of the samples of X, 0 rows have an empty slot
Part 4 | the default encoding on a slow label at 30 Hz, with the same time stamps for both signals
jitter of 0.0% of a period, a window of 15 frames | 600 of 600 windows kept, 0 rows hold another label than most of their frames
jitter of 0.0% of a period, a window of 3 frames | 3000 of 3000 windows kept, 0 rows hold another label than most of their frames
jitter of 0.0% of a period, a window of 1 frame | 9000 of 9000 windows kept, 0 rows hold another label than most of their frames
jitter of 0.1% of a period, a window of 15 frames | 600 of 600 windows kept, 3 rows hold another label than most of their frames
jitter of 0.1% of a period, a window of 3 frames | 3000 of 3000 windows kept, 27 rows hold another label than most of their frames
jitter of 0.1% of a period, a window of 1 frame | 8113 of 9000 windows kept, 60 rows hold another label than most of their frames
jitter of 1.0% of a period, a window of 15 frames | 600 of 600 windows kept, 10 rows hold another label than most of their frames
jitter of 1.0% of a period, a window of 3 frames | 3000 of 3000 windows kept, 122 rows hold another label than most of their frames
jitter of 1.0% of a period, a window of 1 frame | 6799 of 9000 windows kept, 348 rows hold another label than most of their frames
"""
import itertools
import sys
import warnings

import numpy as np

import neural_mi as nmi

RATE, N, K = 100.0, 2000, 50
P = 1.0 / RATE
TOL = 1e-6


class Signal:
    """A signal with a known content: its record for the call, and what a window that starts at a time holds."""

    def __init__(self, kind, stamps=None, rate=None, period=P, bin_size=None, spikes=None, labels_or_values=None):
        self.kind, self.stamps, self.rate, self.period, self.bin_size, self.spikes = kind, stamps, rate, period, bin_size, spikes
        self.number = labels_or_values                                 # the sample number of each sample
        self.n_labels = int((labels_or_values % K).max()) + 1 if kind == 'categorical' else None

    def record(self):
        if self.kind == 'continuous':
            data = self.number.astype(float).reshape(-1, 1)
            return nmi.Continuous(data, sample_rate=self.rate) if self.rate else nmi.Continuous(data, timestamps=self.stamps)
        if self.kind == 'categorical':
            labels = self.number % K
            if self.rate:
                return nmi.Categorical(labels, sample_rate=self.rate, encoding_method='full_trajectory')
            return nmi.Categorical(labels, timestamps=self.stamps, encoding_method='full_trajectory')
        return nmi.Spikes([self.spikes], bin_size=self.bin_size) if self.bin_size else nmi.Spikes([self.spikes])

    # ---- what the library returned, as numbers that can be compared
    def read(self, row):
        row = np.asarray(row, dtype=float)[0]
        if self.kind == 'continuous':
            return np.rint(row).astype(int)
        if self.kind == 'categorical':
            slots = row.reshape(-1, self.n_labels)
            return np.where(slots.sum(1) > 0, slots.argmax(1), -1)
        if self.bin_size:
            return np.rint(row).astype(int)
        return np.round(row[row > 1e-6], 6)

    # ---- what the written rule gives for a window that starts at `start`
    def stretch_of(self, index):
        pauses = np.diff(self.stamps) > 1.5 * self.period * (1 + TOL)
        return int(pauses[:index].sum())

    def expected(self, start, width, n_slots):
        if self.kind == 'continuous':
            s = self.stamps
            right = int(np.searchsorted(s, start, side='right'))
            left = right - 1
            if left < 0:
                first = 0 if s[0] - start < 0.45 * self.period else None
            elif right >= len(s):
                first = left if start - s[left] <= 0.55 * self.period * (1 + TOL) else None
            elif self.stretch_of(left) != self.stretch_of(right):
                first = left if start - s[left] <= 0.55 * self.period else (right if s[right] - start < 0.45 * self.period else None)
            else:
                share = (start - s[left]) / (s[right] - s[left])
                first = left if share <= 0.55 + TOL else right
            if first is None or first + n_slots > len(s) or self.stretch_of(first) != self.stretch_of(first + n_slots - 1):
                return None
            return self.number[first:first + n_slots]
        if self.kind == 'categorical':
            out = np.full(n_slots, -1)
            for slot in range(n_slots):
                inside = np.flatnonzero((self.stamps >= start + (slot - 0.5) * self.period - TOL * self.period)
                                        & (self.stamps < start + (slot + 0.5) * self.period - TOL * self.period))
                if len(inside):
                    out[slot] = self.number[inside[-1]] % K
            return out if (out >= 0).sum() >= max(1, int(np.ceil(0.2 * n_slots))) else None
        if self.bin_size:
            edges = start + np.arange(n_slots + 1) * self.bin_size - TOL * self.bin_size
            counts = np.array([int(((self.spikes >= a) & (self.spikes < b)).sum()) for a, b in zip(edges[:-1], edges[1:])])
            return counts
        inside = self.spikes[(self.spikes >= start - TOL * P) & (self.spikes < start + width - TOL * P)]
        return np.round(inside - start, 6)

    def matches(self, got, want):
        if want is None:
            return False
        if self.kind == 'spike' and not self.bin_size:
            want = want[want > 1e-6]                                    # a spike on the start is stored as 0 (W-11)
            return len(got) == len(want) and np.allclose(got, want, atol=2e-6)
        return len(got) == len(want) and bool(np.all(np.asarray(got) == np.asarray(want)))


def continuous(stamps=None, rate=None, period=P, numbers=None):
    numbers = np.arange(len(stamps)) if numbers is None else numbers
    return Signal('continuous', stamps=stamps, rate=rate, period=period, labels_or_values=numbers)


def categorical(stamps=None, rate=None, period=P, numbers=None):
    numbers = np.arange(len(stamps)) if numbers is None else numbers
    return Signal('categorical', stamps=stamps, rate=rate, period=period, labels_or_values=numbers)


def spikes(bin_size, start=0.0, stop=N * P, on_edges=False, shift=0.0, pause=None):
    """One neuron. Bin k of 0.01 s holds k modulo 3 spikes, in the middle of the bin. With `on_edges` it holds one
    spike exactly on its first edge."""
    times = []
    for k in range(int(round(start / P)), int(round(stop / P))):
        if on_edges:
            times.append(k * P)
        else:
            count = k % 3
            times.extend([(k + 0.5) * P] if count == 1 else [(k + 0.3) * P, (k + 0.6) * P] if count == 2 else [])
    times = np.array(times) + shift
    if pause is not None:
        times = np.where(times >= pause[0], times + pause[1], times)
    return Signal('spike', bin_size=bin_size, spikes=np.sort(times))


def check(a, b, window, step=None):
    """Build the rows of `a` beside `b` and compare each row of each signal with the rule."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            rows = nmi.data.create_dataset(a.record(), b.record(), window_size=window, **({'step_size': step} if step else {}))
        except Exception as exc:
            return dict(stops=f"{type(exc).__name__}: {str(exc)[:120]}")
    starts = np.asarray(rows.window_times, dtype=float)
    kept = rows.n_windows_retained
    if len(starts) != kept:
        return dict(stops=f"window_times has {len(starts)} entries for {kept} rows")
    wrong = {}
    first_wrong = None
    for key, sig in (('x', a), ('y', b)):
        data = np.asarray(rows.stream(key).data)
        bad = 0
        for r in range(kept):
            got = sig.read(data[r])
            n_slots = len(got) if not (sig.kind == 'spike' and not sig.bin_size) else 0
            want = sig.expected(starts[r], window, n_slots)
            if not sig.matches(got, want):
                bad += 1
                if first_wrong is None:
                    first_wrong = f"{key} row {r} at {starts[r]:.6g}: got {np.asarray(got)[:6].tolist()}, the rule gives {None if want is None else np.asarray(want)[:6].tolist()}"
        wrong[key] = bad
    # the windows between the first and the last kept one that the library dropped
    missing = 0
    if kept >= 2:
        distance = step or window
        n_between = int(round((starts[-1] - starts[0]) / distance)) + 1
        have = set(np.rint((starts - starts[0]) / distance).astype(int).tolist())
        for k in range(n_between):
            if k in have:
                continue
            start = starts[0] + k * distance
            full = True
            for key, sig in (('x', a), ('y', b)):
                width = np.asarray(rows.stream(key).data).shape[-1]
                n_slots = width // sig.n_labels if sig.kind == 'categorical' else width
                want = sig.expected(start, window, n_slots)
                if want is None or (sig.kind == 'spike' and len(np.atleast_1d(want)) == 0) or (sig.kind == 'spike' and sig.bin_size and want.sum() == 0):
                    full = False
            missing += full
    return dict(kept=kept, built=rows.n_windows_built, wrong_x=wrong['x'], wrong_y=wrong['y'], missing=missing,
                warnings=len(caught), first=first_wrong)


t = np.arange(N) * P
rng = np.random.default_rng(0)
pause_at = N // 2
t_pause = np.where(np.arange(N) >= pause_at, t + 30.0, t)
KINDS = {'continuous': continuous, 'categorical': categorical}

# the ways in which the clock of the second signal differs from the clock of the first one
def situations(make_a, make_b):
    yield 'the same stamps', make_a(t), make_b(t)
    yield 'the second starts 3 samples later', make_a(t), make_b(t[3:], numbers=np.arange(3, N))
    yield 'the second is 0.3 periods late', make_a(t), make_b(t + 0.3 * P)
    yield 'the second is 0.7 periods late', make_a(t), make_b(t + 0.7 * P)
    yield 'the second has half the rate', make_a(t), make_b(t[::2], period=2 * P, numbers=np.arange(0, N, 2))
    yield 'one pause of 30 s in both', make_a(t_pause), make_b(t_pause)
    yield 'the second misses 50 samples', make_a(t), make_b(np.delete(t, np.arange(1000, 1050)), numbers=np.delete(np.arange(N), np.arange(1000, 1050)))
    yield 'jitter of 5% of a period in both', make_a(t + rng.normal(0, 0.05 * P, N)), make_b(t + rng.normal(0, 0.05 * P, N))
    yield 'a sample_rate in place of stamps', make_a(t, rate=RATE), make_b(t, rate=RATE)
    yield 'stamps that start at 1.7e9', make_a(t + 1.7e9), make_b(t + 1.7e9)
    yield 'both start 3 samples late (stamps from 0.03)', make_a(t + 0.03), make_b(t + 0.03)


def report(pair, situation, cases):
    """One line for a pair of signals in one situation: right in every window, or what breaks in each window."""
    parts, right = [], 0
    for w_label, a, b, window, step in cases:
        r = check(a, b, window, step)
        if 'stops' in r:
            parts.append(f"{w_label}: stops, {r['stops']}")
        elif r['wrong_x'] or r['wrong_y'] or r['missing']:
            parts.append(f"{w_label}: {r['kept']} of {r['built']} windows kept, {r['wrong_x'] + r['wrong_y']} rows break the rule, "
                         f"{r['missing']} windows dropped with their samples present")
        else:
            right += 1
    TOTAL['cases'] += len(cases)
    TOTAL['right'] += right
    if right == len(cases):
        print(f"{pair} | {situation} | right in {right} of {len(cases)} windows")
    else:
        print(f"{pair} | {situation} | WRONG in {len(cases) - right} of {len(cases)} windows | " + ' ; '.join(parts))


TOTAL = dict(cases=0, right=0)
WINDOWS = ((P, None, '1 sample'), (5 * P, None, '5 samples'), (5 * P, P, '5 samples that step by 1'))
print("Part 1 | two signals on a clock")
for (kind_a, make_a), (kind_b, make_b) in itertools.product(KINDS.items(), KINDS.items()):
    for label, a, b in situations(make_a, make_b):
        report(f"{kind_a} beside {kind_b}", label, [(w_label, a, b, window, step) for window, step, w_label in WINDOWS])

print("Part 2 | spikes beside a signal on a clock")
SPIKE_WINDOWS = ((2 * P, None, '2 samples'), (6 * P, None, '6 samples'), (6 * P, 2 * P, '6 samples that step by 2'))
for kind_b, make_b in KINDS.items():
    for label, a, b in (('bins of 0.01 s, the same clock', spikes(P), make_b(t)),
                        ('bins of 0.01 s, the second starts 3 samples later', spikes(P), make_b(t[3:], numbers=np.arange(3, N))),
                        ('bins of 0.01 s, the second is 0.3 periods late', spikes(P), make_b(t + 0.3 * P)),
                        ('bins of 0.02 s', spikes(2 * P), make_b(t)),
                        ('bins of 0.01 s, one spike on the edge of each bin', spikes(P, on_edges=True), make_b(t)),
                        ('bins of 0.01 s, one pause of 30 s in both', spikes(P, pause=(pause_at * P, 30.0)), make_b(t_pause)),
                        ('bins of 0.01 s, times that start at 1.7e9', spikes(P, shift=1.7e9), make_b(t + 1.7e9)),
                        ('spike times without bins, the same clock', spikes(None), make_b(t)),
                        ('spike times without bins, the second is 0.3 periods late', spikes(None), make_b(t + 0.3 * P))):
        report(f"spikes beside {kind_b}", label, [(w_label, a, b, window, step) for window, step, w_label in SPIKE_WINDOWS])
        report(f"{kind_b} beside spikes", label, [(w_label, b, a, window, step) for window, step, w_label in SPIKE_WINDOWS])
print(f"Parts 1 and 2 | {TOTAL['cases']} cases, {TOTAL['right']} follow the rule of their kind of signal, {TOTAL['cases'] - TOTAL['right']} do not")

# Part 3: the labels of a signal that shares its time stamps with a continuous signal. The rule of a categorical
# window reads a label by its stamp, so this part counts the rows whose labels are the labels of the samples that the
# continuous window holds.
print("Part 3 | a categorical signal that shares its time stamps with a continuous signal")


def labels_of_the_samples(stamps_x, stamps_labels, window):
    x = np.arange(N, dtype=float).reshape(N, 1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rows = nmi.data.create_dataset(nmi.Continuous(x, timestamps=stamps_x),
                                       nmi.Categorical(np.arange(N) % K, timestamps=stamps_labels, encoding_method='full_trajectory'),
                                       window_size=window)
    samples = np.rint(np.asarray(rows.stream('x').data)[:, 0, :]).astype(int)
    slots = np.asarray(rows.stream('y').data)[:, 0, :].reshape(len(samples), -1, K)
    labels = np.where(slots.sum(2) > 0, slots.argmax(2), -1)
    return (f"{rows.n_windows_retained} of {rows.n_windows_built} windows kept, {int((labels == samples % K).all(1).sum())} rows hold the labels of "
            f"the samples of X, {int((labels < 0).any(1).sum())} rows have an empty slot")


for share in (0.0, 0.001, 0.01, 0.05, 0.2):
    stamps = t + rng.normal(0, share * P, N) if share else t
    print(f"jitter of {share:.1%} of a period, a window of 5 samples | {labels_of_the_samples(stamps, stamps, 5 * P)}")
stamps = t + rng.normal(0, 0.05 * P, N)
print(f"jitter of 5.0% of a period, a window of 1 sample | {labels_of_the_samples(stamps, stamps, P)}")
print(f"labels on a second clock that is 0.3 periods late, jitter of 5.0% in both, a window of 5 samples | "
      f"{labels_of_the_samples(t + rng.normal(0, 0.05 * P, N), t + 0.3 * P + rng.normal(0, 0.05 * P, N), 5 * P)}")

# Part 4: how much of the fault of part 3 the default encoding hides. The labels are four classes of a slow signal at
# 30 Hz, and `encoding_method='majority_vote'` gives a row the most frequent label of its window. The right label of
# a row is the most frequent label of the frames that the continuous window holds.
print("Part 4 | the default encoding on a slow label at 30 Hz, with the same time stamps for both signals")
N4, P4 = 9000, 1 / 30.0
t4 = np.arange(N4) * P4
slow = np.convolve(rng.normal(size=N4 + 59), np.ones(60) / 60, mode='valid')
classes = np.digitize(slow, np.quantile(slow, [0.25, 0.5, 0.75]))
frames = np.arange(N4, dtype=float).reshape(N4, 1)


def other_labels(stamps, window):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rows = nmi.data.create_dataset(nmi.Continuous(frames, timestamps=stamps), nmi.Categorical(classes, timestamps=stamps), window_size=window)
    x_rows = np.asarray(rows.stream('x').data)
    first, width = np.rint(x_rows[:, 0, 0]).astype(int), x_rows.shape[2]
    y_rows = np.asarray(rows.stream('y').data)[:, 0, :]
    label = np.where(y_rows.sum(1) > 0, y_rows.argmax(1), -1)
    right = np.array([np.bincount(classes[f:f + width], minlength=4).argmax() for f in first])
    return f"{rows.n_windows_retained} of {rows.n_windows_built} windows kept, {int((label != right).sum())} rows hold another label than most of their frames"


for share in (0.0, 0.001, 0.01):
    stamps = t4 + rng.normal(0, share * P4, N4) if share else t4
    for window, w_label in ((15 * P4, '15 frames'), (3 * P4, '3 frames'), (P4, '1 frame')):
        print(f"jitter of {share:.1%} of a period, a window of {w_label} | {other_labels(stamps, window)}")

