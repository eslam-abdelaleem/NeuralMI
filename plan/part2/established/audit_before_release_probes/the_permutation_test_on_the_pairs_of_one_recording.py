"""The permutation test on the pairs of the channels of one recording, against known values.

Part 1 is nmi.mi on 1500 rows of three channels. Channel 1 is channel 0 with noise of the same variance, so the two
share 0.5 bits. Channel 2 is independent of both. Part 2 is nmi.transfer_entropy. Channel 1 follows channel 0 by one
sample and channel 2 follows channel 1 by two samples. The exact transfers are 0.5 bits from 0 to 1, 0.1315 bits from 0
to 2 and 0.2925 bits from 1 to 2. Nothing goes from 1 to 0. Part 3 is nmi.mi at the lag 2 on the pairs of a channel with
itself. Channel 0 is an autoregressive process whose samples two steps apart share 0.3803 bits. The samples of channel 1
are independent. Each part prints the estimate and the p-value of each pair from 25 trials of the Gaussian estimator,
for the recording alone and for the recording passed as both signals with the same list of pairs. Part 4 prints the keys
of the trials of a pair.

Run it from the root of the repository:
    python plan/part2/established/audit_before_release_probes/the_permutation_test_on_the_pairs_of_one_recording.py

OUTPUT BEFORE THE STEP F-110
PART 1. mi
  one recording   ValueError: permutation=True needs a second signal, because the null moves `x` against it. The pairs of the channels of one recording move together and leave no null to compute.
  as both signals (0, 1) 0.5138 bits, p 0.038 | (0, 2) 0.0009 bits, p 0.231 | (1, 2) 0.0000 bits, p 0.808
PART 2. transfer_entropy
  one recording   ValueError: permutation=True needs a second signal, because the null moves the source against the target. The pairs of the channels of one recording move together and leave no null to compute.
  as both signals (0, 1) 0.5179 bits, p 0.038 | (0, 2) 0.1381 bits, p 0.038 | (1, 2) 0.2827 bits, p 0.038 | (1, 0) 0.0023 bits, p 0.231
PART 3. mi at the lag 2
  one recording   ValueError: permutation=True needs a second signal, because the null moves `x` against it. The pairs of the channels of one recording move together and leave no null to compute.
  as both signals (0, 0) 0.3971 bits, p 0.038 | (1, 1) 0.0000 bits, p 0.885
PART 4. The keys of the trials
  in the result  [(np.float64(0.0), np.float64(1.0))]
  in the dict    ['(np.float64(0.0), np.float64(1.0))']
OUTPUT AFTER THE STEP F-110
PART 1. mi
  one recording   (0, 1) 0.5138 bits, p 0.038 | (0, 2) 0.0009 bits, p 0.231 | (1, 2) 0.0000 bits, p 0.808
  as both signals (0, 1) 0.5138 bits, p 0.038 | (0, 2) 0.0009 bits, p 0.231 | (1, 2) 0.0000 bits, p 0.808
PART 2. transfer_entropy
  one recording   (0, 1) 0.5179 bits, p 0.038 | (0, 2) 0.1381 bits, p 0.038 | (1, 2) 0.2827 bits, p 0.038 | (1, 0) 0.0023 bits, p 0.231
  as both signals (0, 1) 0.5179 bits, p 0.038 | (0, 2) 0.1381 bits, p 0.038 | (1, 2) 0.2827 bits, p 0.038 | (1, 0) 0.0023 bits, p 0.231
PART 3. mi at the lag 2
  one recording   (0, 0) 0.3971 bits, p 0.038 | (1, 1) 0.0000 bits, p 0.885
  as both signals (0, 0) 0.3971 bits, p 0.038 | (1, 1) 0.0000 bits, p 0.885
PART 4. The keys of the trials
  in the result  [(0, 1)]
  in the dict    ['(0, 1)']
"""
import warnings

import numpy as np

import neural_mi as nmi

warnings.simplefilter('ignore')
nmi.set_verbosity('error')
SETTINGS = dict(estimator=nmi.Estimator('gaussian'), permutation=nmi.Permutation(n_permutations=25), seed=0,
                show_progress=False)


def said(call):
    try:
        frame = call().dataframe
    except Exception as error:
        return f'{type(error).__name__}: {error}'
    first, second = [column for column in frame.columns if column.startswith('channel_')]
    return ' | '.join(f"({row[first]}, {row[second]}) {row['estimate_mean']:.4f} bits, p {row['p_value']:.3f}"
                      for row in frame.to_dict(orient='records'))


if __name__ == '__main__':
    shared = np.random.default_rng(0).normal(size=(1500, 3))
    shared[:, 1] += shared[:, 0]
    pairs = [(0, 1), (0, 2), (1, 2)]
    print('PART 1. mi')
    print('  one recording  ', said(lambda: nmi.mi(shared, pairwise=pairs, **SETTINGS)))
    print('  as both signals', said(lambda: nmi.mi(shared, shared, pairwise=pairs, **SETTINGS)))

    chain = np.random.default_rng(0).normal(size=(1500, 3))
    chain[1:, 1] += chain[:-1, 0]
    chain[2:, 2] += 0.5 * chain[:-2, 1]
    pairs = [(0, 1), (0, 2), (1, 2), (1, 0)]
    over_time = dict(SETTINGS, history_window=3, pairwise=pairs)
    print('PART 2. transfer_entropy')
    print('  one recording  ', said(lambda: nmi.transfer_entropy(chain, **over_time)))
    print('  as both signals', said(lambda: nmi.transfer_entropy(source=chain, target=chain, **over_time)))

    process = np.random.default_rng(1).normal(size=(3000, 2))
    for i in range(1, len(process)):
        process[i, 0] += 0.8 * process[i - 1, 0]
    with_itself = dict(SETTINGS, pairwise=[(0, 0), (1, 1)], lag=2)
    print('PART 3. mi at the lag 2')
    print('  one recording  ', said(lambda: nmi.mi(process, **with_itself)))
    print('  as both signals', said(lambda: nmi.mi(process, process, **with_itself)))

    print('PART 4. The keys of the trials')
    result = nmi.mi(shared, shared, pairwise=[(0, 1)], **SETTINGS)
    print('  in the result ', list(result.details[0]['null_distribution']))
    print('  in the dict   ', list(result.to_dict()['details']['0']['null_distribution']))
