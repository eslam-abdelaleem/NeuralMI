"""Three stimuli and one response in 1500 trials, with the stimuli named by integers and by floats.

Before the step F-112 a label of an integer type was its own column, so the rows had one column for each number from 0 to
the largest label. Labels of another type were numbered 0, 1, 2 in sorted order, so the rows had one column for each
label that occurs. After the step the labels of every type are numbered in sorted order. Part 1 gives the number of the
columns, the estimate of the default network and that of the Gaussian estimator. Part 2 gives the Gaussian estimate of
windows of 4 trials under `full_trajectory`. Their rows have every column once for each trial. Part 3 gives the column
of the label 9 in two recordings of 200 trials. The label 3 does not occur in the second one. Part 4 counts the lines
of the log about the labels for the pairs of four channels of words.

Run it from the root of the repository:
    python plan/part2/established/audit_before_release_probes/integer_labels_as_codes_or_as_places.py

OUTPUT before the step F-112
1. The rows and the estimates of 1500 trials
   integers 0, 1, 2: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   floats 0, 1, 2: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   integers 3, 5, 9: 10 columns, network 0.510 bits, Gaussian 0.530 bits
   floats 3, 5, 9: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   integers -1, 0, 1: The integer labels of the signal `x` must not be negative
   floats -1, 0, 1: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   integers 1001, 1002, 1003: 1004 columns, network 0.504 bits, Gaussian 0.530 bits
   floats 1001, 1002, 1003: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   the exact information of three equally likely stimuli: 0.510 bits
2. The Gaussian estimate of windows of 4 trials under full_trajectory
   integers 0, 1, 2: 2.165 bits
   integers 3, 5, 9: 2.165 bits
   integers 1001, 1002, 1003: The Gaussian estimator needs more rows than the dimensions of a row. It got 374 rows of 4020 dimensions
   floats 1001, 1002, 1003: 2.165 bits
3. The column of the label 9 in a recording with the labels 3, 5, 9 and in one with the labels 5, 9
   integers: column 9 and column 9
   floats: column 2 and column 1
4. The lines of the log about the labels for the 6 pairs of 4 channels of words
   without a test: 13, with 2 trials of the permutation test: 37

OUTPUT after the step F-112
1. The rows and the estimates of 1500 trials
   integers 0, 1, 2: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   floats 0, 1, 2: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   integers 3, 5, 9: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   floats 3, 5, 9: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   integers -1, 0, 1: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   floats -1, 0, 1: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   integers 1001, 1002, 1003: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   floats 1001, 1002, 1003: 3 columns, network 0.508 bits, Gaussian 0.530 bits
   the exact information of three equally likely stimuli: 0.510 bits
2. The Gaussian estimate of windows of 4 trials under full_trajectory
   integers 0, 1, 2: 2.165 bits
   integers 3, 5, 9: 2.165 bits
   integers 1001, 1002, 1003: 2.165 bits
   floats 1001, 1002, 1003: 2.165 bits
3. The column of the label 9 in a recording with the labels 3, 5, 9 and in one with the labels 5, 9
   integers: column 2 and column 1
   floats: column 2 and column 1
4. The lines of the log about the labels for the 6 pairs of 4 channels of words
   without a test: 1, with 2 trials of the permutation test: 1
"""
import logging
import warnings

import numpy as np

import neural_mi as nmi

warnings.simplefilter('ignore')
nmi.set_verbosity('error')
MEANS = np.array([0.0, 1.0, 2.5])
CALL = dict(window_size=1, seed=0, show_progress=False)
GAUSSIAN = nmi.Estimator('gaussian')


def columns(labels):
    return nmi.data.create_dataset(nmi.Categorical(labels), window_size=1).x_data


class LinesAboutLabels(logging.Handler):
    """Counts the lines of the log about the labels of a signal."""
    count = 0

    def emit(self, record):
        self.count += 'labels of the signal' in record.getMessage()


def lines_about_labels(**settings):
    """The number of these lines in a call on the pairs of four channels of words."""
    words = np.array(['left', 'none', 'up'])[np.random.default_rng(0).integers(0, 3, (400, 4))]
    log = logging.getLogger('neural_mi')
    handlers, counter = list(log.handlers), LinesAboutLabels()
    log.handlers = [counter]
    log.setLevel(logging.INFO)
    nmi.mi(nmi.Categorical(words), pairwise=True, window_size=4, estimator=GAUSSIAN, show_progress=False, seed=0,
           **settings)
    log.handlers = handlers
    nmi.set_verbosity('error')
    return counter.count


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    which = rng.integers(0, 3, 1500)
    response = MEANS[which][:, None] + rng.normal(size=(1500, 1))
    print('1. The rows and the estimates of 1500 trials')
    named = {}
    for names in ([0, 1, 2], [3, 5, 9], [-1, 0, 1], [1001, 1002, 1003]):
        for kind in (int, float):
            labels = np.array(names, dtype=kind)[which]
            name = f"{'integers' if kind is int else 'floats'} {', '.join(map(str, names))}"
            named[name] = labels
            try:
                width = columns(labels).shape[-1]
                signals = nmi.Categorical(labels), nmi.Continuous(response)
                network = nmi.mi(*signals, device='cpu', **CALL).estimate
                gaussian = nmi.mi(*signals, estimator=GAUSSIAN, **CALL).estimate
                print(f'   {name}: {width} columns, network {network:.3f} bits, Gaussian {gaussian:.3f} bits')
            except ValueError as error:
                print(f'   {name}: {str(error).split(", because")[0]}')
    x = np.linspace(-8, 12, 20001)
    density = (np.exp(-0.5 * (x[:, None] - MEANS) ** 2) / np.sqrt(2 * np.pi)).mean(1)
    exact = np.trapezoid(-density * np.log2(density), x) - 0.5 * np.log2(2 * np.pi * np.e)
    print(f'   the exact information of three equally likely stimuli: {exact:.3f} bits')
    print('2. The Gaussian estimate of windows of 4 trials under full_trajectory')
    for name in ('integers 0, 1, 2', 'integers 3, 5, 9', 'integers 1001, 1002, 1003', 'floats 1001, 1002, 1003'):
        try:
            result = nmi.mi(nmi.Categorical(named[name], encoding_method='full_trajectory'), nmi.Continuous(response),
                            estimator=GAUSSIAN, **{**CALL, 'window_size': 4})
            print(f'   {name}: {result.estimate:.3f} bits')
        except ValueError as error:
            print(f"   {name}: {str(error).split(', so')[0]}")
    print('3. The column of the label 9 in a recording with the labels 3, 5, 9 and in one with the labels 5, 9')
    for kind in (int, float):
        first = np.array([3, 5, 9], dtype=kind)[which][:200]
        second = np.array([5, 5, 9], dtype=kind)[which][:200]
        at = [int(columns(labels)[int(np.flatnonzero(labels == 9)[0])].argmax()) for labels in (first, second)]
        print(f"   {'integers' if kind is int else 'floats'}: column {at[0]} and column {at[1]}")
    print('4. The lines of the log about the labels for the 6 pairs of 4 channels of words')
    trials = nmi.Permutation(n_permutations=2, warn_permutations_below=1)
    print(f'   without a test: {lines_about_labels()}, with 2 trials of the permutation test: '
          f'{lines_about_labels(permutation=trials)}')
