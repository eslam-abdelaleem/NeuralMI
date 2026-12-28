"""Three stimuli and one response in 1500 trials, with the stimuli named by integers and by floats.

A label of an integer type is its own code, so the rows have one column for each number from 0 to the largest label. The
labels of another type are numbered 0, 1, 2 in sorted order, so the rows have one column for each label that occurs.
Part 1 gives the number of the columns, the estimate of the default network and that of the Gaussian estimator. Part 2
gives the column of the label 9 in two recordings of 200 trials. The label 3 does not occur in the second one.

Run it from the root of the repository:
    python plan/part2/established/audit_before_release_probes/integer_labels_as_codes_or_as_places.py

OUTPUT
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
2. The column of the label 9 in a recording with the labels 3, 5, 9 and in one with the labels 5, 9
   integers: column 9 and column 9
   floats: column 2 and column 1
"""
import warnings

import numpy as np

import neural_mi as nmi

warnings.simplefilter('ignore')
nmi.set_verbosity('error')
MEANS = np.array([0.0, 1.0, 2.5])
CALL = dict(window_size=1, seed=0, show_progress=False)


def columns(labels):
    return nmi.data.create_dataset(nmi.Categorical(labels), window_size=1).x_data


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    which = rng.integers(0, 3, 1500)
    response = MEANS[which][:, None] + rng.normal(size=(1500, 1))
    print('1. The rows and the estimates of 1500 trials')
    for names in ([0, 1, 2], [3, 5, 9], [-1, 0, 1], [1001, 1002, 1003]):
        for kind in (int, float):
            labels = np.array(names, dtype=kind)[which]
            named = f"{'integers' if kind is int else 'floats'} {', '.join(map(str, names))}"
            try:
                width = columns(labels).shape[-1]
                signals = nmi.Categorical(labels), nmi.Continuous(response)
                network = nmi.mi(*signals, device='cpu', **CALL).estimate
                gaussian = nmi.mi(*signals, estimator=nmi.Estimator('gaussian'), **CALL).estimate
                print(f'   {named}: {width} columns, network {network:.3f} bits, Gaussian {gaussian:.3f} bits')
            except ValueError as error:
                print(f'   {named}: {str(error).split(", because")[0]}')
    x = np.linspace(-8, 12, 20001)
    density = (np.exp(-0.5 * (x[:, None] - MEANS) ** 2) / np.sqrt(2 * np.pi)).mean(1)
    exact = np.trapezoid(-density * np.log2(density), x) - 0.5 * np.log2(2 * np.pi * np.e)
    print(f'   the exact information of three equally likely stimuli: {exact:.3f} bits')
    print('2. The column of the label 9 in a recording with the labels 3, 5, 9 and in one with the labels 5, 9')
    for kind in (int, float):
        first = np.array([3, 5, 9], dtype=kind)[which][:200]
        second = np.array([5, 5, 9], dtype=kind)[which][:200]
        at = [int(columns(labels)[int(np.flatnonzero(labels == 9)[0])].argmax()) for labels in (first, second)]
        print(f"   {'integers' if kind is int else 'floats'}: column {at[0]} and column {at[1]}")
