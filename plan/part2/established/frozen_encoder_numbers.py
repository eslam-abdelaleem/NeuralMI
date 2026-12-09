"""A-11: a frozen network of torchvision gives the numbers of the old value 'pretrained_backbone'.

Before A-11, `Model(encoder='pretrained_backbone', pytorch_predefined='resnet18')` built a ResNet-18 of torchvision
with random weights, froze it and trained an MLP head on top of it. After A-11 the same encoder is written
`Model(encoder='resnet18', freeze_encoder=True)`. The plan says that this form gives the numbers of today. The script
runs three cases on one thread and prints the estimate, the training value and the held-out value of each.

    a   images of 3 channels at 32x32 pixels, Y a noisy copy of X, 2 epochs
    b   images of 3 channels at 16x16 pixels, Y two noisy copies of the mean of X, 6 epochs
    c   as b with 1 channel, so that the trainable 1x1 convolution maps the channels to the 3 of the network

Run the old form with the package of the last commit before A-11 on the path, and the new form with the package
of the repository:

    mkdir -p /tmp/before_a11 && git archive 6af2c2f neural_mi | tar -x -C /tmp/before_a11
    PYTHONPATH=/tmp/before_a11 python plan/part2/established/frozen_encoder_numbers.py old
    python plan/part2/established/frozen_encoder_numbers.py new

Result on 9 Dec 2026 (torch 2.15.0, torchvision 0.29.2). Both forms printed the same line:

    {"a": [2.0637918103537034e-06, [2.0637918103537034e-06], [2.0637918103537034e-06]], "b": [0.0, [0.0],
    [-1.891809159490895e-05]], "c": [0.0007388374681066258, [0.0007388374681066258], [0.001160194962720507]]}

The estimates are small, because a head on random features learns little in a few epochs. They agree to every
digit, so the two forms build and train the same network. Two earlier runs, while other processes trained
networks on the same machine, gave 0.0011626027198325863 as the held-out value of case c. Those calls named no
device. The library chooses the device by timing a few training steps, and under that load the CPU took long
enough for the calls to train on MPS. The script therefore names the CPU (`device='cpu'`), so that its numbers
repeat on a busy machine.
"""
import json
import sys
import warnings

import numpy as np
import torch

import neural_mi as nmi

torch.set_num_threads(1)
warnings.simplefilter('ignore')
OLD = sys.argv[1] == 'old'
FORM = (dict(encoder='pretrained_backbone', pytorch_predefined='resnet18') if OLD
        else dict(encoder='resnet18', freeze_encoder=True))


def _case_a():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((80, 3, 32, 32)).astype(np.float32)
    y = rng.standard_normal((80, 3, 32, 32)).astype(np.float32) + x
    return nmi.mi(x, y, split=nmi.Split(split_method='random'),
                  model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1, **FORM),
                  training=nmi.Training(max_epochs=2, batch_size=16), seed=0, device='cpu', show_progress=False)


def _case_bc(channels):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((160, channels, 16, 16)).astype(np.float32)
    y = (x.mean(axis=(1, 2, 3))[:, None] + 0.3 * rng.standard_normal((160, 2))).astype(np.float32)
    return nmi.mi(x, y, split=nmi.Split(split_method='random'),
                  model=nmi.Model(embedding_dim=4, hidden_dim=16, n_layers=1, encoder_y='mlp', **FORM),
                  training=nmi.Training(max_epochs=6, batch_size=32), seed=0, device='cpu', show_progress=False)


def _numbers(result):
    return [result.estimate, [float(v) for v in result.repeats['train_mi']],
            [float(v) for v in result.repeats['test_mi']]]


if __name__ == '__main__':
    print(json.dumps({'a': _numbers(_case_a()), 'b': _numbers(_case_bc(3)), 'c': _numbers(_case_bc(1))}))
