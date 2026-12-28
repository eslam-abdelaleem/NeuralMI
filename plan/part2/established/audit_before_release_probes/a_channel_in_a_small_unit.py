"""A channel in a small unit beside a channel in a large unit (R150, point 23 of the points that wait for the owner).

Each channel of X has the variance 1 before the units are applied. Each channel of Y is the same channel of X plus noise
of the variance 1. The exact value is 1 bit, 0.5 bits for each of the two channels. The script then multiplies the
channels of X by their units. A change of the unit of a channel changes no information. The units 1e-13 and 2e-5 stand
for a magnetic field in tesla beside a voltage in volts.

Before the step F-122, the transforms, KSG and the encoders of the networks called a channel constant when its spread was
no more than 1e-8 of the largest spread of its signal (`CONSTANT_SHARE` of `neural_mi/transforms.py`). They left such a
channel unscaled. After the step the spread of a channel is compared with the size of its own values.

Run it from the root of the repository with `python <this file>`. It takes about ten seconds.

OUTPUT (after the step F-88)

the units 1 and 1 of the two channels of X
  channel_transform=None: gaussian 0.9851, ksg 1.0008, infonce 0.9473 bits
  channel_transform='std': gaussian 0.9851, ksg 1.0008, infonce 0.9472 bits
  channel_transform='copula': gaussian 0.9761, ksg 1.0008, infonce 0.9407 bits
the units 1e-10 and 0.001 of the two channels of X
  channel_transform=None: gaussian 0.9851, ksg 1.0008, infonce 0.9471 bits
  channel_transform='std': gaussian 0.9851, ksg 1.0008, infonce 0.9472 bits
  channel_transform='copula': gaussian 0.9761, ksg 1.0008, infonce 0.9407 bits
the units 1e-13 and 2e-05 of the two channels of X
  channel_transform=None: gaussian 0.9851, ksg 0.5185, infonce 0.4764 bits
    warns: The signal `x` has constant channel(s) [0]
  channel_transform='std': gaussian 0.9851, ksg 0.5185, infonce 0.4768 bits
    warns: The signal `x` has constant channel(s) [0]
  channel_transform='copula': gaussian 0.9761, ksg 1.0008, infonce 0.9407 bits

OUTPUT (after the step F-122)

the units 1 and 1 of the two channels of X
  channel_transform=None: gaussian 0.9851, ksg 1.0008, infonce 0.9364 bits
  channel_transform='std': gaussian 0.9851, ksg 1.0008, infonce 0.9365 bits
  channel_transform='copula': gaussian 0.9761, ksg 1.0008, infonce 0.9334 bits
the units 1e-10 and 0.001 of the two channels of X
  channel_transform=None: gaussian 0.9851, ksg 1.0008, infonce 0.9365 bits
  channel_transform='std': gaussian 0.9851, ksg 1.0008, infonce 0.9365 bits
  channel_transform='copula': gaussian 0.9761, ksg 1.0008, infonce 0.9334 bits
the units 1e-13 and 2e-05 of the two channels of X
  channel_transform=None: gaussian 0.9851, ksg 1.0008, infonce 0.9366 bits
  channel_transform='std': gaussian 0.9851, ksg 1.0008, infonce 0.9365 bits
  channel_transform='copula': gaussian 0.9761, ksg 1.0008, infonce 0.9334 bits
"""
import warnings

import numpy as np

import neural_mi as nmi


def estimates(x, y, transform):
    """The estimate of each estimator in bits and the start of each warning about a constant channel."""
    values, texts = [], set()
    for name in ('gaussian', 'ksg', 'infonce'):
        network = dict(training=nmi.Training(max_epochs=30), device='cpu') if name == 'infonce' else {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.mi(x, y, estimator=nmi.Estimator(name), seed=0, show_progress=False,
                            preprocessing=nmi.Preprocessing(channel_transform=transform), **network)
        values.append(f"{name} {result.dataframe['estimate_mean'][0]:.4f}")
        texts |= {str(w.message).split('.')[0] for w in caught if 'constant channel' in str(w.message)}
    return ', '.join(values), sorted(texts)


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 2))
    y = x + rng.normal(size=(1000, 2))
    for units in ((1.0, 1.0), (1e-10, 1e-3), (1e-13, 2e-5)):
        print(f"the units {units[0]:g} and {units[1]:g} of the two channels of X")
        for transform in (None, 'std', 'copula'):
            values, texts = estimates(x * units, y, transform)
            print(f"  channel_transform={transform!r}: {values} bits")
            for text in texts:
                print(f"    warns: {text}")
