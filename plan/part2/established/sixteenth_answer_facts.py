"""Two facts behind the plan's record of the sixteenth answer of the owner (5 Dec 2026).

Run it with `python plan/part2/established/sixteenth_answer_facts.py`. It takes about ten seconds.

Part 1 is behind the level of the message of an empty list of widths. The owner said that the level
of a message follows from the written rules. By principle 4 of `plan/part2/README.md`, what the
library is doing goes to the logger. Anything that may change how a result should be read is a
Python warning. By principle 3, a setting that the call accepts and does not read produces a warning
that names it. The part prints the messages of four calls with their level. The empty list alone
gives an info message. A depth or a `dropout` beside it gives a warning as well.

Part 2 tests principle 3 on a depth beside a list of widths. A list of widths sets the number of
hidden layers by its length, so the call does not read the depth. The library has three such pairs:
`hidden_dim` with `n_layers`, `hidden_dim_y` with `n_layers_y`, and `hidden_dim_head` with
`n_layers_head`. For each pair the part prints the layers of the network without the depth and with
it, the two estimates, and the warnings of the call that name the depth. At the commit of B-24 the
call warned for X. It gave no warning for Y and none for the head. Step B-25 of Part 1 added the two
warnings. Since that step each warning also says how to ask for that many layers of one width.

The output of the run of 5 Dec 2026, at the commit of B-24 (03bcacd):

1. The messages of a call with an empty list of widths, with their level.
  Model(hidden_dim=[]): the estimate is 0.1523 nats
      INFO: hidden_dim=[] contains no width, so the encoders of X and Y have no hidden layer. Each is one linear layer, as n_layers=0 builds it.
  Model(hidden_dim=[], n_layers=2): the estimate is 0.1523 nats
      WARNING: hidden_dim is a list of length 0 and sets the number of hidden layers. n_layers=2 is ignored.
      INFO: hidden_dim=[] contains no width, so the encoders of X and Y have no hidden layer. Each is one linear layer, as n_layers=0 builds it.
  Model(hidden_dim=[], dropout=0.2): the estimate is 0.1523 nats
      WARNING: These settings have no effect in this call and are ignored: dropout (applies to embedding_model 'mlp', 'gru', 'lstm', 'tcn', 'transformer', 'pretraine
      INFO: hidden_dim=[] contains no width, so the encoders of X and Y have no hidden layer. Each is one linear layer, as n_layers=0 builds it.
  Model(n_layers=0): the estimate is 0.1523 nats
      no message names a width or a depth
2. A depth beside a list of widths. The list sets the number of hidden layers.
  X: Model(hidden_dim=[32], n_layers=3)
      the layers without the depth: {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [32, 4, 4]}
      the layers with the depth:    {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [32, 4, 4]}
      the estimate without the depth 0.097003 and with it 0.097003
      warnings that name the depth: ['hidden_dim is a list of length 1 and sets the number of hidden layers. n_layers=3 is ignored.']
  Y: Model(hidden_dim=[32], hidden_dim_y=[8], n_layers_y=3)
      the layers without the depth: {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [8, 4, 4]}
      the layers with the depth:    {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [8, 4, 4]}
      the estimate without the depth 0.067710 and with it 0.067710
      warnings that name the depth: none
  the head: Model(hidden_dim=[32], hidden_dim_head=[16], n_layers_head=3)
      the layers without the depth: {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [32, 4, 4], 'decision_head': [16, 1]}
      the layers with the depth:    {'embedding_net_x': [32, 4, 4], 'embedding_net_y': [32, 4, 4], 'decision_head': [16, 1]}
      the estimate without the depth 0.001356 and with it 0.001356
      warnings that name the depth: none

The script cut each warning of part 2 at 110 characters in that run. It prints the whole warning now.

The output of the run of 5 Dec 2026 after step B-25. The layers and the estimates are the ones above.
In part 1 the warning of `Model(hidden_dim=[], n_layers=2)` has the new text. In part 2 each pair has
one warning:

  X: Model(hidden_dim=[32], n_layers=3)
      warning that names the depth: hidden_dim=[32] is a list, so the encoders of X and Y have one hidden layer for each of its widths and do not read n_layers=3. For 3 hidden layers of width 32, pass hidden_dim=32 and n_layers=3.
  Y: Model(hidden_dim=[32], hidden_dim_y=[8], n_layers_y=3)
      warning that names the depth: hidden_dim_y=[8] is a list, so the encoder of Y has one hidden layer for each of its widths and does not read n_layers_y=3. For 3 hidden layers of width 8, pass hidden_dim_y=8 and n_layers_y=3.
  the head: Model(hidden_dim=[32], hidden_dim_head=[16], n_layers_head=3)
      warning that names the depth: hidden_dim_head=[16] is a list, so the head of the hybrid critic has one hidden layer for each of its widths and does not read n_layers_head=3. For 3 hidden layers of width 16, pass hidden_dim_head=16 and n_layers_head=3.
"""
import logging
import warnings

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.utils import build_critic

WORDS = ('hidden_dim', 'n_layers', 'no effect')


class Records(logging.Handler):
    """Keeps the messages of the logger of the library with their level."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append((record.levelname, record.getMessage()))


def messages(data, **model):
    """The warnings and the logged messages of one small call that name a width or a depth."""
    handler, logger = Records(), logging.getLogger('neural_mi')
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.run(*data, model=nmi.Model(**model), training=nmi.Training(n_epochs=3), seed=0,
                         show_progress=False)
    logger.removeHandler(handler)
    logger.setLevel(level)
    found = [('WARNING', str(w.message)) for w in caught if any(word in str(w.message) for word in WORDS)]
    found += [(lvl, text) for lvl, text in handler.lines if any(word in text for word in WORDS)]
    return result.mi_estimate, found


def data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 4))
    return x, x[:, :2] + 0.5 * rng.normal(size=(600, 2))


def part_1():
    print("1. The messages of a call with an empty list of widths, with their level.")
    for label, model in (("hidden_dim=[]", dict(hidden_dim=[])),
                         ("hidden_dim=[], n_layers=2", dict(hidden_dim=[], n_layers=2)),
                         ("hidden_dim=[], dropout=0.2", dict(hidden_dim=[], dropout=0.2)),
                         ("n_layers=0", dict(n_layers=0))):
        estimate, found = messages(data(), **model)
        print(f"  Model({label}): the estimate is {estimate:.4f} nats")
        for level, text in found:
            print(f"      {level}: {text[:150]}")
        if not found:
            print("      no message names a width or a depth")


def layers(critic_type, **settings):
    """The output sizes of the linear layers of each part of the network that the settings build."""
    sizes = dict(input_dim_x=4, input_dim_y=2, n_channels_x=4, n_channels_y=2, window_size_x=1, window_size_y=1,
                 embedding_model='mlp', embedding_dim=4)
    critic = build_critic(critic_type, {**sizes, **settings})
    return {name: [m.out_features for m in module.modules() if isinstance(m, torch.nn.Linear)]
            for name, module in critic.named_children()}


def part_2():
    print("2. A depth beside a list of widths. The list sets the number of hidden layers.")
    cases = (
        ("X", 'separable', dict(hidden_dim=[32]), dict(n_layers=3), 'n_layers='),
        ("Y", 'separable', dict(hidden_dim=[32], hidden_dim_y=[8]), dict(n_layers_y=3), 'n_layers_y='),
        ("the head", 'hybrid', dict(hidden_dim=[32], hidden_dim_head=[16]), dict(n_layers_head=3),
         'n_layers_head='),
    )
    for side, critic_type, widths, depth, word in cases:
        without, with_depth = layers(critic_type, **widths), layers(critic_type, **widths, **depth)
        extra = dict(critic_type=critic_type) if critic_type != 'separable' else {}
        estimate_without, _ = messages(data(), **widths, **extra)
        estimate_with, found = messages(data(), **widths, **depth, **extra)
        named = [text for level, text in found if level == 'WARNING' and word in text]
        settings = ', '.join(f"{k}={v}" for k, v in {**widths, **depth}.items())
        print(f"  {side}: Model({settings})")
        print(f"      the layers without the depth: {without}")
        print(f"      the layers with the depth:    {with_depth}")
        print(f"      the estimate without the depth {estimate_without:.6f} and with it {estimate_with:.6f}")
        for text in named:
            print(f"      warning that names the depth: {text}")
        if not named:
            print("      warnings that name the depth: none")


if __name__ == '__main__':
    part_1()
    part_2()
