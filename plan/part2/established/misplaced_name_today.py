"""What the library of today answers when a call writes a name in the wrong place.

Run it with `python plan/part2/established/misplaced_name_today.py`. It takes a few seconds. Two
of its calls train a network for one epoch.

The script is behind the rule "One answer for a name that a place does not have" of
`plan/part2/README.md`. On 7 Dec 2026 the owner asked whether a misplaced input is told where it
belongs for every input, or for one call only (the twentieth answer). The script writes a name in
each kind of place where a call of today takes one: a group that is built as an object, a group
that is written as a dict, an argument of `run`, the settings of a stream, the options of an
estimator, a key of a sweep grid and an argument of a named function. Each name exists in another
place of the library. For each case the script prints the answer of the library and whether the
answer names the place that has the name. Two more cases write a name that no place has.

The output of the run of 7 Dec 2026, with the package of step B-25 of Part 1 (commit 1b49b14) and
Python 3.13:

A name that another place of the library has.
  a setting of Training in Model, as an object
      TypeError: Model.__init__() got an unexpected keyword argument 'batch_size'
      the answer names Training: no
  a setting of Training in Model, as a dict
      TypeError: Unknown key(s) for Model: ['batch_size']. Valid keys: ['activation', 'beta', 'bias', 'bidirectional', 'cnn_pooling', 'critic_type', 'custom_critic', 'custom_embedding_cls', 'custom_embedding_cls_y', ...
      the answer names Training: no
  a setting of Model as an argument of run
      TypeError: run() got an unexpected keyword argument 'embedding_dim'
      the answer names Model: no
  an argument of run in Model
      TypeError: Model.__init__() got an unexpected keyword argument 'n_workers'
      the answer names run: no
  a setting of a spike stream on a continuous stream
      ValueError: Unknown parameters for the continuous processor in Processing(x_params=...): ['bin_size']. Allowed: ['bridged_share', 'gap_multiple', 'min_coverage_fraction', 'padded_share', 'period_tolerance', 'sa ...
      the answer names the spike processor: no
  an option of KSG on SMILE
      ValueError: Estimator(params=...) names ['k']. The 'smile' estimator takes 'clip'.
      the answer names the KSG estimator: no
  a window of transfer_entropy as a key of a sweep grid
      ValueError: NeuralMI reads no setting named 'history_window'. A sweep_grid over it would run the same call in every configuration. PARAMETERS.md lists the settings a grid can vary.
      the answer names transfer_entropy: no
  a lag in active_information_storage
      it runs and warns: Mode config(s) ['lag'] were provided for a call with mode='estimate' and are ignored. Only the config of the active mode is used.
      the answer names mode='lag': no
0 of the 8 answers name the place that has the name.
A name that no place of the library has.
  a misspelled setting of Model
      TypeError: Model.__init__() got an unexpected keyword argument 'embeding_dim'. Did you mean 'embedding_dim'?
  a name that no place has, in Model
      TypeError: Model.__init__() got an unexpected keyword argument 'backbone'
"""
import warnings

import numpy as np

import neural_mi as nmi

rng = np.random.default_rng(0)
x = rng.normal(size=(300, 2))
y = x + rng.normal(size=(300, 2))
QUICK = dict(training=nmi.Training(n_epochs=1, batch_size=64), verbose=False, show_progress=False, seed=0)

# (what the call does, the place that has the name, the words that an answer would need to name that
# place, the call)
MISPLACED = [
    ("a setting of Training in Model, as an object", "Training", ("Training",),
     lambda: nmi.Model(batch_size=64)),
    ("a setting of Training in Model, as a dict", "Training", ("Training",),
     lambda: nmi.run(x, y, model={'batch_size': 64}, **QUICK)),
    ("a setting of Model as an argument of run", "Model", ("Model",),
     lambda: nmi.run(x, y, embedding_dim=16, **QUICK)),
    ("an argument of run in Model", "run", ("run",),
     lambda: nmi.Model(n_workers=2)),
    ("a setting of a spike stream on a continuous stream", "the spike processor", ("spike",),
     lambda: nmi.run(x, y, processing=nmi.Processing(x='continuous', x_params={'bin_size': 0.01}), **QUICK)),
    ("an option of KSG on SMILE", "the KSG estimator", ("ksg", "KSG"),
     lambda: nmi.run(x, y, estimator=nmi.Estimator(name='smile', params={'k': 4}), **QUICK)),
    ("a window of transfer_entropy as a key of a sweep grid", "transfer_entropy", ("transfer_entropy",),
     lambda: nmi.run(x, y, mode='sweep', sweep_grid={'history_window': [1, 2]}, **QUICK)),
    ("a lag in active_information_storage", "mode='lag'", ("mode='lag'",),
     lambda: nmi.active_information_storage(x, k=2, lag=nmi.Lag(lag_range=[1, 2]), **QUICK)),
]
NOWHERE = [
    ("a misspelled setting of Model", lambda: nmi.Model(embeding_dim=16)),
    ("a name that no place has, in Model", lambda: nmi.Model(backbone='resnet18')),
]


def answer(case) -> str:
    """The error of a call, or the first warning that names a setting of the call when it runs."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            case()
        except Exception as error:
            return f"{type(error).__name__}: {' '.join(str(error).split())}"
    said = [' '.join(str(c.message).split()) for c in caught if 'lag' in str(c.message)]
    return "it runs and warns: " + said[0] if said else "it runs without a word about the name"


def short(text: str, width: int = 210) -> str:
    return text if len(text) <= width else text[:width].rstrip() + ' ...'


def main():
    named = 0
    print("A name that another place of the library has.")
    for what, home, words, case in MISPLACED:
        text = answer(case)
        names_home = any(word in text for word in words)
        named += names_home
        print(f"  {what}\n      {short(text)}\n      the answer names {home}: {'yes' if names_home else 'no'}")
    print(f"{named} of the {len(MISPLACED)} answers name the place that has the name.")
    print("A name that no place of the library has.")
    for what, case in NOWHERE:
        print(f"  {what}\n      {short(answer(case))}")


if __name__ == '__main__':
    main()
