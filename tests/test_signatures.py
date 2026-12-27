"""Example calls of the public functions, and wrong calls with their messages, on small data.

Each example call runs. Each wrong call stops with its message. The rule on a name that a place does not have is
tested on the tables of the package: every name of the package is written in every place that does not have it,
and the message names every place that has the name.
"""
import inspect
import re
import warnings

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi import places, quantities

_rng = np.random.default_rng(0)
x = _rng.standard_normal((300, 1))
y = x + 0.5 * _rng.standard_normal((300, 1))
w = _rng.standard_normal((300, 1))
xy = np.hstack([x, y])
FAST = dict(model=nmi.Model(embedding_dim=2, hidden_dim=8), training=nmi.Training(max_epochs=1, batch_size=64),
            seed=0, verbose=False, show_progress=False, device='cpu')
KSG = dict(estimator=nmi.Estimator('ksg'), seed=0, verbose=False, show_progress=False)

# The example calls. Each one runs.
EXAMPLES = {
    'mi': lambda: nmi.mi(x, y, **FAST),
    'conditional_mi': lambda: nmi.conditional_mi(x, y, given=w, **FAST),
    'interaction_information': lambda: nmi.interaction_information(x, y, w, **FAST),
    'transfer_entropy': lambda: nmi.transfer_entropy(source=x, target=y, history_window=2, **FAST),
    'transfer_entropy both ways': lambda: nmi.transfer_entropy(source=x, target=y, history_window=2,
                                                               both_directions=True, **FAST),
    'conditional_transfer_entropy': lambda: nmi.conditional_transfer_entropy(source=x, target=y, given=w,
                                                                             history_window=2, **FAST),
    'directed_information_rate': lambda: nmi.directed_information_rate(source=x, target=y, history_window=2, **FAST),
    'cross_predictive_information': lambda: nmi.cross_predictive_information(source=x, target=y, history_window=2, **FAST),
    'predictive_information': lambda: nmi.predictive_information(x, history_window=2, **FAST),
    'mi_rate': lambda: nmi.mi_rate(x, y, history_window=2, half_window_x=1, **FAST),
    'rigorous': lambda: nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=range(1, 4), min_fit_points=2), **FAST),
    'permutation': lambda: nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=2, warn_permutations_below=2),
                                  **FAST),
    'estimator': lambda: nmi.mi(x, y, estimator=nmi.Estimator('ksg', n_neighbors=4),
                                **{k: v for k, v in KSG.items() if k != 'estimator'}),
    'model': lambda: nmi.mi(x, y, **{**FAST, 'model': nmi.Model(embedding_dim=4, hidden_dim=8)}),
    'repeats': lambda: nmi.mi(x, y, n_repeats=2, **FAST),
    'lag': lambda: nmi.mi(x, y, lag=3, **FAST),
    'lags': lambda: nmi.mi(x, y, lag=range(-1, 2), **FAST),
    'pairs': lambda: nmi.mi(xy, pairwise=True, **FAST),
    'listed pairs': lambda: nmi.mi(xy, xy, pairwise=[(0, 1)], **FAST),
    'pairs of transfer entropy at two lags': lambda: nmi.transfer_entropy(xy, history_window=2, pairwise=True,
                                                                          lag=[0, 1], **FAST),
    'one listed pair of transfer entropy': lambda: nmi.transfer_entropy(xy, history_window=2, pairwise=[(1, 0)],
                                                                        **FAST),
    'dimensionality': lambda: nmi.dimensionality(x, y, n_restarts=1, reference_dim=4, embedding_dims=[1, 2], **FAST),
    'dimensionality of one recording': lambda: nmi.dimensionality(xy, n_restarts=1, reference_dim=4,
                                                                  embedding_dims=[1], **FAST),
    'coding precision': lambda: nmi.coding_precision(x, y, corruption_levels=[0.1, 1.0], **FAST),
}


@pytest.mark.parametrize('name', EXAMPLES)
def test_an_example_runs(name):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = EXAMPLES[name]()
    # The call runs and gives a result. On these few rows the rigorous fit may give no estimate.
    assert isinstance(result, nmi.Results) and len(result.repeats)
    if 'pairs' in name:
        # Each configuration (here each lag) has its own matrix of the pairs.
        assert result.details and all('estimate_matrix' in entry for entry in result.details.values())


# The wrong calls and their messages.
REFUSED = [
    # a name in a place that does not have it: one rule writes every one of these messages
    (lambda: nmi.mi(x, y, given=w),
     "mi() takes no `given`. nmi.conditional_mi() is the same quantity with `given`."),
    (lambda: nmi.transfer_entropy(source=x, target=y, history_window=5, given=w),
     "transfer_entropy() takes no `given`. nmi.conditional_transfer_entropy() is the same quantity with `given`."),
    (lambda: nmi.transfer_entropy(source=x, target=y, history_window=5, window_size=10),
     "transfer_entropy() takes no `window_size`. It is an argument of mi(), conditional_mi(), interaction_information(), dimensionality() and coding_precision(), as in mi(..., window_size=...)."),
    (lambda: nmi.mi(x, y, embedding_dim=16),
     "mi() takes no `embedding_dim`. It is a setting of nmi.Model(), as in model=nmi.Model(embedding_dim=...)."),
    (lambda: nmi.mi(x, y, bin_size=0.01),
     "mi() takes no `bin_size`. It is a setting of nmi.Spikes(), as in nmi.Spikes(data, bin_size=...)."),
    (lambda: nmi.mi(x, y, n_neighbors=4),
     "mi() takes no `n_neighbors`. It is an option of the estimator 'ksg', as in "
     "estimator=nmi.Estimator('ksg', n_neighbors=...)."),
    (lambda: nmi.mi(x, y, model=nmi.Model(seed=0)),
     "nmi.Model() has no setting `seed`. It is an argument of every function, as in mi(..., seed=...)."),
    (lambda: nmi.mi(x, y, rigorous=nmi.Rigorous(n_permutations=200)),
     "nmi.Rigorous() has no setting `n_permutations`. It is a setting of nmi.Permutation(), as in "
     "permutation=nmi.Permutation(n_permutations=...)."),
    (lambda: nmi.mi(x, y, estimator=nmi.Estimator('smile', n_neighbors=4), **FAST),
     "The estimator 'smile' has no option `n_neighbors`. It is an option of the estimator 'ksg', as in "
     "estimator=nmi.Estimator('ksg', n_neighbors=...)."),
    (lambda: nmi.mi(x, y, sweep_grid={'n_permutations': [25, 100]}),
     "sweep_grid of mi() takes no key `n_permutations`. It is a setting of nmi.Permutation(), as in "
     "permutation=nmi.Permutation(n_permutations=...)."),
    (lambda: nmi.Model(batch_size=64),
     "nmi.Model() has no setting `batch_size`. It is a setting of nmi.Training(), as in "
     "training=nmi.Training(batch_size=...)."),
    # a name that no place of the library has
    (lambda: nmi.mi(x, y, model=nmi.Model(embeding_dim=16)),
     "nmi.Model() has no setting `embeding_dim`. Did you mean `embedding_dim`?"),
    (lambda: nmi.mi(x, y, embeding_dim=16),
     "mi() takes no `embeding_dim`. Did you mean `embedding_dim`? It is a setting of nmi.Model(), as in "
     "model=nmi.Model(embedding_dim=...)."),
    (lambda: nmi.mi(x, y, model=nmi.Model(backbone='resnet18')),
     "nmi.Model() has no setting `backbone`. No other part of the library has it. help(nmi.Model) lists the "
     "settings of nmi.Model()."),
    (lambda: nmi.mi(x, y, sweep_grid={'nonsense': [1, 2]}),
     "sweep_grid of mi() takes no key `nonsense`. No other part of the library has it. reference/PARAMETERS.md "
     "lists the settings that a grid can vary."),
    # the two signals of a function with a direction
    (lambda: nmi.transfer_entropy(x, y, history_window=5),
     "transfer_entropy() takes its two signals by name, because its value depends on their order. Write "
     "transfer_entropy(source=..., target=..., history_window=...)."),
    (lambda: nmi.transfer_entropy(x, history_window=5),
     "transfer_entropy() needs `source` and `target`. With one recording, pairwise=True estimates every pair of "
     "its channels."),
    (lambda: nmi.transfer_entropy(x, source=x, history_window=5, pairwise=True),
     "transfer_entropy() takes two signals as `source` and `target`, or one recording alone with pairwise. It got "
     "both forms."),
    (lambda: nmi.transfer_entropy(source=x, history_window=5),
     "transfer_entropy() needs `source` and `target`. It got `source` alone."),
    (lambda: nmi.conditional_transfer_entropy(x, y, w, history_window=5),
     "conditional_transfer_entropy() takes its two signals by name, because its value depends on their order. "
     "Write conditional_transfer_entropy(source=..., target=..., given=..., history_window=...)."),
    (lambda: nmi.directed_information_rate(x, y, history_window=5),
     "directed_information_rate() takes its two signals by name, because its value depends on their order. Write "
     "directed_information_rate(source=..., target=..., history_window=...)."),
    (lambda: nmi.cross_predictive_information(x, history_window=5),
     "cross_predictive_information() takes its two signals by name. Write cross_predictive_information("
     "source=..., target=..., history_window=...)."),
    # an argument that is missing
    (lambda: nmi.mi(x),
     "mi() needs a second signal `y`. With one signal, pairwise=True estimates every pair of its channels."),
    (lambda: nmi.dimensionality(x, y, rigorous=True),
     "dimensionality() takes no `rigorous`, because no ladder is defined for its curve. It is an argument of every function but dimensionality() and coding_precision(), as in mi(..., rigorous=...)."),
    (lambda: nmi.coding_precision(x, y, corruption_levels=[0.1], permutation=True),
     "coding_precision() takes no `permutation`, because its curve has no null distribution. It is an argument of every function but dimensionality() and coding_precision(), as in mi(..., permutation=...)."),
    (lambda: nmi.mi(x, y, plateau_fraction=0.9),
     "mi() takes no `plateau_fraction`. It is an argument of dimensionality(), as in dimensionality(..., plateau_fraction=...)."),
    (lambda: nmi.transfer_entropy(source=x, target=y), "transfer_entropy() needs `history_window`."),
    # a group or a step that is not written in its one form
    (lambda: nmi.mi(x, y, estimator='smile'),
     "mi() takes `estimator` as nmi.Estimator(...). Write estimator=nmi.Estimator('smile')."),
    (lambda: nmi.mi(x, y, model={'embedding_dim': 16}),
     "mi() takes `model` as nmi.Model(...). Write model=nmi.Model(embedding_dim=16)."),
    (lambda: nmi.mi(x, y, training=True),
     "mi() takes `training` as nmi.Training(...). Leave it out for the defaults."),
    (lambda: nmi.mi(x, y, rigorous={'confidence_level': 0.95}),
     "mi() takes `rigorous` as True, for the defaults, or as nmi.Rigorous(...). Write "
     "rigorous=nmi.Rigorous(confidence_level=0.95)."),
]


@pytest.mark.parametrize('call,message', REFUSED, ids=[m[:60] for _, m in REFUSED])
def test_a_wrong_call_stops_with_the_message_of_call_forms(call, message):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(TypeError) as caught:
            call()
    assert str(caught.value) == message


def test_every_function_lists_the_shared_arguments_in_one_order():
    """The arguments that the functions share are written once (quantities.SHARED). Every function lists them after
    the arguments of its quantity, with the same defaults, and has no catch-all argument that help() would hide
    them behind."""
    assert places.FUNCTIONS
    for name in places.FUNCTIONS:
        # The two measurements leave out the two checks of an estimate.
        shared = [(p.name, p.default, p.kind) for p in quantities.SHARED
                  if not (name in quantities.MEASUREMENTS and p.name in quantities.CHECKS)]
        parameters = list(inspect.signature(getattr(nmi, name)).parameters.values())
        assert [(p.name, p.default, p.kind) for p in parameters[-len(shared):]] == shared, name
        assert not any(p.kind is p.VAR_KEYWORD for p in parameters), name
        assert 'Other Parameters' in getattr(nmi, name).__doc__, name


def _every_place():
    return ([places.function_place(f) for f in places.FUNCTIONS] + [places.class_place(c) for c in places.CLASSES]
            + [places.estimator_place(e) for e in places.ESTIMATOR_OPTIONS]
            + [places.grid_place(f) for f in places.FUNCTIONS])


@pytest.mark.parametrize('function', places.FUNCTIONS)
def test_each_key_of_a_grid_is_a_name_of_another_place(function):
    """A key of sweep_grid is an argument of a function or a setting, so the message about a misplaced name has a
    place for it."""
    keys = places.grid_keys(function)
    assert keys and not set(keys) - set(places.all_names())


def test_one_rule():
    """Write every name of the package in every place that does not have it, and check that the message names each
    place that has the name."""
    names = places.all_names()
    cases = 0
    for place in _every_place():
        for name in names:
            if name in place.has:
                continue
            cases += 1
            message = str(places.name_error(place, name))
            found = places.belongs(name)
            takers = [f for f in found['functions'] if f != place.function]
            every = re.search(r"It is an argument of every (?:other )?function(?: but (.*?))?, as in ", message)
            if place.function and f"conditional_{place.function}" in takers:
                assert f"nmi.conditional_{place.function}() is the same quantity" in message, message
            elif every:
                left_out = set(re.findall(r"(\w+)\(\)", every.group(1) or ''))
                # The list names every function without the name, the function of the refusal among them.
                assert left_out == {f for f in places.FUNCTIONS if f not in found['functions']}, message
            else:
                assert all(f"{f}()" in message for f in takers), message
            assert all(f"nmi.{c}()" in message for c in found['classes']), message
            assert all(f"nmi.transforms.{t}()" in message for t in found['transforms']), message
            assert all(repr(e) in message for e in found['estimators'] + found['augmentations']), message
            assert not found['augmentation'] or 'It is an augmentation' in message, message
            assert takers or any(found[k] for k in found if k != 'functions'), (place.start, name)
    assert cases > 5000


def test_a_setting_of_evaluation_written_in_training_names_its_group():
    """Training keeps the settings of the optimisation, and Evaluation takes those that read and check a training
    run. A setting in the wrong group stops the call with the message of the one rule."""
    with pytest.raises(TypeError, match=re.escape(
            "nmi.Training() has no setting `warn_ceiling_fraction_above`. It is a setting of nmi.Evaluation(), as in "
            "evaluation=nmi.Evaluation(warn_ceiling_fraction_above=...).")):
        nmi.Training(warn_ceiling_fraction_above=0.9)
    assert len(nmi.Training.__dataclass_fields__) == 18 and len(nmi.Evaluation.__dataclass_fields__) == 25
