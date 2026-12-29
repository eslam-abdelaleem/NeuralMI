# neural_mi/estimators/__init__.py
"""The estimators of mutual information, each registered once under the name that ``estimator=`` takes.

A bound (``'infonce'``, ``'smile'``, ``'tuba'``, ``'nwj'``) is computed from the score matrix of a trained
critic. KSG (``'ksg'``) and the Gaussian estimator (``'gaussian'``) read the information from the rows directly
and train no network.
"""
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from neural_mi.config import Estimator
from neural_mi.defaults import setting
from neural_mi.places import listed_as, register_estimator
from .bounds import infonce_lower_bound, nwj_lower_bound, smile_lower_bound, tuba_lower_bound
from .gaussian import gaussian_cmi, gaussian_mi
from .ksg import ksg_cmi, ksg_mi

# The estimators that a user can call on rows or on scores, and the table of the estimators that `estimator=` names.
__all__ = ['infonce_lower_bound', 'smile_lower_bound', 'tuba_lower_bound', 'nwj_lower_bound', 'ksg_mi', 'ksg_cmi',
           'gaussian_mi', 'gaussian_cmi', 'ESTIMATORS']


@dataclass(frozen=True)
class EstimatorSpec:
    """One estimator: its name, its function and what the library may assume about it.

    ``trains_network`` is true for a bound on the scores of a trained critic and false for an estimator that
    reads the rows directly. ``conditional_fn`` is the conditional form that the joint term of a difference
    uses, for an estimator that has one. ``log_n_ceiling`` is true for a bound that cannot exceed the log of
    the number of rows that it scores. ``is_lower_bound`` is true for a bound whose value on new rows is, on average, at
    most the information. A value of SMILE can lie above it, because the clip lowers the normalising term.
    ``reads_covariance`` is true for an estimator that reads the covariance of the rows, which does not give the
    information of padded spike times and of labels. ``scales_columns`` is true for an estimator that brings each
    column of the rows to unit scale itself, so that every channel has the same weight.
    """
    name: str
    fn: Callable
    trains_network: bool
    conditional_fn: Optional[Callable] = None
    log_n_ceiling: bool = False
    is_lower_bound: bool = False
    reads_covariance: bool = False
    scales_columns: bool = False


ESTIMATORS = {spec.name: spec for spec in (
    EstimatorSpec('infonce', infonce_lower_bound, trains_network=True, log_n_ceiling=True, is_lower_bound=True),
    EstimatorSpec('smile', smile_lower_bound, trains_network=True),
    EstimatorSpec('tuba', tuba_lower_bound, trains_network=True, is_lower_bound=True),
    EstimatorSpec('nwj', nwj_lower_bound, trains_network=True, is_lower_bound=True),
    EstimatorSpec('ksg', ksg_mi, trains_network=False, conditional_fn=ksg_cmi, scales_columns=True),
    EstimatorSpec('gaussian', gaussian_mi, trains_network=False, conditional_fn=gaussian_cmi, reads_covariance=True),
)}


def options_of(name: str) -> Tuple[str, ...]:
    """The options of the estimator ``name``: the arguments of its function but the scores, the rows and the
    seed."""
    return tuple(p for p in inspect.signature(ESTIMATORS[name].fn).parameters if p not in ('scores', 'x', 'y', 'seed'))


def options_in(params: Mapping[str, Any]) -> Dict[str, Any]:
    """The options of the estimator that ``params`` names under the key ``estimator``, each with its value in
    ``params`` or its default."""
    name = setting(params, 'estimator')
    return {option: setting(params, option) for option in options_of(name)} if name in ESTIMATORS else {}


# Each estimator is a place of the rule on a name that a place does not have (neural_mi.places).
for _name in ESTIMATORS:
    register_estimator(_name, options_of(_name))

# help(nmi.Estimator) lists the options of each estimator (neural_mi.places.estimator_place), read from the functions
# of the estimators.
Estimator.__doc__ = inspect.cleandoc(Estimator.__doc__) + '\n\n' + '\n'.join(
    f"- ``{name!r}``: {listed_as([f'``{o}``' for o in options_of(name)]) if options_of(name) else 'none'}."
    for name in ESTIMATORS) + '\n'


def trains_network(name: Optional[str]) -> bool:
    """Whether the estimator ``name`` trains a network. A name that no record has counts as one that does."""
    spec = ESTIMATORS.get(name)
    return True if spec is None else spec.trains_network


def has_log_n_ceiling(name: Optional[str]) -> bool:
    """Whether the estimator ``name`` cannot exceed the log of the number of rows that it scores. The checks of a
    value against that ceiling read only such an estimator."""
    spec = ESTIMATORS.get(name)
    return spec is not None and spec.log_n_ceiling
