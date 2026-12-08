# neural_mi/estimators/__init__.py
"""The estimators of mutual information, each registered once under the name that ``estimator=`` takes.

A bound (``'infonce'``, ``'smile'``, ``'tuba'``, ``'nwj'``) is computed from the score matrix of a trained
critic. KSG (``'ksg'``) reads the information from the rows directly and trains no network.
"""
from dataclasses import dataclass
from typing import Callable, Optional

from .bounds import infonce_lower_bound, nwj_lower_bound, smile_lower_bound, tuba_lower_bound
from .ksg import ksg_cmi, ksg_mi


@dataclass(frozen=True)
class EstimatorSpec:
    """One estimator: its name, its function and what the library may assume about it.

    ``trains_network`` is true for a bound on the scores of a trained critic and false for an estimator that
    reads the rows directly. ``conditional_fn`` is the conditional form that the joint term of a difference
    uses, for an estimator that has one. ``log_n_ceiling`` is true for a bound that cannot exceed the log of
    the number of rows that it scores.
    """
    name: str
    fn: Callable
    trains_network: bool
    conditional_fn: Optional[Callable] = None
    log_n_ceiling: bool = False


ESTIMATORS = {spec.name: spec for spec in (
    EstimatorSpec('infonce', infonce_lower_bound, trains_network=True, log_n_ceiling=True),
    EstimatorSpec('smile', smile_lower_bound, trains_network=True),
    EstimatorSpec('tuba', tuba_lower_bound, trains_network=True),
    EstimatorSpec('nwj', nwj_lower_bound, trains_network=True),
    EstimatorSpec('ksg', ksg_mi, trains_network=False, conditional_fn=ksg_cmi),
)}


def trains_network(name: Optional[str]) -> bool:
    """Whether the estimator ``name`` trains a network. A name that no record has counts as one that does."""
    spec = ESTIMATORS.get(name)
    return True if spec is None else spec.trains_network
