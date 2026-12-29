# neural_mi/analysis/quantity.py
"""What a quantity is, declared once, and how its terms combine.

A quantity is estimated from one, two or three terms on the same rows. A term is one estimate
I(X side; Y side), made by one trained network or by an estimator without a network. Conditional MI is the joint term
I(X,W;Y) minus the term I(W;Y). Interaction information subtracts I(X;Y) as well. Transfer entropy is the
conditional MI of the future of Y with the past of X, given the past of Y.

``QUANTITIES`` holds one :class:`QuantityKind` for each quantity. It declares plain MI, conditional MI and
interaction information for chosen signals, and one kind for each named quantity at chosen times, with the
offsets of its rows. A kind lists its terms (:class:`Term`), the name and symbol under which messages, figures
and summaries show it, and its parameters. A call asks for a kind with a :class:`Quantity`, and
:func:`resolve_quantity` checks the request against the kind.

The rows of a quantity at chosen times are built from offsets in three groups (``build_offset_arrays``). Group A is the
X side, group B the Y side and group C the conditioning set. The terms of a kind name the streams of a row
plan, and the groups enter the plan as the streams ``x``, ``y`` and ``w``. A kind whose offsets can give a
group C declares the terms of conditional MI. With parameters that give no group C it is plain MI of A and B.

The functions below the registry combine the estimates of the terms into the quantity and warn when the
combination cannot be read as it stands.
"""
import functools
import inspect
import math
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neural_mi.data.offsets import check_spec, validate_stride, validate_window
from neural_mi.data.rows import IDENTITY_KEY, describe_rows, same_rows
from neural_mi.defaults import setting
from neural_mi.estimators import ESTIMATORS
from neural_mi.exceptions import DifferenceWarning
from neural_mi.messages import user_stacklevel
from neural_mi.models.io import saved_paths
from neural_mi.places import check_value, empty_list, is_list
from neural_mi.transforms import RATE_QUANTITIES
from neural_mi.training.epochs import stands_above_zero
from neural_mi.units import mi_report_units


@dataclass(frozen=True)
class Term:
    """One estimate I(X side; Y side) of a quantity.

    ``key`` is its column in ``result.repeats``. The key of each term of a quantity of several terms starts with
    ``mi_``, so that :func:`neural_mi.units.is_information` finds it. ``sign`` is its sign in the combination. ``x``
    names the streams of the row plan on its X side, in the order in which the network reads them. ``y`` names the
    stream on its Y side. ``label`` names the term in messages, and a figure shows it as ``I(label)``. Two terms with
    the same key, sign and streams are the same estimate, whatever their labels.
    """
    key: str
    sign: int
    x: Tuple[str, ...]
    y: str = 'y'
    label: str = field(default='', compare=False)

    @property
    def raw(self) -> str:
        """The key under which a producer keeps the task results of the term: ``raw_`` and the key without its
        first part, such as ``raw_xw_y`` for ``mi_xw_y``."""
        return 'raw_' + self.key.split('_', 1)[-1]


@dataclass(frozen=True)
class QuantityKind:
    """What a quantity is.

    ``label`` names the quantity in messages, ``symbol`` in figures and summaries, and ``title`` is the title
    of its figure. ``terms`` are the terms whose signed sum is the quantity, and ``joint`` is the key of the
    term that contains every variable. ``signed`` says that the quantity can be negative. ``shows_terms`` says
    that its summary shows the terms beside the quantity (``shown_terms``). Its figure shows them too when
    ``figure`` is 'terms'. ``parameters`` gives each parameter of the quantity with its type, its bounds and
    its default. ``offsets`` builds the offsets of the rows of a quantity at chosen times from its parameters.
    ``reverse`` names the kind that measures the other direction (``opposite``). ``unconditioned_symbol`` is the
    symbol of the quantity where its parameters leave the conditioning group empty. ``figure`` and ``summary`` name
    the figure and the summary of an estimate of the quantity when it trains several terms (``Results.view``).
    ``signals`` gives the names under which the function of the quantity takes the streams X, Y and W, so that a
    message uses the words of the call. ``reports_n_rows`` says that a result without the rigorous correction gives
    the rows that every term trains on (``details[config_id]['n_rows']``).
    """
    name: str
    label: str
    terms: Tuple[Term, ...]
    symbol: str = ''
    signed: bool = False
    title: str = ''
    joint: Optional[str] = None
    shows_terms: bool = False
    parameters: Mapping[str, Dict[str, Any]] = field(default_factory=dict)
    offsets: Optional[Callable[..., Dict[str, Any]]] = None
    reverse: Optional[str] = None
    # The parameter that leaves the conditioning group empty at 0, and what the kind computes then.
    unconditioned: Optional[Tuple[str, str]] = None
    unconditioned_symbol: str = ''
    figure: str = 'terms'
    summary: Optional[str] = None
    signals: Tuple[str, str, str] = ('x', 'y', 'w')
    reports_n_rows: bool = False
    # Whether the call gives a third signal to condition on (:func:`given_w`).
    given_w: bool = False

    @property
    def opposite(self) -> Optional['QuantityKind']:
        """The kind that measures the other direction (``reverse``), given W where this kind is, or None."""
        return None if self.reverse is None else given_w(QUANTITIES[self.reverse], self.given_w)

    def streams_read(self) -> set:
        """The streams of a plan that the terms of the kind read: ``'x'``, ``'y'`` and ``'w'``."""
        return {name for term in self.terms for name in (*term.x, term.y)}

    @property
    def joint_term(self) -> Term:
        """The term that contains every variable (``joint``)."""
        return next(term for term in self.terms if term.key == self.joint)

    @property
    def shown_terms(self) -> Tuple[Tuple[str, str], ...]:
        """The terms that the figure and the summary show beside the quantity, as ``(key, name)``."""
        return tuple((term.key, f"I({term.label})") for term in self.terms) if self.shows_terms else ()

    @property
    def rate(self) -> bool:
        """Whether a time transform leaves the quantity unchanged (``transforms.RATE_QUANTITIES``)."""
        return self.name in RATE_QUANTITIES


@dataclass(frozen=True, init=False)
class Quantity:
    """A request for one kind of quantity with values for its parameters, as in
    ``Quantity('transfer_entropy', history_window=5)``. :func:`resolve_quantity` checks it against the kind."""
    name: str
    parameters: Mapping[str, Any]

    def __init__(self, name: str, **parameters):
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, 'parameters', dict(parameters))


def takes_a_list(name: str, schema: Mapping[str, Any]) -> bool:
    """Whether a parameter of a kind takes a list and runs every value of it. A window does, a whole number of time
    steps. The stride, a bool and a spec take one value."""
    return name != 'stride' and schema['type'] is int


def resolve_quantity(quantity, function: Optional[str] = None) -> Tuple[QuantityKind, Dict[str, Any]]:
    """The kind that ``quantity`` asks for, a :class:`Quantity` or the name of a kind, with every parameter of
    the kind: the value that the request gives, checked against its type and bounds, or else its default. A
    refusal of a parameter names ``function``, the function of the call, or else the kind."""
    request = quantity if isinstance(quantity, Quantity) else Quantity(quantity)
    if request.name not in QUANTITIES:
        raise ValueError(f"Unknown quantity '{request.name}'. The quantities are {', '.join(QUANTITIES)}.")
    kind = QUANTITIES[request.name]
    unknown = sorted(set(request.parameters) - set(kind.parameters))
    if unknown:
        accepted = ', '.join(kind.parameters) or 'none'
        raise ValueError(f"The quantity '{kind.name}' takes no parameter {', '.join(unknown)}. "
                         f"Its parameters are: {accepted}.")
    resolved = {}
    for name, schema in kind.parameters.items():
        if name not in request.parameters:
            if schema.get('required'):
                raise ValueError(f"The quantity '{kind.name}' needs the parameter {name}.")
            resolved[name] = schema.get('default')
            continue
        value = request.parameters[name]
        if name == 'stride':
            value = validate_stride(value, function or kind.name)
        elif takes_a_list(name, schema) and is_list(value):
            # A list for a window runs every value, one preparation of the rows each, as a list for the window of a
            # call does (engine._grid_with_window).
            if len(value) == 0:
                raise ValueError(empty_list(name))
            value = [validate_window(v, name, function or kind.name, schema.get('min', 1)) for v in value]
        elif schema['type'] is int and value is None and 'default' in schema and schema['default'] is None:
            # A window that is unset takes the length of another window (_OPTIONAL_WINDOW).
            value = None
        elif schema['type'] is int:
            value = validate_window(value, name, function or kind.name, schema.get('min', 1))
        else:
            check_value(f"{function or kind.name}({name}=...)", schema, value)
            if name == 'spec':
                # The groups of a spec and its offsets, each a whole number of time steps.
                value = {group: pairs for group, pairs in check_spec(value).items() if pairs or group in value}
        resolved[name] = value
    return kind, resolved


# The offsets of the quantities at chosen times
# ---------------------------------------------------------------------------

def _steps(name: str, first: int, last: int) -> list:
    """``(name, offset)`` for every offset from ``first`` to ``last``, both included."""
    return [(name, s) for s in range(first, last + 1)]


def te_spec(history_window: int, future_window: int, *, source: str = 'x',
            target: str = 'y', conditioned_on_w: bool = False) -> Dict[str, Any]:
    """The offsets of transfer entropy from ``source`` to ``target``, as a spec for
    :func:`neural_mi.data.offsets.build_offset_arrays`.

    A is the source's ``history_window`` steps, the rest of the joint term's X.
    B is the target's next ``future_window`` steps. C is the conditioning
    past, the target's ``history_window`` steps (and W's when
    ``conditioned_on_w``): the marginal term's X, and beside A the joint term's
    pair.
    """
    past = range(-history_window, 0)
    return {'A': [(source, s) for s in past],
            'B': [(target, s) for s in range(future_window)],
            'C': [(target, s) for s in past] + ([('w', s) for s in past] if conditioned_on_w else [])}


def _spec_active_information_storage(history_window: int, future_window: int) -> dict:
    return {'A': _steps('x', -history_window, -1), 'B': _steps('x', 0, future_window - 1)}


def _spec_predictive_information(history_window: int, future_window: Optional[int]) -> dict:
    """The past of X against its future. Without ``future_window`` the future is as long as the past."""
    future = history_window if future_window is None else future_window
    return {'A': _steps('x', -history_window, -1), 'B': _steps('x', 0, future - 1)}


def _spec_cross_predictive_information(history_window: int, future_window: Optional[int]) -> dict:
    """The past of X against the future of Y. Without ``future_window`` the future is as long as the past."""
    future = history_window if future_window is None else future_window
    return {'A': _steps('x', -history_window, -1), 'B': _steps('y', 0, future - 1)}


def _spec_instantaneous_mi() -> dict:
    return {'A': [('x', 0)], 'B': [('y', 0)]}


def _spec_mi_rate(history_window: int, half_window_x: int) -> dict:
    """X_all, the steps from ``-half_window_x`` to ``half_window_x`` around Y_0, given Y's ``history_window`` steps before
    Y_0. Without a history (``history_window=0``) it is one MI estimate."""
    spec = {'A': _steps('x', -half_window_x, half_window_x), 'B': [('y', 0)]}
    if history_window > 0:
        spec['C'] = _steps('y', -history_window, -1)
    return spec


def _spec_instantaneous_exchange(history_window: int) -> dict:
    """X_0 and Y_0 given both pasts of ``history_window`` steps, X's channels first. At ``history_window=0`` it is
    the MI of the present samples, I(X_0; Y_0)."""
    spec = _spec_instantaneous_mi()
    if history_window > 0:
        spec['C'] = _steps('x', -history_window, -1) + _steps('y', -history_window, -1)
    return spec


def _spec_directed_information_rate(history_window: int) -> dict:
    """X's past of ``history_window`` steps and X_0 against Y_0, given Y's past of ``history_window`` steps. At
    ``history_window=0`` it is the MI of the present samples."""
    spec = {'A': _steps('x', -history_window, 0), 'B': [('y', 0)]}
    if history_window > 0:
        spec['C'] = _steps('y', -history_window, -1)
    return spec


# The terms of plain MI, conditional MI and interaction information. Conditional MI reads the joint term's X
# side as ('x', 'w') and interaction information as ('w', 'x'). The second stream of the pair is the
# conditioning set of its difference, and KSG reads the pair in that order (neural_mi/analysis/task.py).
_PLAIN = (Term('mi', 1, ('x',), label='X;Y'),)
_CONDITIONAL = (Term('mi_xw_y', 1, ('x', 'w'), label='X,W;Y'), Term('mi_w_y', -1, ('w',), label='W;Y'))
_INTERACTION = (Term('mi_xw_y', 1, ('w', 'x'), label='X,W;Y'), Term('mi_x_y', -1, ('x',), label='X;Y'),
                Term('mi_w_y', -1, ('w',), label='W;Y'))

# The names under which the function of a quantity whose value depends on the order of its two signals takes the
# streams X, Y and W (neural_mi.quantities.DIRECTED).
_DIRECTED = ('source', 'target', 'given')

# The parameters of the quantities at chosen times. A window is a whole number of steps of at least its 'min'.
_STRIDE = {'stride': {'type': int, 'min': 1, 'default': 1}}


def _conditional(joint: str, marginal: str) -> Tuple[Term, ...]:
    """The terms of conditional MI under the names that a quantity at chosen times gives them. The joint term
    reads the pair (A, C). The marginal term reads C (:func:`neural_mi.analysis.estimate.offsets_plan`)."""
    return tuple(Term(term.key, term.sign, term.x, term.y, label)
                 for term, label in zip(_CONDITIONAL, (joint, marginal)))


def _window(minimum: int, default: Any = None) -> Dict[str, Any]:
    return ({'type': int, 'min': minimum, 'required': True} if default is None
            else {'type': int, 'min': minimum, 'default': default})


# A window that is unset by default and then takes the length of another window.
_OPTIONAL_WINDOW = {'type': int, 'min': 1, 'default': None}


QUANTITIES: Dict[str, QuantityKind] = {kind.name: kind for kind in (
    QuantityKind('mi', 'MI', _PLAIN, symbol='I(X;Y)', joint='mi'),
    QuantityKind('conditional_mi', 'Conditional MI', _CONDITIONAL, symbol='I(X;Y|W)',
                 title='Conditional MI terms', joint='mi_xw_y', shows_terms=True, signals=('x', 'y', 'given')),
    QuantityKind('interaction_information', 'Interaction information', _INTERACTION, symbol='II', signed=True,
                 title='Interaction information terms', joint='mi_xw_y', shows_terms=True),
    QuantityKind('transfer_entropy', 'TE(source→target)',
                 (Term('mi_both_pasts_target_future', 1, ('x', 'w'), label='xy_past;y_future'),
                  Term('mi_target_past_target_future', -1, ('w',), label='y_past;y_future')),
                 symbol='TE(source→target)', title='Transfer entropy', joint='mi_both_pasts_target_future',
                 parameters={'history_window': _window(1), 'future_window': _window(1, 1), **_STRIDE,
                             'both_directions': {'type': bool, 'default': False}},
                 offsets=te_spec, reverse='transfer_entropy_reverse', figure='directions', summary='directions',
                 signals=_DIRECTED, reports_n_rows=True, shows_terms=True),
    # The other direction of transfer entropy, from Y to X, on the offsets with the roles of X and Y swapped.
    QuantityKind('transfer_entropy_reverse', 'TE(target→source)',
                 (Term('mi_both_pasts_source_future', 1, ('x', 'w'), label='yx_past;x_future'),
                  Term('mi_source_past_source_future', -1, ('w',), label='x_past;x_future')),
                 symbol='TE(target→source)', joint='mi_both_pasts_source_future', signals=_DIRECTED, shows_terms=True,
                 offsets=lambda history_window, future_window, conditioned_on_w=False: te_spec(
                     history_window, future_window, source='y', target='x', conditioned_on_w=conditioned_on_w),
                 reverse='transfer_entropy'),
    QuantityKind('active_information_storage', 'active_information_storage', _PLAIN, joint='mi',
                 parameters={'history_window': _window(1), 'future_window': _window(1, 1), **_STRIDE},
                 offsets=_spec_active_information_storage),
    QuantityKind('predictive_information', 'predictive_information', _PLAIN, joint='mi',
                 parameters={'history_window': _window(1), 'future_window': _OPTIONAL_WINDOW, **_STRIDE},
                 offsets=_spec_predictive_information),
    QuantityKind('cross_predictive_information', 'cross_predictive_information', _PLAIN, joint='mi',
                 parameters={'history_window': _window(1), 'future_window': _OPTIONAL_WINDOW, **_STRIDE},
                 offsets=_spec_cross_predictive_information,
                 signals=_DIRECTED),
    QuantityKind('mi_rate', 'mi_rate', _conditional('X_all,Y_past;Y_0', 'Y_past;Y_0'), joint='mi_xw_y',
                 symbol='I(X_all;Y_0|Y_past)', title='MI rate terms', shows_terms=True,
                 parameters={'history_window': _window(0), 'half_window_x': _window(0), **_STRIDE},
                 offsets=_spec_mi_rate, unconditioned=('history_window', 'I(X_{-L..L}; Y_0) for L = half_window_x'),
                 unconditioned_symbol='I(X_all;Y_0)'),
    QuantityKind('instantaneous_exchange', 'instantaneous_exchange',
                 _conditional('X_0,X_past,Y_past;Y_0', 'X_past,Y_past;Y_0'), joint='mi_xw_y',
                 symbol='I(X_0;Y_0|X_past,Y_past)', title='Instantaneous exchange terms', shows_terms=True,
                 parameters={'history_window': _window(0), **_STRIDE}, offsets=_spec_instantaneous_exchange,
                 unconditioned=('history_window', 'I(X_0; Y_0), the MI within one time step'),
                 unconditioned_symbol='I(X_0;Y_0)'),
    QuantityKind('directed_information_rate', 'directed_information_rate',
                 _conditional('X_past,X_0,Y_past;Y_0', 'Y_past;Y_0'), joint='mi_xw_y',
                 symbol='I(X_past,X_0;Y_0|Y_past)', title='Directed information rate terms', shows_terms=True,
                 parameters={'history_window': _window(0), **_STRIDE}, offsets=_spec_directed_information_rate,
                 signals=_DIRECTED, unconditioned=('history_window', 'I(X_0; Y_0), the MI within one time step'),
                 unconditioned_symbol='I(X_0;Y_0)'),
    QuantityKind('custom_quantity', 'custom_quantity', _conditional('A,C;B', 'C;B'), joint='mi_xw_y',
                 symbol='I(A;B|C)', title='Custom quantity terms', shows_terms=True,
                 parameters={'spec': {'type': dict, 'required': True}, **_STRIDE}, offsets=lambda spec: spec,
                 unconditioned_symbol='I(A;B)'),
)}


def given_w(kind: QuantityKind, given: bool) -> QuantityKind:
    """``kind`` in a call that gives a stream W, as ``given`` says. Transfer entropy then conditions on the past of W
    beside the past of the target, so W joins the offsets of its rows and the labels of its terms. Every other kind
    stays as it is."""
    if not given or kind.offsets is None or 'conditioned_on_w' not in inspect.signature(kind.offsets).parameters:
        return kind
    return replace(kind, given_w=True, offsets=functools.partial(kind.offsets, conditioned_on_w=True),
                   terms=tuple(replace(term, label=term.label.replace('_past;', 'w_past;', 1)) for term in kind.terms))


# How the terms combine
# ---------------------------------------------------------------------------

def error_amplification(terms: Sequence[float], result: float) -> float:
    """Error-amplification factor for a quantity built by combining MI terms.

    Every quantity with a conditioning variable is computed as a combination of
    separately-trained MI estimates instead of being estimated directly, so
    ``I(X;Y|W) = I(X,W;Y) - I(W;Y)`` and
    ``II = I(X,W;Y) - I(X;Y) - I(W;Y)``.  Subtracting two similar numbers
    cancels most of the signal and none of the error, so the *relative* error on
    the answer is larger than the relative error on either term.  This
    function returns the condition number of that combination,

    .. math:: \\kappa = \\frac{\\sum_i |t_i|}{|\\text{result}|}

    which for the two-term case is the ``(t1 + t2) / (t1 - t2)`` given in
    ``THEORY.md``.  A term-wise relative error of ``eps`` becomes roughly
    ``kappa * eps`` on the result when the terms' errors are independent.

    Interpreting it:

    * ``kappa ~ 1`` means almost nothing cancels; the result is essentially one
      of the terms and errors pass through undamaged.
    * ``kappa >= 10`` means a small residual is being extracted from large,
      similar numbers.  A 1% term error becomes 10% or worse, and the
      result can change sign.

    The factor grows without bound as the result approaches zero, so it is
    largest for exactly the conclusion people most want to draw ("W explains
    away X").  A near-zero conditional quantity is the hardest value in the
    taxonomy to defend.

    Two caveats.  The terms share data, architecture and estimator, so part
    of their bias is common-mode and cancels; ``kappa`` is therefore an upper
    bound on the damage instead of a prediction.  Working the other way, the
    joint term is always the largest of the terms and so saturates the
    InfoNCE ceiling first, which biases the result toward zero.

    Parameters
    ----------
    terms : sequence of float
        The term MI estimates being combined.
    result : float
        The combined quantity.

    Returns
    -------
    float
        The amplification factor, ``inf`` when ``result`` is exactly zero, or
        ``nan`` when every term is zero, where nothing is combined.
    """
    total = sum(abs(c) for c in terms)
    if total == 0:
        return float('nan')
    if result == 0:
        return float('inf')
    return float(total / abs(result))


def warn_negative(quantity_name: str, value: float, units: str, estimator: str, category: type,
                  value_key: str = 'estimate') -> None:
    """Warn that an estimator that trains no network gave a negative value for a quantity that cannot be negative.
    ``value`` is in ``units``. ``category`` is the category of the warning: a difference of terms has one of its own.
    ``value_key`` is the column of the value in ``repeats``."""
    warnings.warn(
        f"{quantity_name} estimate is negative ({value:.4f} {units}). The quantity cannot be negative. It is reported "
        f"as 0 {units} and the measured value is kept as {value_key}_raw in result.repeats. With "
        f"nmi.Estimator('{estimator}') no network is trained. A negative estimate is a value near zero that the "
        f"estimator's bias and spread have moved below zero.", category, stacklevel=user_stacklevel())


def warn_combination(quantity_name: str, result: float, joint: tuple, marginals: Sequence[tuple],
                     settings: Dict[str, Any], *, signed: bool = False,
                     value_key: str = 'estimate') -> None:
    """Warn when a quantity combined from MI estimates cannot be read as it stands.

    ``joint`` and each of ``marginals`` are ``(label, value, key)``: the term's
    name for the message, its estimate in nats, and the key it is reported
    under. Each marginal is contained in the joint term, so the joint cannot
    carry less information than any of them. A joint estimate that came out
    below a marginal is reported first, and otherwise a high amplification
    factor. ``signed`` marks a quantity whose negative values are meaningful,
    such as interaction information. Any other quantity is reported as 0 when
    it comes out negative. ``repeats`` then keeps the measured value under
    ``value_key`` with ``_raw``.

    An estimator that trains no network and has a conditional form builds the joint term from
    the conditioning term and the conditional estimate on the same rows, so the
    terms do not err separately, and only a negative value is reported. Interaction
    information is the difference of two such estimates and can be negative, so it gets
    no message.
    """
    _scale, _units = mi_report_units(settings)
    name = settings.get('estimator')
    if name in ESTIMATORS and ESTIMATORS[name].conditional_fn is not None:
        if result < 0 and not signed:
            warn_negative(quantity_name, result * _scale, _units, name, DifferenceWarning, value_key)
        return
    negative = (f"{quantity_name} estimate is negative ({result * _scale:.4f} {_units}). The quantity cannot be "
                f"negative. It is reported as 0 {_units} and the measured value is kept as {value_key}_raw in "
                f"result.repeats.")
    # Amplification factors at or above Evaluation(warn_error_amplification_above=...) are warned about: a combination
    # that carries that many times its terms' relative error should not be read on its own.
    threshold = setting(settings, 'warn_error_amplification_above')
    j_label, j_value, _ = joint
    terms = [joint, *marginals]
    keys = ', '.join(f"'{key}'" for _, _, key in terms)
    short = [m for m in marginals if j_value < m[1]]
    if short:
        m_label, m_value, _ = max(short, key=lambda m: m[1])
        pair_amp = error_amplification([j_value, m_value], j_value - m_value)
        order = (f"The joint term I({j_label})={j_value * _scale:.4f} came out below "
                 f"the I({m_label})={m_value * _scale:.4f} it contains.")
        if pair_amp >= threshold:
            reading = (f"The two are close enough (error-amplification factor {pair_amp:.0f}x) "
                       f"for an error of about {100.0 / pair_amp:.3g}% in either one to flip the "
                       f"order. The true difference between them is most likely near zero. More "
                       f"repeats (a larger n_repeats) or more data narrow it.")
        else:
            reading = (f"At this error-amplification factor ({pair_amp:.1f}x) flipping the order "
                       f"takes an error of more than {100.0 / pair_amp:.3g}% in a term. One "
                       f"of the two networks most likely fell short. The joint network is the "
                       f"usual one because its input is larger. Train longer or with more "
                       f"capacity before reading the result.")
        if signed:
            warnings.warn(
                f"The terms of {quantity_name} ({result * _scale:.4f} {_units}) are in an "
                f"impossible order. {order} {reading} The estimates of the terms are in "
                f"result.repeats ({keys}).",
                DifferenceWarning, stacklevel=user_stacklevel(),
            )
        else:
            warnings.warn(
                negative + f" {order} {reading} The estimates of the terms are in result.repeats ({keys}).",
                DifferenceWarning, stacklevel=user_stacklevel(),
            )
        return
    amp = error_amplification([value for _, value, _ in terms], result)
    if amp >= threshold:
        count = {2: 'two', 3: 'three'}.get(len(terms), str(len(terms)))
        listing = ', '.join(f"I({label})={value * _scale:.4f}" for label, value, _ in terms)
        warnings.warn(
            f"{quantity_name} has an error-amplification factor of {amp:.1f}x, which reaches "
            f"Evaluation(warn_error_amplification_above={threshold:g}). It is a "
            f"small residual ({result * _scale:.4f} {_units}) of {count} much larger estimates "
            f"({listing}). If their errors were independent, a relative error of eps on each "
            f"would become roughly {amp:.0f}*eps on the result. The terms are trained on "
            f"the same rows and partly err together, which cancels some of that. Report the terms ({keys}) beside the "
            f"point estimate. Look for more data or more training before concluding that the "
            f"true value is small.",
            DifferenceWarning, stacklevel=user_stacklevel(),
        )


def rung(raw: Dict[str, Any], terms, joint: str) -> Dict[str, Any]:
    """One rung of a rigorous ladder of a difference quantity, from its call's result: the signed
    combination of the ``(key, sign)`` terms as measured under ``'train_mi'``, a measurement whatever its
    sign, the saved networks' paths under ``'model_path'`` when there are any, and under
    ``'curve_diagnosis'`` whether the joint term resolved, whose networks' results are ``raw[joint]``.

    The terms come combined by :func:`combine_terms`, so a rung whose term failed is NaN, and the fit
    leaves it out. The joint term holds every variable the others hold. On a chunk too small for it, its
    networks do not resolve and the difference says nothing, so the rung is ``'not_resolved'`` when any of
    them is, and the fit leaves it out too. A smaller term can read nothing because there is nothing there
    (W independent of Y), so its own curve does not decide.

    The rung reports the ceiling of its rows under ``'train_mi_ceiling'`` and the saturation of its joint term under
    ``'train_ceiling_fraction'``. Every term of a rung reads the same rows, so the terms share one ceiling. The joint
    term has the largest value, so it comes nearest to that ceiling.

    A rung with a term whose estimate stopped is NaN and gives the reason of the first such term under
    ``'training_error'``."""
    value = float(sum(sign * raw[key] for key, sign in terms))
    networks = [r for r in raw.get(joint) or [] if isinstance(r, dict)]
    diagnoses = [r.get('curve_diagnosis') for r in networks]
    out = {'train_mi': value, 'curve_diagnosis': 'not_resolved' if 'not_resolved' in diagnoses else
           next((d for d in diagnoses if d), None)}
    for key in ('train_mi_ceiling', 'train_ceiling_fraction'):
        values = [r[key] for r in networks if r.get(key) is not None]
        if values:
            out[key] = float(np.mean(values))
    reasons = [record['training_error'] for value in raw.values() if isinstance(value, list) for record in value
               if isinstance(record, dict) and record.get('training_error')]
    if reasons:
        out['training_error'] = reasons[0]
    paths = saved_paths(raw)
    if paths:
        out['model_path'] = tuple(paths)
    return out


def _gave_no_value(result: Mapping[str, Any]) -> bool:
    """Whether the task of a term produced no value, as the task of a network that failed to train does."""
    value = result.get('train_mi')
    return value is None or (isinstance(value, float) and math.isnan(value))


def term_values(results: Sequence[Dict[str, Any]]) -> Tuple[List[float], List[str]]:
    """One term's value in each repeat of a combined quantity, and what the term's network read there.

    The value is the term's reported ``train_mi``: a network's training-side
    value, 0 for a network that learned nothing, or an estimate without a network as
    computed. The state is one of:

    - ``'measured'``: the value is a measurement.
    - ``'nothing'``: the network learned nothing distinguishable from zero. Its
      held-out value never rose above zero, or its training-side value came out
      negative while its held-out value stood within noise of zero
      (:func:`neural_mi.training.epochs.stands_above_zero`). It enters as 0,
      which is the value of a term that is zero. A term that is not zero but
      that its network missed also enters as 0.
    - ``'failed'``: the term has no value. Its training-side value came out
      negative while its held-out value stood clearly above zero, so the two
      values of one network contradict each other, or its repeat produced no
      value at all.
    """
    values, states = [], []
    for result in results:
        value = result.get('train_mi')
        raw = result.get('train_mi_raw')
        if _gave_no_value(result):
            values.append(math.nan)
            states.append('failed')
        elif result.get('is_all_negative'):
            values.append(float(value))
            states.append('nothing')
        elif raw is not None and raw < 0:
            learned = stands_above_zero(result.get('test_mi'), result.get('test_eval_rows'), setting(result, 'above_zero_se'))
            values.append(math.nan if learned else float(value))
            states.append('failed' if learned else 'nothing')
        else:
            values.append(float(value))
            states.append('measured')
    return values, states


def _term_counts(keys_per_repeat, labels) -> str:
    counts = {}
    for keys in keys_per_repeat:
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
    return ', '.join(f"I({labels[key]}) in {count}" for key, count in counts.items())


def _refuse_different_rows(terms: Sequence[tuple], n: int, quantity_name: str) -> None:
    """Raise when the terms of one repeat read different rows (:func:`neural_mi.data.rows.same_rows`).

    Each term is estimated in a task of its own. The tasks build their rows from
    one plan. This check tests that they did. A difference of values measured on
    different rows compares different stretches of the data and has no meaning.
    """
    for i in range(n):
        read = [(label, results[i][IDENTITY_KEY]) for label, _, results, _ in terms
                if i < len(results) and isinstance(results[i], dict) and results[i].get(IDENTITY_KEY)]
        for label, identity in read[1:]:
            if not same_rows(read[0][1], identity):
                raise ValueError(
                    f"{quantity_name or 'A difference of trained terms'}: I({read[0][0]}) and "
                    f"I({label}) read different rows ({describe_rows(read[0][1])}, against "
                    f"{describe_rows(identity)}), so their difference would compare different "
                    f"stretches of the data and has no value. Every term of a difference reads the rows of one plan."
                )


def combine_terms(terms: Sequence[tuple], *, quantity_name: str = '', warn: bool = False,
                  value_key: str = 'estimate') -> Dict[str, Any]:
    """The repeats of a quantity combined from separately trained terms, by one rule for every such quantity.

    ``terms`` is a sequence of ``(label, key, results, sign)``: the term's name
    in messages (``'C;Y'``), the key its values are reported under
    (``'mi_w_y'``), its task results in repeat order and its sign in the
    combination. Repeats are paired by position, and the terms of a repeat that
    read different rows are refused. A repeat in which any term
    failed (:func:`term_values`) has no value: its combination and every one of
    its terms are NaN, and it is left out of the means and the spread. A term
    that learned nothing enters as 0. With ``warn``, one warning names the terms
    that failed and another the terms that learned nothing. ``value_key`` is the
    column of the combination in ``repeats``, ``estimate_reverse`` for the reverse
    direction of transfer entropy.

    Returns a dict with ``per_repeat`` (the combination in each repeat),
    ``term_values`` (``{key: values}``), ``failed`` and ``nothing`` (the keys of
    the terms that failed, and that learned nothing, in each repeat), ``means``
    (``{key: mean over the repeats with a value}``) and ``value`` (the mean
    combination over those repeats, NaN when there are none).
    """
    n = max((len(results) for _, _, results, _ in terms), default=0)
    _refuse_different_rows(terms, n, quantity_name)
    columns = []
    for _, _, results, _ in terms:
        values, states = term_values(results)
        columns.append((values + [math.nan] * (n - len(values)),
                        states + ['failed'] * (n - len(states))))
    failed_keys = [[key for (_, key, _, _), (_, states) in zip(terms, columns) if states[i] == 'failed']
                   for i in range(n)]
    nothing_keys = [[key for (_, key, _, _), (_, states) in zip(terms, columns) if states[i] == 'nothing']
                    for i in range(n)]
    used = [i for i in range(n) if not failed_keys[i]]
    values_of = {key: [values[i] if not failed_keys[i] else math.nan for i in range(n)]
                  for (_, key, _, _), (values, _) in zip(terms, columns)}
    per_repeat = [sum(sign * values_of[key][i] for _, key, _, sign in terms)
                  if not failed_keys[i] else math.nan for i in range(n)]
    means = {key: (float(np.mean([values_of[key][i] for i in used])) if used else math.nan)
             for _, key, _, _ in terms}
    value = float(np.mean([per_repeat[i] for i in used])) if used else math.nan
    labels = {key: label for label, key, _, _ in terms}
    if warn and len(used) < n:
        # A term has no value for one of two reasons (term_values). The warning gives the reasons that came up.
        valueless = [[key for _, key, results, _ in terms if i >= len(results) or _gave_no_value(results[i])]
                     for i in range(n)]
        contradicting = [[key for key in failed_keys[i] if key not in valueless[i]] for i in range(n)]
        reasons = []
        if any(contradicting):
            reasons.append(
                f"The network of a term gave a negative value on its training rows while its held-out value stood "
                f"clearly above zero ({_term_counts(contradicting, labels)}). The two values contradict each other. "
                f"The usual causes are too few epochs or samples. Data far from unit scale can also cause it when "
                f"the encoders do not scale their input.")
        if any(valueless):
            reasons.append(f"The network of a term failed to train or gave no value "
                           f"({_term_counts(valueless, labels)}).")
        # The reverse direction of transfer entropy has a mean and no spread of its own.
        columns = f"{value_key}_mean" + (" and estimate_std" if value_key == 'estimate' else '')
        warnings.warn(
            f"{quantity_name}: {n - len(used)} of {n} repeats are left out of {columns} because a term has no value. "
            f"{' '.join(reasons)} Those repeats are NaN in result.repeats, where "
            f"failed_term names the term, and each network's values are in details[config_id]['trainings'].",
            DifferenceWarning, stacklevel=user_stacklevel(),
        )
    if warn and any(nothing_keys[i] for i in used):
        warnings.warn(
            f"{quantity_name}: a term learned nothing distinguishable from zero and enters as 0 "
            f"({_term_counts([nothing_keys[i] for i in used], labels)}). That is the value of a "
            f"term that is zero. A term that is not zero but that its network missed also enters as 0. "
            f"A missed term that is subtracted makes the result too high by the value of the term. "
            f"A missed term that is added makes it too low by that value. Each network's values are in "
            f"details[config_id]['trainings'].",
            DifferenceWarning, stacklevel=user_stacklevel(),
        )
    return {'per_repeat': per_repeat, 'term_values': values_of, 'failed': failed_keys,
            'nothing': nothing_keys, 'means': means, 'value': value}


def directionality_index(te_xy: float, estimate_reverse: float) -> float:
    """(TE_xy - TE_yx) / (|TE_xy| + |TE_yx|), NaN when either direction is NaN, 0.0 when both are zero."""
    total = abs(te_xy) + abs(estimate_reverse)
    if math.isnan(total):
        return math.nan
    return (te_xy - estimate_reverse) / total if total > 1e-10 else 0.0


# ---------------------------------------------------------------------------
# The terms of a quantity combined from the results of their tasks
# ---------------------------------------------------------------------------

def combine_results(kind: QuantityKind, results: Dict[str, List[Dict[str, Any]]], *,
                    warn: bool = False, value_key: str = 'estimate') -> Dict[str, Any]:
    """The repeats of ``kind`` combined from the task results of its terms
    (:func:`neural_mi.analysis.estimate.estimate_steps`), by the
    rule of :func:`neural_mi.analysis.quantity.combine_terms`. With ``warn`` it warns about the terms that
    failed or learned nothing."""
    return combine_terms([(term.label, term.key, results.get(term.key) or [], term.sign) for term in kind.terms],
                         quantity_name=kind.label, warn=warn, value_key=value_key)


def rung_of(kind: QuantityKind, results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """One rung of the ladder of ``kind`` from the task results of its terms: the terms combined
    (:func:`combine_results`) and read as a rung (:func:`neural_mi.analysis.quantity.rung`).

    A rung is one point of the ladder and never the reported result, so its combination gives no warning. A
    term that failed makes the rung NaN. The fit leaves such a rung out."""
    combined = combine_results(kind, results)
    raw = {**combined['means'], **{term.raw: results[term.key] for term in kind.terms}}
    return rung(raw, tuple((term.key, term.sign) for term in kind.terms), joint=kind.joint_term.raw)

