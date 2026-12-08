# neural_mi/analysis/modes.py
"""The declaration of every analysis mode, given once (:data:`MODES`).

A mode names its producer, its config, its settings, its hooks and the names of its figure, its summary and its
overlay. :data:`ANALYSES` says what each analysis accepts. :func:`produce` runs the producer of a mode. The
observed call and every permutation trial go through it, so a null distribution is built from exactly the rows
the observed value was built from. The producers live in the modules of their procedures: plain estimates and
ladders in :mod:`neural_mi.analysis.estimate`, and the lag, the pairs, the dimensionality and the precision in
their own modules. They are module-level functions, so that a permutation trial can be sent to a worker process.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Union

import numpy as np

from neural_mi.analysis.dimensionality import (_dimensionality, _prepare_dimensionality,
                                               check_dimensionality_settings, mode_defaults as dimensionality_defaults)
from neural_mi.analysis.estimate import produce_estimates
from neural_mi.analysis.grid import split_grid
from neural_mi.analysis.lag import _prepare_lag, check_lag_settings, produce_lag
from neural_mi.analysis.pairwise import _prepare_pairwise, produce_pairwise
from neural_mi.analysis.precision import _prepare_precision, check_precision_settings, produce_precision
from neural_mi.analysis.quantity import QUANTITIES, QuantityKind
from neural_mi.config import (Conditional, Dimensionality, Interaction, Lag, Pairwise, Precision,
                              Rigorous, Transfer)
from neural_mi.defaults import RIGOROUS_SETTINGS, rigorous_settings, resolved


# ---------------------------------------------------------------------------
# The settings that the configs of the modes give run()
# ---------------------------------------------------------------------------

# The settings a mode's config gives run(), each with its type, bounds and default.
_WORKERS = {'n_workers': {'type': int, 'default': 1}}
# The fit of a rigorous ladder, in mode='rigorous' and in a difference quantity run with rigorous=True.
_FIT = {name: schema for name, schema in RIGOROUS_SETTINGS.items() if name not in ('gamma_range', 'temporal_chunking')}
_DIFFERENCE_SETTINGS = {**_WORKERS, 'rigorous': {'type': bool, 'default': False},
                        'gamma_range': RIGOROUS_SETTINGS['gamma_range'], **_FIT}


# ---------------------------------------------------------------------------
# The modes, each declared once
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Mode:
    """Everything the library knows about a mode, declared once.

    run(), the grid and data checks, the results and the reference pages read
    these fields. What a mode accepts is the row of its analysis in
    :data:`ANALYSES`. Adding a mode takes a config class, a producer and one
    entry in :data:`MODES`.
    """
    # Runs the mode: (mode, x, y, w, base_params, grid, *, ctx, to_bits, n_workers).
    produce: Callable[..., Dict[str, Any]]
    # Its config class, or None for a mode that takes no config of its own.
    config: Optional[type] = None
    # The settings its config gives run(), each with its type, bounds and default.
    settings: Mapping[str, Dict[str, Any]] = field(default_factory=lambda: dict(_WORKERS))
    # The axis its producer adds within each configuration (result.params['axis_keys']).
    axis: Tuple[str, ...] = ()
    # Its analysis, whose row of ANALYSES says what it accepts.
    analysis: str = 'estimate'
    # The grid keys it sets itself, and the setting it takes each from.
    sets_itself: Mapping[str, str] = field(default_factory=dict)
    # The quantity it estimates when that is not plain MI: its terms, its names and the title of its
    # figure (neural_mi/analysis/quantity.py).
    quantity: Optional[QuantityKind] = None
    # It windows inside each training task.
    windows_in_task: bool = False
    # It reads a trained critic, which a nonparametric estimator does not train.
    reads_critic: bool = False
    # It reads the critic's embedding of each side.
    reads_embeddings: bool = False
    # Its critic when the caller names none.
    critic: Optional[str] = None
    # The settings it sets itself when the caller left them unset: (params, user_set, has_y) -> settings.
    overrides: Optional[Callable[[Dict[str, Any], set, bool], Dict[str, Any]]] = None
    # Prepares its own settings for its producer (its ctx) from the record of the call (run.Call).
    prepare: Optional[Callable[[Any], Dict[str, Any]]] = None
    # Checks its own settings in the record of the call (validation.ParameterValidator).
    check: Optional[Callable[[Any], None]] = None
    # Its result is an extrapolation.
    extrapolates: bool = False
    # Its configurations are ranked by their held-out MI (Results.best).
    ranks: bool = False
    # The names of its figure of one configuration and of the figure in which compare() overlays results
    # (visualize/figures.py, FIGURES and OVERLAYS), and of the lines that summary() adds (results.py, SUMMARIES).
    # Every result carries them in its view (view_of).
    figure: Optional[str] = None
    summary: Optional[str] = None
    overlay: Optional[str] = None
    # It draws a figure of its own rather than into given axes.
    own_figure: bool = False
    # Its figure is per configuration, never a curve over the swept keys.
    draws_per_config: bool = False
    # Its axis is drawn like a swept key.
    groups_by_axis: bool = False
    # Each value of its axis is a network of its own. Precision's tau is one network evaluated many times.
    axis_is_networks: bool = False


_TERMS_HOLD_NO_EMBEDDINGS = ("every repeat trains one network per term of the quantity, and no one "
                             "network's embeddings describe it")

MODES: Dict[str, Mode] = {
    'estimate': Mode(produce_estimates, figure='training', overlay='training'),
    'sweep': Mode(produce_estimates, ranks=True, figure='training', summary='sweep'),
    'rigorous': Mode(produce_estimates, config=Rigorous,
                     settings={**_WORKERS, **RIGOROUS_SETTINGS},
                     extrapolates=True, figure='extrapolation',
                     overlay='extrapolations'),
    'lag': Mode(produce_lag, config=Lag, analysis='lag', axis=('lag',),
                settings={**_WORKERS, 'lag_range': {'type': (range, list, np.ndarray), 'required': True},
                          'equalize_n': {'type': bool, 'default': False}}, sets_itself={'lag': "Lag(lag_range=...)"},
                windows_in_task=True,
                prepare=_prepare_lag, check=check_lag_settings, figure='axis_curve', groups_by_axis=True,
                axis_is_networks=True),
    'precision': Mode(produce_precision, config=Precision, analysis='precision', axis=('tau',),
                      settings={**_WORKERS, 'tau_grid': {'type': list, 'required': True},
                                # corrupt_target: 'x' corrupts only X, 'y' only Y, 'both' corrupts both
                                # simultaneously (useful for measuring shared spike-timing precision).
                                'corrupt_target': {'type': str, 'default': 'x'},
                                'corruption_method': {'type': str, 'default': 'rounding'},
                                'n_noise_samples': {'type': int, 'default': 50},
                                'threshold_ratio': {'type': (float, list, tuple), 'default': 0.9}},
                      reads_critic=True, prepare=_prepare_precision, check=check_precision_settings,
                      figure='precision', summary='precision', draws_per_config=True),
    'conditional': Mode(produce_estimates, config=Conditional, settings=_DIFFERENCE_SETTINGS, quantity=QUANTITIES['conditional'],
                        figure='components'),
    'interaction': Mode(produce_estimates, config=Interaction, settings=_DIFFERENCE_SETTINGS, quantity=QUANTITIES['interaction'],
                        figure='components'),
    'transfer': Mode(produce_estimates, config=Transfer, settings=_DIFFERENCE_SETTINGS,
                     quantity=QUANTITIES['transfer_entropy'],
                     figure='directions', summary='directions'),
    'pairwise': Mode(produce_pairwise, config=Pairwise, analysis='pairwise', axis=('ch_x', 'ch_y'),
                     settings={**_WORKERS, 'pairs': {'type': (list, type(None)), 'default': None}}, prepare=_prepare_pairwise,
                     figure='matrix', summary='matrix', own_figure=True, draws_per_config=True,
                     axis_is_networks=True),
    'dimensionality': Mode(_dimensionality, config=Dimensionality, analysis='dimensionality',
                           axis=('split_id', 'embedding_dim'),
                           settings={
                               **_WORKERS,
                               # The embedding dimensions to fit. None chooses them from the reference fit.
                               'embedding_dims': {'type': (list, tuple, range, type(None)), 'default': None},
                               'n_restarts': {'type': int, 'min': 1, 'default': 4},
                               'saturation_ratio': {'type': float, 'min': 0.0, 'default': 0.95},
                               # None is 64, refitted larger when its participation ratio comes close to that.
                               'reference_dim': {'type': (int, type(None)), 'min': 2, 'default': None},
                               # 'random', 'spatial', 'temporal', 'index', 'horizontal', 'vertical',
                               # 'row_interleaved', 'col_interleaved', 'diagonal' or 'antidiagonal'.
                               'split_method': {'type': str, 'default': 'random'},
                               # Random channel splits of X, no two alike; the other split methods give one.
                               'n_splits': {'type': (int, type(None)), 'min': 1, 'default': None},
                               # With split_method='temporal'.
                               'lag': {'type': int, 'default': 1},
                               # With split_method='index': the channels of X. Y is the rest.
                               'channel_indices_x': {'type': (list, type(None)), 'default': None},
                               # Warn when the reference fit's MI is this close to its evaluation ceiling.
                               'ceiling_mi_fraction': {'type': float, 'default': 0.85},
                               # The default grid reaches grid_reach times the reference fit's
                               # participation ratio: every value up to grid_small or grid_medium,
                               # or grid_points values on a log scale beyond.
                               'grid_reach': {'type': float, 'min': 1.0, 'default': 2.0},
                               'grid_small': {'type': int, 'min': 1, 'default': 10},
                               'grid_medium': {'type': int, 'min': 1, 'default': 20},
                               'grid_points': {'type': int, 'min': 2, 'default': 10},
                               # The reference is refitted at refit_reach times the ratio when
                               # grid_reach times it reaches reference_fill of its dimension. The
                               # product of refit_reach and reference_fill must exceed grid_reach.
                               'reference_fill': {'type': float, 'min': 0.0, 'default': 0.75},
                               'refit_reach': {'type': float, 'min': 1.0, 'default': 4.0},
                               # Each split's default grid stops after this many consecutive values at
                               # the threshold, and fewer values that confirm a dimension warn.
                               'confirm_steps': {'type': int, 'min': 1, 'default': 3},
                               # Warn when restarts below the reported dimension differ by more than
                               # this share of the plateau, and when the reference networks' held-out
                               # MI lies this share below their training MI.
                               'restart_spread': {'type': float, 'min': 0.0, 'default': 0.1},
                               'held_out_gap': {'type': float, 'min': 0.0, 'default': 0.1},
                           },
                           sets_itself={'embedding_dim': "Dimensionality(embedding_dims=...)"},
                           reads_critic=True, reads_embeddings=True, critic='hybrid',
                           overrides=dimensionality_defaults, prepare=_prepare_dimensionality,
                           check=check_dimensionality_settings, figure='dimensionality',
                           summary='dimensionality', own_figure=True, draws_per_config=True,
                           axis_is_networks=True),
}


def mode_settings(mode: str, given: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Every setting of ``mode`` (``Mode.settings``) but the number of workers and the settings of the rigorous
    correction: the value in ``given`` that is not None, or else its default (:func:`neural_mi.defaults.resolved`).
    The analysis function of the mode receives them all."""
    own = {name: entry for name, entry in MODES[mode].settings.items()
           if name != 'n_workers' and name != 'rigorous' and name not in RIGOROUS_SETTINGS}
    return resolved(own, given)


def view_of(mode: str, kind: Optional[QuantityKind] = None, rigorous: Optional[bool] = None) -> Dict[str, Any]:
    """How a result of ``mode`` shows itself. :func:`neural_mi.analysis.assemble.build_results` writes it on the
    result as ``Results.view``.

    The view names the figure of one configuration, the summary and the overlay (``Mode``). It gives the name,
    the symbol and the title of the quantity, the keys and labels of the terms that the figure and the summary
    show beside it, the keys of the axis and the flags of the figure. ``kind`` is the quantity that the call
    estimated (the quantity of the mode, or plain MI, when it is None). A call with ``rigorous`` extrapolates
    every value. The figure of a single estimate is then its ladder. A result needs nothing else to draw and
    summarise itself, so a result loaded from a file draws without this registry.
    """
    spec = MODES[mode]
    kind = kind or spec.quantity or QUANTITIES['mi']
    extrapolates = spec.extrapolates or bool(rigorous)
    return {
        'figure': 'extrapolation' if extrapolates and not spec.axis else spec.figure,
        'summary': spec.summary,
        'overlay': spec.overlay,
        'quantity': {'name': kind.name, 'symbol': kind.symbol, 'title': kind.title},
        'terms': [[key, label] for key, label in kind.components],
        'axis': list(spec.axis),
        'signed': kind.signed,
        'extrapolates': extrapolates,
        'ranks': spec.ranks,
        'own_figure': spec.own_figure,
        'draws_per_config': spec.draws_per_config,
        'groups_by_axis': spec.groups_by_axis,
        'axis_is_networks': spec.axis_is_networks,
    }


# ---------------------------------------------------------------------------
# What each analysis accepts
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Accepts:
    """What an analysis accepts. A field is True when the analysis accepts the request. Otherwise it holds the
    reason why the analysis cannot give it, which the refusal quotes (:func:`refuse`)."""
    # A quantity of several terms, such as conditional MI.
    several_terms: Union[bool, str] = True
    # A grid of configurations.
    grid: Union[bool, str] = True
    # Repeats, the values of run_id in the grid.
    repeats: Union[bool, str] = True
    # The rigorous correction.
    rigorous: Union[bool, str] = True
    # The permutation test.
    permutation: Union[bool, str] = True
    # Returned embeddings.
    embeddings: Union[bool, str] = True
    # A call without Y.
    without_y: Union[bool, str] = 'it estimates the dependence between X and Y'
    # Custom split indices, which address the rows that the call passed.
    custom_split: Union[bool, str] = True


_NO_LADDER = 'no ladder is defined for its curve'
_NO_NULL = 'its curve has no null distribution'

# What each analysis accepts. USING.md shows the table, and tests/test_mode_registry.py checks it.
ANALYSES: Dict[str, Accepts] = {
    'estimate': Accepts(),
    'lag': Accepts(custom_split='it trains on copies of the data shifted by each lag'),
    'pairwise': Accepts(without_y=True),
    'dimensionality': Accepts(several_terms='it reads the embeddings of one critic', rigorous=_NO_LADDER,
                              permutation=_NO_NULL, without_y=True,
                              repeats='its restarts are its repeats (Dimensionality(n_restarts=...))'),
    'precision': Accepts(several_terms='it evaluates one frozen critic', rigorous=_NO_LADDER, permutation=_NO_NULL,
                         repeats=('it trains one baseline network for each configuration, and its noise samples '
                                  '(Precision(n_noise_samples=...)) give the spread of its curve'),
                         embeddings=('it trains one baseline network and reports how its MI degrades, so there is '
                                     'no repeat whose embeddings the result could hold')),
}


def refusal(mode: str, request: str, *, several_terms: bool = False, rigorous: Optional[bool] = None,
            by_offsets: Optional[bool] = None) -> Optional[str]:
    """The reason why ``mode`` cannot give ``request``, a field of :class:`Accepts`, or None when it can.

    The row of the mode's analysis in :data:`ANALYSES` decides first. A quantity of several terms and the rigorous
    correction then refuse returned embeddings in every analysis, because no one network describes the result. The
    rigorous correction and rows that the quantity builds by time offsets (``by_offsets``) also refuse custom split
    indices, because the networks train on rows other than the ones passed.
    """
    reason = getattr(ANALYSES[MODES[mode].analysis], request)
    if reason is not True:
        return reason
    if request == 'embeddings' and several_terms:
        return _TERMS_HOLD_NO_EMBEDDINGS
    if request == 'embeddings' and rigorous:
        return 'every repeat trains a network on each chunk of the gamma ladder'
    if request == 'custom_split' and rigorous:
        return 'it trains on chunks of the data with the rigorous correction'
    if request == 'custom_split' and by_offsets:
        return 'it trains on rows built by time offsets from the data'
    return None


def networks_of(mode: str, grid, settings: Mapping[str, Any], *, n_pairs: int = 1,
                n_permutations: int = 0) -> Tuple[int, bool]:
    """How many networks a call trains, and whether that number is exact.

    The number multiplies the configurations and repeats of ``grid``, the lags or pairs of the analysis, the terms
    of the quantity, the two directions of transfer entropy (``bidirectional``), the rungs of the gamma ladder
    (``rigorous``) and the runs of a permutation test. ``settings`` holds the settings of the call's analysis
    and of its correction. The dimensionality analysis trains ``n_restarts`` networks at its reference dimension
    and at every value of ``embedding_dims`` of every split. Without ``embedding_dims`` it chooses its grid from
    the reference fit, so the number is then a lower bound.
    """
    spec = MODES[mode]
    kind = spec.quantity or QUANTITIES['mi']
    configs, run_ids = split_grid(grid)
    exact = True
    if spec.analysis == 'dimensionality':
        dims = settings.get('embedding_dims')
        restarts = settings.get('n_restarts') or spec.settings['n_restarts']['default']
        per_estimate = restarts * (1 + (len(dims) if dims is not None else 0)) * (settings.get('n_splits') or 1)
        exact, estimates_of_a_repeat = dims is not None, 1
    else:
        per_estimate = len(kind.terms) * (2 if settings.get('bidirectional') else 1)
        if settings.get('rigorous') or spec.extrapolates:
            per_estimate *= sum(rigorous_settings({k: v for k, v in settings.items() if k in RIGOROUS_SETTINGS})
                                ['gamma_range'])
        lags = settings.get('lag_range')
        estimates_of_a_repeat = {'lag': len(lags) if lags is not None else 0, 'pairwise': n_pairs}.get(spec.analysis, 1)
    return len(configs) * len(run_ids) * estimates_of_a_repeat * per_estimate * (1 + n_permutations), exact


def refuse(mode: str, request: str, asked: str, advice: str = '', **context) -> None:
    """Raise when ``mode`` cannot give ``request`` (:func:`refusal`). ``asked`` names what the call asked for, and
    ``advice`` says what to do instead."""
    reason = refusal(mode, request, **context)
    if reason is not None:
        raise ValueError(f"{asked} is not available for mode='{mode}', because {reason}." + (f" {advice}" if advice else ''))


def produce(mode, x, y, w, base_params, grid, *, ctx, to_bits, n_workers):
    """Run `mode`'s producer. The observed call and every permutation trial come
    through here with the same arguments, except that a trial's `x` is moved in
    time (see :mod:`neural_mi.analysis.permutation`).

    `ctx` carries the mode's own settings (``lag_range``, the rigorous fit
    settings, ``history_window``, ...), prepared once by :func:`neural_mi.run`.
    """
    spec = MODES[mode]
    produced = spec.produce(mode, x, y, w, base_params, grid, ctx=ctx, to_bits=to_bits, n_workers=n_workers)
    return {**produced, 'axis_keys': list(spec.axis)}
