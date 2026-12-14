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

from neural_mi.analysis.dimensionality import (_prepare_dimensionality, produce_dimensionality,
                                               check_dimensionality_settings, mode_defaults as dimensionality_defaults)
from neural_mi.analysis.estimate import produce_estimates
from neural_mi.analysis.grid import split_grid
from neural_mi.analysis.pairwise import _prepare_pairwise, pair_keys, produce_pairwise
from neural_mi.analysis.precision import _prepare_precision, check_precision_settings, produce_precision
from neural_mi.analysis.quantity import QUANTITIES, QuantityKind
from neural_mi.defaults import RIGOROUS_SETTINGS, rigorous_settings, resolved


# ---------------------------------------------------------------------------
# The settings that the configs of the modes give run()
# ---------------------------------------------------------------------------

# The settings a mode's config gives run(), each with its type, bounds and default.
_WORKERS = {'n_workers': {'type': int, 'default': 1}}


# ---------------------------------------------------------------------------
# The modes, each declared once
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Mode:
    """Everything the library knows about a mode, declared once.

    run(), the grid and data checks, the results and the reference pages read
    these fields. What a mode accepts is the row of its analysis in
    :data:`ANALYSES`. Adding a mode takes a producer and one entry in
    :data:`MODES`.
    """
    # Runs the mode on the plan of the call: (plan, base_params, grid, *, ctx, to_bits, n_workers).
    produce: Callable[..., Dict[str, Any]]
    # The settings its config gives run(), each with its type, bounds and default.
    settings: Mapping[str, Dict[str, Any]] = field(default_factory=lambda: dict(_WORKERS))
    # The axis its producer adds within each configuration (result.settings['axis_keys']). The pairs of channels
    # take the names of their axis from the quantity (pair_keys), so their mode declares none.
    axis: Tuple[str, ...] = ()
    # Its analysis, whose row of ANALYSES says what it accepts.
    analysis: str = 'estimate'
    # The argument of a call that asks for it, such as pairwise. A procedure with such an argument is no mode of a
    # call.
    argument: Optional[str] = None
    # The public function that runs it, such as dimensionality. Its settings are the arguments of that function, so
    # the procedure is no mode of a call either.
    function: Optional[str] = None
    # The grid keys it sets itself, and the setting it takes each from.
    sets_itself: Mapping[str, str] = field(default_factory=dict)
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
    # It estimates pairs of channels. Without Y the pairs are channels of X, so a lag moves the first channel of each
    # pair against the second through a copy of X (engine._run_preparation_grid).
    pairs_of_channels: bool = False


_TERMS_HOLD_NO_EMBEDDINGS = ("every repeat trains one network per term of the quantity, and no one "
                             "network's embeddings describe it")

MODES: Dict[str, Mode] = {
    # One configuration shows the training curve of each repeat. Several configurations show the best of them in
    # the summary and their MI over the swept key in plot() and compare() (assemble.shown_as).
    'estimate': Mode(produce_estimates, figure='training', overlay='training', summary='sweep'),
    'precision': Mode(produce_precision, analysis='precision', function='coding_precision', axis=('corruption_level',),
                      settings={**_WORKERS, 'corruption_levels': {'type': list, 'required': True},
                                # corrupted_signal: 'x' corrupts only X, 'y' only Y, 'both' corrupts both
                                # simultaneously (useful for measuring shared spike-timing precision).
                                'corrupted_signal': {'type': str, 'default': 'x'},
                                'corruption_method': {'type': str, 'default': 'rounding'},
                                'n_noise_draws': {'type': int, 'default': 50},
                                'threshold_fraction': {'type': (float, list, tuple), 'default': 0.9}},
                      reads_critic=True, prepare=_prepare_precision, check=check_precision_settings,
                      figure='precision', summary='precision', draws_per_config=True),
    'pairwise': Mode(produce_pairwise, analysis='pairwise', argument='pairwise',
                     settings={**_WORKERS, 'pairs': {'type': (list, type(None)), 'default': None}}, prepare=_prepare_pairwise,
                     figure='matrix', summary='matrix', own_figure=True, draws_per_config=True,
                     axis_is_networks=True, pairs_of_channels=True),
    'dimensionality': Mode(produce_dimensionality, analysis='dimensionality', function='dimensionality',
                           axis=('channel_split_id', 'embedding_dim'),
                           settings={
                               **_WORKERS,
                               # The embedding dimensions to fit. 'auto' (or None) chooses them from the
                               # reference fit (analysis/dimensionality.py, GRID_REACH and the constants after it).
                               'embedding_dims': {'type': (list, tuple, range, str, type(None)), 'default': 'auto'},
                               'n_restarts': {'type': int, 'min': 1, 'default': 4},
                               'plateau_fraction': {'type': float, 'min': 0.0, 'default': 0.95},
                               # 'auto' (or None) is 64, fitted again larger when its participation ratio comes
                               # close to that.
                               'reference_dim': {'type': (int, str, type(None)), 'min': 2, 'default': 'auto'},
                               # 'random', 'spatial', 'lagged', 'horizontal', 'vertical', 'row_interleaved',
                               # 'column_interleaved', 'diagonal' or 'antidiagonal'.
                               'channel_split_method': {'type': str, 'default': 'random'},
                               # Random channel splits of X, no two alike; the other split methods give one.
                               'n_channel_splits': {'type': (int, type(None)), 'min': 1, 'default': None},
                               # With channel_split_method='lagged'.
                               'temporal_lag': {'type': int, 'default': 1},
                               # The channels of the first side, which select the split. The second side is the
                               # rest.
                               'first_side_channels': {'type': (list, tuple, type(None)), 'default': None},
                               # Each split's default grid stops after this many consecutive values at
                               # the threshold, and fewer values that confirm a dimension warn.
                               'confirm_steps': {'type': int, 'min': 1, 'default': 3},
                               # Warn when restarts below the reported dimension differ by more than
                               # this share of the plateau, and when the reference networks' held-out
                               # MI lies this share below their training MI.
                               'warn_restart_spread_above': {'type': float, 'min': 0.0, 'default': 0.1},
                               'warn_reference_held_out_shortfall_above': {'type': float, 'min': 0.0,
                                                                           'default': 0.1},
                           },
                           sets_itself={'embedding_dim': "embedding_dims=..."},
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
    estimated (plain MI when it is None). An estimate of a quantity of several terms shows its terms, or its two
    directions, in place of a training curve (``QuantityKind.figure`` and ``QuantityKind.summary``). A call with
    ``rigorous`` extrapolates every value. The figure of a single estimate is then its ladder. A result needs
    nothing else to draw and summarise itself, so a result loaded from a file draws without this registry.
    """
    spec = MODES[mode]
    kind = kind or QUANTITIES['mi']
    axis = list(pair_keys(kind)) if spec.pairs_of_channels else list(spec.axis)
    extrapolates = bool(rigorous)
    terms = spec.analysis == 'estimate' and not axis and len(kind.terms) > 1
    figure, summary = (kind.figure, kind.summary) if terms else (spec.figure, spec.summary)
    overlay = None if terms else spec.overlay
    return {
        'figure': 'extrapolation' if extrapolates and not axis else figure,
        'summary': summary,
        # Extrapolated estimates overlay their fits in place of their training curves.
        'overlay': 'extrapolations' if extrapolates and overlay == 'training' else overlay,
        'quantity': {'name': kind.name, 'symbol': kind.symbol, 'title': kind.title},
        'terms': [[key, label] for key, label in kind.components],
        'axis': axis,
        'signed': kind.signed,
        'extrapolates': extrapolates,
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
    # Repeats, the values of repeat_id in the grid.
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
    'pairwise': Accepts(without_y=True),
    'dimensionality': Accepts(several_terms='it reads the embeddings of one critic', rigorous=_NO_LADDER,
                              permutation=_NO_NULL, without_y=True,
                              repeats='its restarts are its repeats (n_restarts=...)'),
    'precision': Accepts(several_terms='it evaluates one frozen critic', rigorous=_NO_LADDER, permutation=_NO_NULL,
                         repeats=('it trains one baseline network for each configuration, and its noise draws '
                                  '(n_noise_draws=...) give the spread of its curve'),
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


def networks_of(mode: str, grid, settings: Mapping[str, Any], *, n_pairs: int = 1, n_terms: int = 1,
                n_permutations: int = 0) -> Tuple[int, bool]:
    """How many networks a call trains, and whether that number is exact.

    The number multiplies the configurations and repeats of ``grid``, the lags or pairs of the analysis, the
    ``n_terms`` terms that each estimate of the quantity trains, the two directions of transfer entropy (``both_directions``), the rungs of the gamma ladder
    (``rigorous``) and the runs of a permutation test. ``settings`` holds the settings of the call's analysis
    and of its correction. The dimensionality analysis trains ``n_restarts`` networks at its reference dimension
    and at every value of ``embedding_dims`` of every split. With ``embedding_dims='auto'`` it chooses its grid
    from the reference fit, so the number is then a lower bound.
    """
    spec = MODES[mode]
    configs, run_ids = split_grid(grid)
    exact = True
    if spec.analysis == 'dimensionality':
        dims = settings.get('embedding_dims')
        # 'auto' leaves the grid to the reference fit.
        dims = None if dims is None or isinstance(dims, str) else dims
        restarts = settings.get('n_restarts') or spec.settings['n_restarts']['default']
        per_estimate = (restarts * (1 + (len(dims) if dims is not None else 0))
                        * (settings.get('n_channel_splits') or 1))
        exact, estimates_of_a_repeat = dims is not None, 1
    else:
        per_estimate = n_terms * (2 if settings.get('both_directions') else 1)
        if settings.get('rigorous'):
            per_estimate *= sum(rigorous_settings({k: v for k, v in settings.items() if k in RIGOROUS_SETTINGS})
                                ['n_chunks'])
        estimates_of_a_repeat = n_pairs if spec.analysis == 'pairwise' else 1
    return len(configs) * len(run_ids) * estimates_of_a_repeat * per_estimate * (1 + n_permutations), exact


def named(mode: str, function: Optional[str] = None) -> str:
    """How a message names the analysis of ``mode``: the function that runs it, as ``dimensionality()``, the
    argument that asks for it, as ``pairwise=True``, or else ``function``, the public function that the call called,
    as ``transfer_entropy()``. Without ``function`` the estimate is named by the functions of the quantities."""
    spec = MODES[mode]
    if spec.function is not None:
        return f"{spec.function}()"
    if spec.argument is not None:
        return f"{spec.argument}=True"
    return f"{function}()" if function is not None else "the functions of a quantity, such as mi()"


def refuse(mode: str, request: str, asked: str, advice: str = '', function: Optional[str] = None,
           **context) -> None:
    """Raise when ``mode`` cannot give ``request`` (:func:`refusal`). ``asked`` names what the call asked for, and
    ``advice`` says what to do instead. ``function`` is the public function of the call (:func:`named`)."""
    reason = refusal(mode, request, **context)
    if reason is not None:
        raise ValueError(f"{asked} is not available for {named(mode, function)}, because {reason}."
                         + (f" {advice}" if advice else ''))


def produce(mode, plan, base_params, grid, *, ctx, to_bits, n_workers):
    """Run `mode`'s producer on the plan of the rows of the call. The observed call and every permutation trial
    come through here with the same arguments, except that X of a trial's plan is moved in time (see
    :mod:`neural_mi.analysis.permutation`). Every producer takes the plan, the settings, the grid and the keyword
    arguments below.

    `ctx` carries the mode's own settings (``pairs``, the rigorous fit
    settings, ``history_window``, ...), prepared once by :func:`neural_mi.engine.run`.
    """
    spec = MODES[mode]
    produced = spec.produce(plan, base_params, grid, ctx=ctx, to_bits=to_bits, n_workers=n_workers)
    return {**produced, 'axis_keys': produced.get('axis_keys', list(spec.axis))}
