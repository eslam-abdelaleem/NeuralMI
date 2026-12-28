# neural_mi/analysis/analyses.py
"""The declaration of every analysis, given once (:data:`ANALYSES`).

An analysis names its producer, its settings, what it accepts, its hooks and the names of its figure, its summary
and its overlay. :func:`produce` runs the producer of an analysis. The observed call and every permutation trial go
through it, so a null distribution is built from exactly the rows the observed value was built from. The producers
live in the modules of their analyses: plain estimates and ladders in :mod:`neural_mi.analysis.estimate`, and the
pairs, the dimensionality and the precision in their own modules. They are module-level functions, so that a
permutation trial can be sent to a worker process.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from neural_mi.analysis.dimensionality import (CRITIC as DIMENSIONALITY_CRITIC, SPLIT_METHODS, prepare_dimensionality,
                                               produce_dimensionality, networks_per_estimate, lagged_streams,
                                               check_dimensionality_settings, analysis_defaults)
from neural_mi.analysis.estimate import produce_estimates
from neural_mi.analysis.grid import split_grid
from neural_mi.analysis.runner import drive
from neural_mi.analysis.pairwise import prepare_pairwise, pair_keys, produce_pairwise
from neural_mi.analysis.precision import check_precision_settings, prepare_precision, produce_precision
from neural_mi.analysis.quantity import QUANTITIES, QuantityKind
from neural_mi.data.corruption import METHODS as CORRUPTION_METHODS
from neural_mi.defaults import rigorous_settings, resolved


# ---------------------------------------------------------------------------
# The analyses, each declared once
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Analysis:
    """Everything the library knows about an analysis, declared once.

    :func:`neural_mi.engine.run`, the grid and data checks, the results and the reference pages read these fields. A field of a request,
    such as ``rigorous``, is True when the analysis accepts the request. Otherwise it holds the reason why the
    analysis cannot give it, which the refusal quotes (:func:`refuse`). Adding an analysis takes a producer and one
    entry in :data:`ANALYSES`.
    """
    # Runs the analysis on the plan of one value of the call: (plan, settings, grid, *, ctx, to_bits). It is a
    # generator that hands its tasks to the runner in batches and returns what it produced (analysis.runner.drive).
    produce: Callable[..., Any]
    # The settings that its function gives engine.run, each with its type, bounds and default.
    settings: Mapping[str, Dict[str, Any]] = field(default_factory=dict)
    # The axis its producer adds within each configuration (result.settings['axis_keys']). The pairs of channels
    # take the names of their axis from the quantity (pair_keys), so their analysis declares none.
    axis: Tuple[str, ...] = ()
    # The argument of a call that asks for it, such as pairwise.
    argument: Optional[str] = None
    # The public function that runs it, such as dimensionality. Its settings are the arguments of that function.
    function: Optional[str] = None
    # The grid keys it sets itself, and the setting it takes each from.
    sets_itself: Mapping[str, str] = field(default_factory=dict)
    # It reads a trained critic, which KSG and the Gaussian estimator do not have.
    reads_critic: bool = False
    # It reads the critic's embedding of each side.
    reads_embeddings: bool = False
    # Its critic when the caller names none.
    critic: Optional[str] = None
    # The settings it sets itself when the caller left them unset: (params, user_set, has_y) -> settings.
    overrides: Optional[Callable[[Dict[str, Any], set, bool], Dict[str, Any]]] = None
    # Prepares its own settings for its producer (its ctx) from the record of the call (engine.Call).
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
    # Each value of its axis is a network of its own. Precision's tau is one network evaluated many times.
    axis_is_networks: bool = False
    # It estimates pairs of channels. Without Y the pairs are channels of X (engine.Call.pairs_of_one_signal), so a
    # lag moves the first channel of each pair against the second through a copy of X (engine._run_preparation_grid).
    pairs_of_channels: bool = False
    # The streams that its rows read, from those of the call and its own settings. The lagged split of dimensionality()
    # reads X beside the samples of X temporal_lag later. Without it the rows read the streams of the call.
    streams: Optional[Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]]] = None
    # The networks that one estimate trains and whether that number is exact, from the resolved settings of the
    # analysis, whether the call has a signal Y and the channels of X (networks_of). Without it an estimate trains
    # one network for each term of the quantity.
    networks: Optional[Callable[[Mapping[str, Any], bool, int], Tuple[int, bool]]] = None
    # The requests: a quantity of several terms (such as conditional MI), repeats (the values of repeat_id in the
    # grid), the rigorous correction, the permutation test and returned embeddings. Every analysis accepts a grid of
    # configurations and custom split indices.
    several_terms: Union[bool, str] = True
    repeats: Union[bool, str] = True
    rigorous: Union[bool, str] = True
    permutation: Union[bool, str] = True
    embeddings: Union[bool, str] = True


_TERMS_HOLD_NO_EMBEDDINGS = ("every repeat trains one network per term of the quantity, and no one "
                             "network's embeddings describe it")
_NO_LADDER = 'no ladder is defined for its curve'
_NO_NULL = 'its curve has no null distribution'

ANALYSES: Dict[str, Analysis] = {
    # One configuration shows the training curve of each repeat. Several configurations show the best of them in
    # the summary and their MI over the swept key in plot() and compare() (assemble.shown_as).
    'estimate': Analysis(produce_estimates, figure='training', overlay='training', summary='training'),
    'pairwise': Analysis(produce_pairwise, argument='pairwise',
                     settings={'pairs': {'type': (list, type(None)), 'default': None}}, prepare=prepare_pairwise,
                     figure='matrix', summary='matrix', own_figure=True, draws_per_config=True,
                     axis_is_networks=True, pairs_of_channels=True),
    'dimensionality': Analysis(produce_dimensionality, function='dimensionality',
                           axis=('channel_split_id', 'embedding_dim'),
                           settings={
                               # The embedding dimensions to fit. 'auto' (or None) chooses them from the
                               # reference fit (analysis/dimensionality.py, GRID_REACH and the constants after it).
                               'embedding_dims': {'type': (list, tuple, range, str, type(None)), 'words': ('auto',),
                                                  'items': {'type': int, 'min': 1}, 'min_items': 1,
                                                  'default': 'auto'},
                               'n_restarts': {'type': int, 'min': 1, 'default': 4},
                               # A fraction of the plateau.
                               'plateau_fraction': {'type': float, 'above': 0.0, 'max': 1.0, 'default': 0.95},
                               # 'auto' (or None) is 64, fitted again larger when its participation ratio comes
                               # close to that.
                               'reference_dim': {'type': (int, str, type(None)), 'min': 2, 'words': ('auto',),
                                                 'default': 'auto'},
                               'channel_split_method': {'type': str, 'choices': SPLIT_METHODS, 'default': 'random'},
                               # Random channel splits of X, no two alike; the other split methods give one.
                               'n_channel_splits': {'type': (int, type(None)), 'min': 1, 'default': None},
                               # With channel_split_method='lagged'. A lag of 0 pairs each sample with itself.
                               'temporal_lag': {'type': int, 'min': 1, 'default': 1},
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
                           sets_itself={'embedding_dim': "dimensionality(embedding_dims=...)"},
                           reads_critic=True, reads_embeddings=True, critic=DIMENSIONALITY_CRITIC,
                           overrides=analysis_defaults, prepare=prepare_dimensionality,
                           check=check_dimensionality_settings, figure='dimensionality',
                           summary='dimensionality', own_figure=True, draws_per_config=True,
                           axis_is_networks=True, streams=lagged_streams, networks=networks_per_estimate,
                           several_terms='it reads the embeddings of one critic', rigorous=_NO_LADDER,
                           permutation=_NO_NULL, repeats='its restarts are its repeats (n_restarts=...)'),
    'coding_precision': Analysis(produce_precision, function='coding_precision', axis=('corruption_level',),
                             settings={'corruption_levels': {'type': list, 'items': {'type': float, 'min': 0.0},
                                                             'min_items': 1, 'required': True},
                                       # corrupted_signal: 'x' corrupts only X, 'y' only Y, 'both' corrupts both
                                       # simultaneously (useful for measuring shared spike-timing precision).
                                       'corrupted_signal': {'type': str, 'choices': ('x', 'y', 'both'),
                                                            'default': 'x'},
                                       'corruption_method': {'type': str, 'choices': CORRUPTION_METHODS,
                                                             'default': 'rounding'},
                                       'n_noise_draws': {'type': int, 'min': 1, 'default': 50},
                                       # A fraction of the baseline, or a list of such fractions.
                                       'threshold_fraction': {'type': (float, list, tuple), 'above': 0.0, 'max': 1.0,
                                                              'items': {'type': float, 'above': 0.0, 'max': 1.0},
                                                              'min_items': 1, 'default': 0.9}},
                             reads_critic=True, prepare=prepare_precision, check=check_precision_settings,
                             figure='precision', summary='precision', draws_per_config=True,
                             several_terms='it evaluates one frozen critic', rigorous=_NO_LADDER, permutation=_NO_NULL,
                             repeats=('it trains one baseline network for each configuration, and its noise draws '
                                      '(n_noise_draws=...) give the spread of its curve'),
                             embeddings=('it trains one baseline network and reports how its MI degrades, so there '
                                         'is no repeat whose embeddings the result could hold')),
}


def analysis_settings(analysis: str, given: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Every setting of ``analysis`` (``Analysis.settings``): the value in ``given`` that is not None, or else its
    default (:func:`neural_mi.defaults.resolved`). The function of the analysis receives them all."""
    return resolved(ANALYSES[analysis].settings, given)


def view_of(analysis: str, kind: Optional[QuantityKind] = None, rigorous: Optional[bool] = None) -> Dict[str, Any]:
    """How a result of ``analysis`` shows itself. :func:`neural_mi.analysis.assemble.build_results` writes it on
    the result as ``Results.view``.

    The view names the figure of one configuration, the summary and the overlay (``Analysis``). It gives the name,
    the symbol and the title of the quantity, the keys and labels of the terms that the summary and the figure of the
    components show beside it, those of the reverse direction of a quantity that has one, the keys of the axis and
    the flags of the figure. ``kind`` is the quantity that the call estimated (plain MI when it is None). An estimate
    of a quantity of several terms shows its terms, or its two directions, in place of a training curve
    (``QuantityKind.figure`` and ``QuantityKind.summary``). A call with ``rigorous`` extrapolates every value. The
    figure of a single estimate is then its ladder. A result needs nothing else to draw and summarise itself, so a
    result loaded from a file draws without this registry.
    """
    spec = ANALYSES[analysis]
    kind = kind or QUANTITIES['mi']
    axis = list(pair_keys(kind)) if spec.pairs_of_channels else list(spec.axis)
    extrapolates = bool(rigorous)
    # An estimate without an axis shows the terms of its quantity.
    terms = not axis and len(kind.terms) > 1
    figure, summary = (kind.figure, kind.summary) if terms else (spec.figure, spec.summary)
    overlay = None if terms else spec.overlay
    return {
        'figure': 'extrapolation' if extrapolates and not axis else figure,
        'summary': summary,
        # Extrapolated estimates overlay their fits in place of their training curves.
        'overlay': 'extrapolations' if extrapolates and overlay == 'training' else overlay,
        'quantity': {'name': kind.name, 'symbol': kind.symbol, 'title': kind.title},
        'terms': [[key, label] for key, label in kind.components],
        'reverse_terms': [[key, label] for key, label in (QUANTITIES[kind.reverse].components if kind.reverse else ())],
        'axis': axis,
        'extrapolates': extrapolates,
        'own_figure': spec.own_figure,
        'draws_per_config': spec.draws_per_config,
        'axis_is_networks': spec.axis_is_networks,
    }


def refusal(analysis: str, request: str, *, several_terms: bool = False, rigorous: Optional[bool] = None,
            by_offsets: Optional[bool] = None) -> Optional[str]:
    """The reason why ``analysis`` cannot give ``request``, or None when it can. ``request`` is a field of a request
    of :class:`Analysis`, or ``'custom_split'`` for custom split indices.

    The entry of the analysis in :data:`ANALYSES` decides first. Every analysis accepts custom split indices. A quantity
    of several terms and the rigorous correction then refuse returned embeddings in every analysis, because no one
    network describes the result. The rigorous correction and rows that the quantity builds by time offsets
    (``by_offsets``) also refuse custom split indices, because the networks train on rows other than the ones passed.
    """
    reason = True if request == 'custom_split' else getattr(ANALYSES[analysis], request)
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


def networks_of(analysis: str, grid, settings: Mapping[str, Any], *, rigorous: Optional[Mapping[str, Any]] = None,
                both_directions: bool = False, n_pairs: Union[int, Sequence[int]] = 1,
                n_terms: Union[int, Sequence[int]] = 1, n_permutations: int = 0, has_y: bool = True,
                n_channels: int = 0) -> Tuple[List[int], bool]:
    """How many networks each configuration of a call trains, in the order of the configurations of ``grid``, and
    whether these numbers are exact.

    The number of a configuration multiplies its repeats, the pairs of the analysis (``n_pairs``), the terms that each
    of its estimates trains (``n_terms``), the rungs of the gamma ladder (``rigorous``, the settings of the
    correction, or None without it) and the directions that it estimates. The call estimates one direction, or two
    under ``both_directions``. Each of the ``n_permutations`` trials of a permutation test estimates one
    (:func:`neural_mi.analysis.permutation.permutation_nulls`). ``n_pairs`` and ``n_terms`` give one number for every
    configuration or a list with the number of each configuration. ``settings`` are the settings of the analysis.

    An analysis that counts the networks of its estimate itself (``Analysis.networks``), such as ``dimensionality()``,
    gives that number and whether it is exact. It reads whether the call has a signal Y (``has_y``) and the channels
    of X (``n_channels``). Their defaults describe a call with a signal Y.
    """
    spec = ANALYSES[analysis]
    configs, repeat_ids = split_grid(grid)

    def each(number):
        return list(number) if isinstance(number, (list, tuple)) else [number] * len(configs)

    if spec.networks is not None:
        per_estimate, exact = spec.networks(analysis_settings(analysis, settings), has_y, n_channels)
        per_estimates = [per_estimate] * len(configs)
    else:
        rungs = sum(rigorous_settings(rigorous)['n_chunks']) if rigorous is not None else 1
        per_estimates = [terms * rungs for terms in each(n_terms)]
        exact = True
    estimates_of_a_repeat = each(n_pairs) if spec.pairs_of_channels else [1] * len(configs)
    directions = (2 if both_directions else 1) + n_permutations
    return [len(repeat_ids) * estimates * per_estimate * directions
            for estimates, per_estimate in zip(estimates_of_a_repeat, per_estimates)], exact


def named(analysis: str, function: Optional[str] = None) -> str:
    """How a message names ``analysis``: the function that runs it, as ``dimensionality()``, the argument that asks
    for it, as ``pairwise=True``, or else ``function``, the public function that the call called, as
    ``transfer_entropy()``. Without ``function`` the estimate is named by the functions of the quantities."""
    spec = ANALYSES[analysis]
    if spec.function is not None:
        return f"{spec.function}()"
    if spec.argument is not None:
        return f"{spec.argument}=True"
    return f"{function}()" if function is not None else "the functions of a quantity, such as mi()"


def refuse(analysis: str, request: str, asked: str, advice: str = '', function: Optional[str] = None,
           **context) -> None:
    """Raise when ``analysis`` cannot give ``request`` (:func:`refusal`). ``asked`` names what the call asked for,
    and ``advice`` says what to do instead. ``function`` is the public function of the call (:func:`named`)."""
    reason = refusal(analysis, request, **context)
    if reason is not None:
        raise ValueError(f"{asked} is not available for {named(analysis, function)}, because {reason}."
                         + (f" {advice}" if advice else ''))


def produce(analysis, values, *, to_bits, n_workers):
    """Run the producer of ``analysis`` on each value of a call and return what each produced, in their order.
    ``values`` holds the plan, the settings, the grid and the ctx of each value: one value for a call, one for each
    value of a list of lags or of windows. The tasks of every value go to the runner in one list with ``n_workers``
    (:func:`neural_mi.analysis.runner.drive`), as the tasks of every pair of channels do. The observed call and every
    permutation trial come through here, except that X of a trial's plan is moved in time (see
    :mod:`neural_mi.analysis.permutation`).

    The ctx of a value carries the settings of the analysis (``pairs``, the rigorous fit settings,
    ``history_window``, ...), prepared once for the value by :func:`neural_mi.engine.run`.
    """
    spec = ANALYSES[analysis]
    runs = [spec.produce(plan, settings, grid, ctx=ctx, to_bits=to_bits) for plan, settings, grid, ctx in values]
    return [{**produced, 'axis_keys': produced.get('axis_keys', list(spec.axis))}
            for produced in drive(runs, n_workers=n_workers)]
