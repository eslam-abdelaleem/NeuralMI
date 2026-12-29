# neural_mi/results.py
"""The `Results` object that every public function returns.

Every analysis fills the same fields: ``repeats`` holds one row per repeat,
``dataframe`` one row per configuration (and per value of the axis of its analysis),
``estimate`` the headline when there is exactly one such row, ``settings`` the
full configuration the call ran with, and ``details`` the structured
diagnostics of each configuration.
"""
import math
import os
import warnings
import pickle
import json
from dataclasses import dataclass, field, replace
from typing import Optional, Any, Dict, List, Tuple, Union
import numpy as np
from types import SimpleNamespace

import pandas as pd
import matplotlib.pyplot as plt
from neural_mi.defaults import BASE_PARAMS_SCHEMA, setting
from neural_mi.messages import logger, user_stacklevel
from neural_mi.places import (UNREADABLE, Place, check_value, file_to_write, name_error, near_name,
                              refuse_unwritable, saved_file)
from neural_mi.estimators import trains_network
from neural_mi.training.epochs import band_floor
from neural_mi.units import UNITS, is_information, mi_report_units
from neural_mi.visualize.animate import animate_training
from neural_mi.visualize.figures import (FIGURES, OVERLAY_WORDS, OVERLAYS, cells_without_estimate, finite, fit_errors,
                                         quantity_name, scalar, unreliable_reasons)
from neural_mi.visualize.plot import (closed_on_error, fit_layout, n_values, plot_sweep_bar, plot_sweep_curve,
                                      plot_sweep_heatmap, read_figsize, reported_dimension, value_text)

# The figures over the swept keys that plot(kind=...) takes.
_KIND = {'type': str, 'choices': ('line', 'heatmap', 'bar')}


def _repeats_used(row) -> int:
    """How many of a row's repeats its mean and spread use: all but those that failed (``n_failed_repeats``) and,
    unless every other repeat is one, those that produced nothing (``n_zero_repeats``)."""
    def count(key, default):
        value = row.get(key, default)
        return default if value is None or pd.isna(value) else int(value)
    n_repeats, n_failed_repeats, n_zero_repeats = count('n_repeats', 1), count('n_failed_repeats', 0), count('n_zero_repeats', 0)
    left = n_repeats - n_failed_repeats
    return left - n_zero_repeats if n_zero_repeats < left else left


def _fit_lines(fit: Dict[str, Any], units: str) -> List[str]:
    """The summary lines of one extrapolation fit: its intervals and reliability."""
    lines = []
    if finite(fit.get('estimate_error')):
        lines.append(f"  CI half-width : {fit['estimate_error']:.4f} {units}  [confidence interval on the fitted mean]")
    if finite(fit.get('estimate_prediction_error')):
        lines.append(f"  PI half-width : {fit['estimate_prediction_error']:.4f} {units}  [prediction interval, more conservative]")
    r_squared = fit.get('r_squared')
    if fit.get('is_reliable') is False:
        lines.append("  ⚠  is_reliable = False: the extrapolation is unreliable.")
        reasons = unreliable_reasons(fit)
        if reasons:
            lines.append(f"     Reason(s): {'; '.join(reasons)}")
    elif fit.get('is_reliable') is True:
        lines.append("  ✓  is_reliable = True" + (f", R² = {r_squared:.3f}" if finite(r_squared) else ""))
    return lines


# ---------------------------------------------------------------------------
# The lines that summary() adds, each under the name that the view of a result
# gives (Results.view, SUMMARIES). The figures are in visualize/figures.py.
# ---------------------------------------------------------------------------


def _shown(value, form: str = '.4f', unit: str = '') -> str:
    """A value as summary() writes it, or "(none)" where the result does not have it."""
    return f"{value:{form}}{unit}" if finite(value) else '(none)'


def next_smaller_fitted(reading, fitted) -> Optional[int]:
    """The largest ``embedding_dim`` below the reported dimension of dimensionality() that was fitted, when the grid
    skipped values between the two, or None. ``fitted`` contains every value that the call fitted."""
    if reading is None or not fitted:
        return None
    below = [int(k) for k in fitted if k < reading]
    if not below or max(below) >= math.ceil(reading) - 1:
        return None
    return max(below)


def _summary_dimensionality(result: 'Results', units: str, n_cfg: int) -> List[str]:
    lines = []
    for cid in result.config_ids:
        entry = result.details.get(cid, {})
        reading = entry.get('dimension_at_most')
        spread = entry.get('dimension_at_most_std')
        spread = f" ± {spread:.1f} over splits" if spread is not None and reading is not None else ""
        text = reported_dimension(reading, entry.get('plateau_fraction'))
        lines.append(f"  {text[0].upper()}{text[1:]}{spread}" + (f"  (configuration {cid})" if n_cfg > 1 else ""))
        below = next_smaller_fitted(reading, entry.get('embedding_dims'))
        if below is not None:
            lines.append(f"  The next smaller embedding_dim that was fitted is {below}.")
        lines.append(f"  Participation ratio at embedding_dim={entry.get('reference_dim')}: "
                     f"{_shown(entry.get('participation_ratio_singular'), '.1f')}")
    return lines


def _summary_precision(result: 'Results', units: str, n_cfg: int) -> List[str]:
    """The MI on the clean data, the coding precision and the MI at its threshold, for each configuration. The two
    values of MI are in the units of the result. The precision is a corruption level. A value that the result does
    not have reads "(none)", such as the precision when the MI never fell below the threshold."""
    lines = []
    for cid in result.config_ids:
        entry = result.details.get(cid, {})
        named = f"  (configuration {cid})" if n_cfg > 1 else ""
        for key, label, unit in (('baseline_mi', 'Baseline MI', f" {units}"),
                                 ('coding_precision', 'Coding precision τ', ""),
                                 ('threshold_mi', 'Threshold MI', f" {units}")):
            lines.append(f"  {label:<12}: {_shown(entry.get(key), '.4g', unit)}{named}")
    return lines


def _top_se(result: 'Results', row: Optional[pd.Series] = None) -> float:
    """``Evaluation(band_within_se=...)`` of the call that made ``result``: the value of the configuration ``row`` when the
    grid varies it, else the value that the call recorded in ``settings``, or else its default."""
    if row is not None and 'band_within_se' in row.index:
        return float(row['band_within_se'])
    return setting(result.settings, 'band_within_se')


def _summary_training(result: 'Results', units: str, n_cfg: int) -> List[str]:
    """The best configuration of a sweep by held-out MI, and those within ``band_within_se`` standard errors of it
    (:attr:`Results.best`)."""
    if n_cfg < 2 or result.dataframe is None or 'test_mi_mean' not in result.dataframe.columns:
        return []
    best = result.best
    keys = [k for k in result.settings.get('config_keys') or [] if k in best.columns]
    held = best['test_mi_mean']

    def name(i):
        # Each value read from its own column keeps that column's type.
        return ', '.join(f"{k}={value_text(best[k].iloc[i])}" for k in keys)
    lines = [f"  Best by held-out MI : {name(0)} ({held.iloc[0]:.4f} {units} held out)"]
    if len(best) > 1:
        lines.append(f"  Within Evaluation(band_within_se={_top_se(result, best.iloc[0]):g}) standard errors of it:")
        lines += [f"    {name(i)} ({held.iloc[i]:.4f} {units} held out)" for i in range(1, len(best))]
    return lines


def _summary_matrix(result: 'Results', units: str, n_cfg: int) -> List[str]:
    """The size of the matrix of the pairs and the range of its values, for each configuration. The range covers the
    cells in which the figure of the matrix writes a number
    (:func:`neural_mi.visualize.figures.cells_without_estimate`)."""
    lines = []
    for cid in result.config_ids:
        entry = result.details.get(cid, {})
        matrix = entry.get('estimate_matrix')
        if matrix is None:
            continue
        frame = result.dataframe[result.dataframe['config_id'] == cid] if result.dataframe is not None else None
        written = ~cells_without_estimate(matrix, entry, frame, *result._view_of(cid)['axis'])
        values = matrix[written & np.isfinite(matrix)]
        if len(values):
            table = f"{quantity_name(result._view_of(cid))} matrix"
            lines.append(f"  {table:<12}: {matrix.shape[0]} × {matrix.shape[1]}, range "
                         f"{values.min():.4f} to {values.max():.4f} {units}"
                         + (f"  (configuration {cid})" if n_cfg > 1 else ""))
    return lines


def _term_lines(row: pd.Series, terms, units: str) -> List[str]:
    """The summary lines of the terms ``(key, label)`` of a quantity that the row ``row`` of the dataframe holds."""
    return [f"  {label:<12}: {_shown(row[f'{key}_mean'], unit=f' {units}')}"
            for key, label in terms if f'{key}_mean' in row.index]


def _spread(row: pd.Series, column: str, n_used: int) -> str:
    """The spread over the repeats behind a value of a summary, from the column ``column`` of the row ``row`` of
    ``dataframe``. ``n_used`` of the repeats have a value."""
    n_repeats = int(row.get('n_repeats', 1))
    over = f"{n_used} repeats" if n_used == n_repeats else f"{n_used} of {n_repeats} repeats"
    return f" ± {row[column]:.4f} (spread over {over})" if finite(row.get(column)) else ""


def _reliable_fits(df: pd.DataFrame, column: str = 'n_reliable_repeats') -> List[str]:
    """The summary line about the fits of the rigorous correction that are reliable, over the rows of ``df``. A result
    without the correction has none."""
    return ([f"  Reliable fits : {int(df[column].sum())} of {int(df['n_repeats'].sum())}"] if column in df.columns
            else [])


def _p_values(df: pd.DataFrame) -> List[str]:
    """The summary line about the permutation test of the rows of ``df``: the p-value, or the smallest and the largest
    one of several rows. A result without the test has none."""
    if 'p_value' not in df.columns:
        return []
    p = pd.to_numeric(df['p_value']).dropna()
    text = '(none)' if p.empty else f'{p.min():.3g}' if len(df) == 1 else f'{p.min():.3g} to {p.max():.3g}'
    return [f"  {'p-value' if len(df) == 1 else 'p-values':<12}: {text}"]


def _summary_directions(result: 'Results', units: str, n_cfg: int) -> List[str]:
    """Transfer entropy from the target to the source and the directionality index of a result of one row that
    estimated both directions."""
    df = result.dataframe
    if df is None or len(df) != 1 or 'estimate_reverse_mean' not in df.columns:
        return []
    row = df.iloc[0]
    n_used = int(row['n_repeats']) - int(row.get('n_failed_repeats_reverse', 0))
    lines = [f"  TE(target→source): {_shown(row['estimate_reverse_mean'], unit=f' {units}')}"
             f"{_spread(row, 'estimate_reverse_std', n_used)}"]
    lines += _term_lines(row, result.view.get('reverse_terms') or (), units)
    if finite(row.get('error_amplification_reverse')):
        lines.append(f"  Error amplification : {row['error_amplification_reverse']:.1f}x")
    if finite(row.get('estimate_reverse_error')):
        lines.append(f"  CI half-width : {row['estimate_reverse_error']:.4f} {units}  "
                     f"[confidence interval on the fitted mean]")
    lines += _reliable_fits(df, 'n_reliable_repeats_reverse')
    if 'directionality_index_mean' in df.columns:
        lines.append(f"  Directionality index : {_shown(row['directionality_index_mean'])}"
                     f"  (+1 = source→target, -1 = target→source, 0 = symmetric)")
    return lines


# The summary of each name that a view gives (Results.view['summary']).
SUMMARIES = {
    'training': _summary_training,
    'precision': _summary_precision,
    'matrix': _summary_matrix,
    'dimensionality': _summary_dimensionality,
    'directions': _summary_directions,
}


def estimate_of(dataframe: pd.DataFrame) -> Optional[float]:
    """``Results.estimate`` of a result with this ``dataframe``: the ``estimate_mean`` of its one row, or None where it
    has several rows or that value is NaN."""
    if len(dataframe) != 1:
        return None
    value = float(dataframe['estimate_mean'].iloc[0])
    return None if math.isnan(value) else value


@dataclass
class Results:
    """The outcome of one call of a public function, such as :func:`neural_mi.mi`.

    Attributes
    ----------
    settings : dict
        The full configuration the call ran with, defaults included. Swept
        keys hold their grid; ``config_keys`` and ``axis_keys`` name the
        columns that index ``dataframe``. ``function`` names the public
        function that the call called.
    estimate : float or None
        ``dataframe['estimate_mean']`` when ``dataframe`` has exactly one row,
        otherwise ``None``. In the units set by ``Output(units=...)``.
    dataframe : pandas.DataFrame
        One row per configuration and axis value: ``config_id``, the grid keys,
        the axis keys, ``estimate_mean``, ``estimate_std``, ``n_repeats``, ``n_zero_repeats``,
        ``n_failed_repeats`` and the per-configuration columns of the analysis. ``estimate_std`` is the
        spread of the repeats on the same data and is NaN when
        there was one repeat. It is never an interval on the population value.
    repeats : pandas.DataFrame
        One row per repeat: ``config_id``, the grid and axis keys, the repeat
        index (``repeat_id``), ``estimate`` (the repeat's value of the
        quantity) and its diagnostics.
    details : dict
        ``{config_id: {...}}``: structured diagnostics per configuration.
    view : dict
        How the result draws and summarises itself: the names of its figure,
        its summary and its overlay, its quantity's name, symbol and title, the
        keys and labels of the terms that its summary and the figure of the
        terms show, those of the reverse direction of a transfer entropy,
        the keys of its axis and the flags of its figure. The call writes it, so a
        result loaded from a file draws and summarises itself without the
        modules that computed it. A configuration of a list that estimated
        another quantity keeps its own view in ``details[config_id]['view']``,
        such as the plain MI of ``history_window=0`` in a list of
        ``mi_rate()``.

    Read a single value with :meth:`get`. It finds the value in whichever of
    these holds it, as long as the answer is unambiguous.
    """
    settings: Dict[str, Any] = field(default_factory=dict)
    estimate: Optional[float] = None
    dataframe: Optional[pd.DataFrame] = None
    repeats: Optional[pd.DataFrame] = None
    details: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    view: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Reading values
    # ------------------------------------------------------------------

    def _origin(self) -> str:
        """What the result comes from: the public function of the call, as ``transfer_entropy()``, or else the
        name of its quantity."""
        function = self.settings.get('function')
        if function:
            return f"{function}()"
        return (self.view.get('quantity') or {}).get('name') or 'result'

    def __repr__(self) -> str:
        rep = f"Results({self._origin()}"
        quantity = self.view.get('quantity') or {}
        if quantity.get('symbol'):
            rep += f", symbol='{quantity['symbol']}'"
        if self.estimate is not None:
            rep += f", estimate={self.estimate:.4f}"
        if self.dataframe is not None:
            rep += f", dataframe_rows={len(self.dataframe)}"
        if self.repeats is not None:
            rep += f", repeats={len(self.repeats)}"
        return rep + ")"

    def _is_rigorous(self) -> bool:
        """Whether every value of the result is an extrapolation of the rigorous correction (``view``)."""
        return bool(self.view.get('extrapolates'))

    @property
    def config_ids(self) -> List[int]:
        """The configurations this result holds, in grid order."""
        if self.dataframe is not None and 'config_id' in self.dataframe.columns:
            return [int(c) for c in pd.unique(self.dataframe['config_id'])]
        return sorted(int(k) for k in self.details)

    def get(self, key: str, default: Any = None) -> Any:
        """Read one value without knowing which table holds it.

        Looks in ``dataframe``, then ``details``, then the embeddings kept per
        repeat, then ``repeats``, and returns the value when exactly one row,
        configuration or repeat holds it. Where several do, it raises and names
        the table to read, since picking one of them would be a silent choice.

        Parameters
        ----------
        key : str
            The column or diagnostic to read.
        default : Any, optional
            Returned when no table holds `key`.
        """
        df = self.dataframe
        if df is not None and key in df.columns:
            if len(df) == 1:
                return scalar(df[key].iloc[0])
            raise ValueError(
                f"'{key}' has {len(df)} values, one per row of result.dataframe. "
                f"Read result.dataframe['{key}'] instead."
            )

        holders = [cid for cid, entry in self.details.items() if key in entry]
        if holders:
            if len(holders) == 1:
                return self.details[holders[0]][key]
            raise ValueError(
                f"'{key}' is recorded for {len(holders)} configurations. "
                f"Read result.details[config_id]['{key}'] instead."
            )

        found = [(cid, rid, emb[key])
                 for cid, entry in self.details.items()
                 for rid, emb in (entry.get('embeddings') or {}).items() if key in emb]
        if found:
            if len(found) == 1:
                return found[0][2]
            raise ValueError(
                f"'{key}' is recorded for {len(found)} repeats. Read "
                f"result.details[config_id]['embeddings'][repeat_id]['{key}'] instead."
            )

        runs = self.repeats
        if runs is not None and key in runs.columns:
            if len(runs) == 1:
                return scalar(runs[key].iloc[0])
            raise ValueError(
                f"'{key}' has {len(runs)} values, one per row of result.repeats. Read "
                f"result.repeats['{key}'] instead."
            )
        # A key that no table holds can be a misspelt key, so the call says which key comes near it.
        held = self._all_keys()
        near = near_name(key, held)
        if near and key not in held:
            warnings.warn(f"result.get() finds `{key}` in no table of this result and returns {default!r}. Did you "
                          f"mean `{near}`?", UserWarning, stacklevel=user_stacklevel())
        return default

    def _all_keys(self) -> List[str]:
        """Every key of the tables that :meth:`get` searches, in its order of search."""
        keys = list(self.dataframe.columns) if self.dataframe is not None else []
        for entry in self.details.values():
            keys += list(entry)
            for embedding in (entry.get('embeddings') or {}).values():
                keys += list(embedding)
        keys += list(self.repeats.columns) if self.repeats is not None else []
        return [str(key) for key in dict.fromkeys(keys)]

    def keys(self) -> List[str]:
        """The keys that :meth:`get` reads, grouped by the table that holds them.

        The keys come in the order in which ``get`` searches its tables: the columns of ``dataframe``, the
        diagnostics of ``details``, the values kept with the embeddings of a repeat and the columns of ``repeats``. A
        key appears once, under the first table that holds it, because ``get`` reads it there. A key that several
        rows, configurations or repeats of that table hold is left out, because ``get`` refuses it and names the
        table to read.
        """
        tables = []
        if self.dataframe is not None:
            tables.append([(key, len(self.dataframe)) for key in self.dataframe.columns])
        held: Dict[str, int] = {}
        for entry in self.details.values():
            for key in entry:
                held[key] = held.get(key, 0) + 1
        tables.append(list(held.items()))
        kept: Dict[str, int] = {}
        for entry in self.details.values():
            for embedding in (entry.get('embeddings') or {}).values():
                for key in embedding:
                    kept[key] = kept.get(key, 0) + 1
        tables.append(list(kept.items()))
        if self.repeats is not None:
            tables.append([(key, len(self.repeats)) for key in self.repeats.columns])
        seen, readable = set(), []
        for table in tables:
            for key, count in table:
                if key not in seen:
                    seen.add(key)
                    if count == 1:
                        readable.append(key)
        return readable

    @property
    def best(self) -> pd.DataFrame:
        """The best configuration of a result, and the configurations that its held-out rows cannot tell
        apart from it.

        The first row is the configuration with the highest held-out MI, averaged over its repeats that produced a value
        (``test_mi_mean``). The rows after it are the other configurations whose held-out MI lies within
        ``Evaluation(band_within_se=...)`` standard errors of that value, highest first. The standard error is that of
        the best value on its held-out rows, as for the band at the top of one curve
        (:func:`neural_mi.training.epochs.band_floor`). Each row gives ``config_id``, the swept settings, the
        held-out MI, the estimate (``estimate_mean``) and ``train_minus_held_out``, the estimate minus the held-out MI.
        A row of ``dataframe`` is one configuration, or one configuration and one value of its axis, in every
        analysis. A row of an analysis with an axis also gives its value of the axis, under the keys of the axis
        (``settings['axis_keys']``), such as the two channels of a pair.

        The best value is the highest of several values measured on the same held-out rows, so it is optimistic. Values
        for later analyses come from running the chosen configuration again. No theory chooses among the
        configurations that the held-out rows cannot tell apart. The smallest ``train_minus_held_out`` and the
        smallest network are two reasonable ways to choose among them, and neither has a basis in theory.
        """
        df = self.dataframe
        if df is None or 'test_mi_mean' not in df.columns or not df['test_mi_mean'].notna().any():
            raise ValueError(f"best ranks the configurations by their held-out MI. {self._no_held_out_mi()}")
        df = df[df['test_mi_mean'].notna()]
        top = df.loc[df['test_mi_mean'].idxmax()]
        # The held-out rows of the best value are those of its repeats: the repeats of its configuration and, in an
        # analysis with an axis, of its value of the axis.
        runs = self.repeats[self.repeats['config_id'] == top['config_id']]
        for key in self.settings.get('axis_keys') or []:
            if key in runs.columns and key in df.columns:
                runs = runs[runs[key] == top[key]]
        rows = runs['test_eval_rows'].dropna()
        # The band is formed in nats, in which the MI was measured. The best value is then never below the band.
        scale = mi_report_units(self.settings)[0]
        floor = band_floor(top['test_mi_mean'] / scale, int(rows.mean()) if len(rows) else None, _top_se(self, top))
        # The columns that say which row of dataframe a row is, in the order of dataframe (analysis.assemble).
        keys = [k for k in self.settings.get('config_keys') or [] if k in df.columns]
        keys += [k for k in self.settings.get('axis_keys') or [] if k in df.columns and k not in keys]
        near = df[df['test_mi_mean'] / scale >= floor].sort_values('test_mi_mean', ascending=False, kind='stable')
        near = near.assign(train_minus_held_out=near['estimate_mean'] - near['test_mi_mean'])
        return near[['config_id', *keys, 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']].reset_index(drop=True)

    def _estimator_without_network(self, config_id: int) -> Optional[str]:
        """The estimator of the configuration ``config_id`` when it trains no network, or else None."""
        name = self.settings.get('estimator')
        if self.dataframe is not None and 'estimator' in self.dataframe.columns:
            name = self.dataframe.loc[self.dataframe['config_id'] == config_id, 'estimator'].iloc[0]
        return name if isinstance(name, str) and not trains_network(name) else None

    def _no_held_out_mi(self) -> str:
        """Why ``dataframe`` has no held-out MI for :attr:`best` to rank, in the sentences of its refusal."""
        names = self.settings.get('estimator')
        names = names if isinstance(names, (list, tuple)) else [names]
        reasons = []
        if not any(trains_network(name) for name in names):
            reasons.append("An estimator without a network holds out no rows.")
        if self._is_rigorous():
            reasons.append("The gamma ladder reports a fit.")
        if self.view.get('summary') == 'precision':
            reasons.append("coding_precision() measures how the MI of a trained network falls as its inputs are "
                           "corrupted. It records no held-out MI.")
        if reasons:
            return ' '.join(["This result has none.", *reasons])
        # The trainings of the terms of a difference quantity name their term.
        tables = [entry.get('trainings') for entry in self.details.values() if isinstance(entry, dict)]
        if any('term' in table and 'test_mi' in table and table['test_mi'].notna().any()
               for table in tables if table is not None):
            return ("A difference quantity has a held-out MI for each of its terms and none of its own. Compare the "
                    "sum of the held-out values of its terms in details[config_id]['trainings'], one row per term.")
        return "This result has none. No network of this result gave a held-out MI."

    def _stem(self) -> str:
        """The name of a file of the result: the public function of the call, or else the name of its quantity."""
        return self.settings.get('function') or (self.view.get('quantity') or {}).get('name') or 'result'

    def _view_of(self, config_id: int) -> Dict[str, Any]:
        """The view of one configuration: the view in its details, where the configuration estimated another quantity
        than the result as a whole (assemble.merge_results), or else the view of the result."""
        return (self.details.get(config_id) or {}).get('view') or self.view

    def _one_config(self, config_id: Optional[int], what: str) -> int:
        ids = self.config_ids or [0]
        if config_id is not None:
            if config_id not in ids:
                raise ValueError(f"config_id={config_id} is not in this result. It holds {ids}.")
            return config_id
        if len(ids) == 1:
            return ids[0]
        raise ValueError(
            f"{what} needs one configuration and this result holds {len(ids)}. "
            f"Pass config_id=... (one of {ids})."
        )

    def _one_network(self, config_id: Optional[int] = None, repeat_id: Any = None,
                     what: str = "This figure", takes: tuple = (), **axis: Any) -> Dict[str, Any]:
        """Everything recorded about one network, flattened into one dict.

        Merges that network's row of ``repeats``, its configuration's ``details``
        and its embeddings. ``repeat_id`` and, in an analysis whose axis runs over
        separate networks, the axis values that ``view`` names pick the
        network. A call that matches more than one network is refused with the
        keys to pass. ``what`` is the method that asks, as ``animate()``. ``takes`` are its other arguments.
        A keyword that is neither is refused with the message of a name that a place does not have
        (:func:`neural_mi.places.name_error`).
        """
        cid = self._one_config(config_id, what)
        network_axes = tuple(self.view.get('axis') or ()) if self.view.get('axis_is_networks') else ()
        unknown = sorted(set(axis) - set(network_axes))
        if unknown:
            listed_by = "result.view['axis'] names the keys that pick a network of this result."
            if what.endswith('()'):
                listed_by = f"help(nmi.Results.{what[:-2]}) lists the arguments of {what}. {listed_by}"
            raise name_error(Place(f"{what} takes no `{{name}}`.", (*takes, *network_axes, 'config_id', 'repeat_id'),
                                   listed_by), unknown[0])
        record: Dict[str, Any] = {}
        entry = self.details.get(cid, {})
        record.update({k: v for k, v in entry.items() if k not in ('embeddings', 'trainings')})
        runs = self.repeats
        key = repeat_id
        if runs is not None and not runs.empty:
            rows = runs[runs['config_id'] == cid] if 'config_id' in runs.columns else runs
            picked = {k: v for k, v in dict(axis, repeat_id=repeat_id).items() if v is not None}
            for k, v in picked.items():
                if k in rows.columns:
                    rows = rows[rows[k] == v]
            if rows.empty:
                raise ValueError(
                    f"No network of configuration {cid} has "
                    f"{', '.join(f'{k}={v!r}' for k, v in picked.items())}."
                )
            names = [k for k in network_axes + ('repeat_id',) if k in rows.columns]
            if names and len(rows[names].drop_duplicates()) > 1:
                open_keys = [k for k in names if rows[k].nunique() > 1]
                values = '; '.join(f"{k} in {sorted(scalar(v) for v in rows[k].unique())}"
                                   for k in open_keys)
                raise ValueError(
                    f"{what} shows one network and {len(rows[names].drop_duplicates())} of "
                    f"configuration {cid} match. Pass "
                    f"{', '.join(f'{k}=...' for k in open_keys)} ({values})."
                )
            row = rows.iloc[0]
            record.update({k: scalar(row[k]) for k in rows.columns})
            rid = scalar(row['repeat_id']) if 'repeat_id' in rows.columns else repeat_id
            # An analysis with an axis keeps embeddings per axis value and repeat.
            axis_keys = [k for k in (self.settings.get('axis_keys') or []) if k in rows.columns]
            key = (*(scalar(row[k]) for k in axis_keys), rid) if axis_keys else rid
        record.update((entry.get('embeddings') or {}).get(key) or {})
        return record

    # ------------------------------------------------------------------
    # Printing
    # ------------------------------------------------------------------

    def summary(self) -> None:
        """Print a readable summary of the result to stdout."""
        sep = "─" * 56
        units = setting(self.settings, 'units')
        df = self.dataframe
        print(sep)
        # A result of the rigorous correction or of a permutation test says so beside the function of its call.
        steps = [self._is_rigorous() and "rigorous=True",
                 df is not None and 'p_value' in df.columns and "permutation=True"]
        print(', '.join([f"  NeuralMI Results  |  {self._origin()}", *filter(None, steps)]))
        print(sep)
        n_cfg = len(self.config_ids)
        n_rows = 0 if df is None else len(df)
        if n_rows == 1:
            row = df.iloc[0]
            spread = _spread(row, 'estimate_std', _repeats_used(row))
            label = (self.view.get('quantity') or {}).get('symbol') or 'MI estimate'
            print(f"  {label:<12}: {self.estimate:.4f} {units}{spread}"
                  if self.estimate is not None else f"  {label:<12}: (none)")
            for line in _term_lines(row, self.view.get('terms') or (), units):
                print(line)
            if 'error_amplification' in df.columns and not pd.isna(row['error_amplification']):
                print(f"  Error amplification : {row['error_amplification']:.1f}x")
            if self._is_rigorous() and self.repeats is not None and len(self.repeats) == 1:
                fit = {k: scalar(v) for k, v in self.repeats.iloc[0].items()}
                for line in _fit_lines(fit, units):
                    print(line)
            else:
                for line in _reliable_fits(df):
                    print(line)
        else:
            print(f"  {n_rows} rows over {n_cfg} configuration(s); see result.dataframe")
            for line in _reliable_fits(df):
                print(line)
        for line in _p_values(df) if n_rows else ():
            print(line)
        summary = SUMMARIES.get(self.view.get('summary'))
        for line in (summary(self, units, n_cfg) if summary is not None else ()):
            print(line)
        if df is not None:
            print(f"  dataframe   : {df.shape[0]} rows × {df.shape[1]} cols")
        if self.repeats is not None:
            print(f"  repeats     : {len(self.repeats)} rows")
        print(sep)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def _grouped_keys(self) -> List[str]:
        keys = list(self.settings.get('config_keys') or [])
        return [k for k in keys if self.dataframe is not None and k in self.dataframe.columns]

    def _swept_keys(self) -> List[str]:
        """The keys of the grid that a figure over this result shows. They are the keys with several values, or the
        first key when each key has one value. A curve has one axis, so it draws a result with exactly one such
        key."""
        keys = self._grouped_keys()
        return [key for key in keys if n_values(self.dataframe[key]) > 1] or keys[:1]

    def plot(self, ax: Optional[plt.Axes] = None, config_id: Optional[int] = None, **kwargs) -> plt.Axes:
        """Draw the result.

        A result over several configurations is drawn against the swept
        settings: a line for one setting, a heatmap for two, bars for more
        (override with ``kind='line'|'heatmap'|'bar'``). A line needs exactly
        one setting with several values. A heatmap needs exactly two settings
        and one row for each pair of their values. Bars draw every row.

        A single configuration gets the figure of its analysis: the training
        curve for estimate (one bar with the estimate when no network was
        trained, as with ``nmi.Estimator('ksg')``),
        the extrapolation for rigorous, one bar for each estimated direction
        for transfer entropy, the terms beside the difference for the other
        difference quantities, the MI against tau for precision, the matrix for
        pairwise and the curve over embedding dimensions for dimensionality.
        ``config_id`` picks one configuration out of several for those
        per-configuration figures. A configuration is drawn as what it
        estimated. ``history_window=0`` in a list of ``mi_rate()`` estimates
        plain MI, so its figure is the training curve.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw into; a new figure is created when omitted.
        config_id : int, optional
            The configuration to draw with the figure of its analysis.
        **kwargs
            ``show``, ``units``, ``title``, ``figsize``, ``kind``, and anything
            the underlying plot function accepts. ``units`` is the unit of the
            figure, ``'bits'`` or ``'nats'``. Every value of information that
            the figure draws or writes is converted to it. The result itself
            does not change. A call without ``units`` draws the units of the
            result. A transfer entropy estimated both ways takes
            ``direction_band`` (0.1 by default): its title names the direction
            that dominates when the directionality index lies more than this
            from zero. ``figsize`` is the size of a new figure, so a call with
            ``ax`` does not read it. ``kind`` chooses the figure over the swept
            settings, so the figure of one configuration does not read it.
            ``direction_band`` belongs to the title that the figure of the two
            directions writes, so no other figure reads it. A call with
            ``title=`` replaces that title and does not read the band. The call
            warns about a keyword that its figure does not read. The matrix of
            the pairs and the figures over the swept settings give every other
            keyword to matplotlib. Every other figure stops at a keyword that it
            does not read.
        """
        show = kwargs.pop('show', True)
        units = self._units_of_a_figure(kwargs, 'plot()')
        self._refuse_misspelt(kwargs, ['config_id', 'ax', 'show', 'units'], 'plot()')
        figsize = read_figsize(ax, kwargs, 'plot()')
        if not any(self._view_of(cid).get('figure') in FIGURES for cid in self.config_ids):
            raise ValueError("This result has no figure to draw, because its view names none. A result that a function "
                             "of the library returns names its figure in result.view['figure'].")
        n_cfg = len(self.config_ids)
        grouped = self._grouped_keys()
        figure = self.view.get('figure')
        # A grid of configurations is a curve over the swept keys, except for a figure that is drawn per
        # configuration.
        draw_grouped = (config_id is None and grouped and figure is not None
                        and not self.view.get('draws_per_config')
                        and n_cfg > 1)

        own_figure = bool(self.view.get('own_figure')) and not draw_grouped
        made = ax is None
        with closed_on_error():
            if made and not own_figure:
                _, ax = plt.subplots(1, 1, figsize=figsize or (10, 6))
            elif figsize is not None:
                # A figure that makes its own axes takes the size.
                kwargs['figsize'] = figsize
            ax, shown = self._in_units(units)._draw(ax, config_id, grouped if draw_grouped else [], units, show, kwargs)
            if made and not shown:
                fit_layout(ax.figure)
        if show and not shown:
            plt.show()
        return ax

    @staticmethod
    def _refuse_misspelt(kwargs: Dict[str, Any], arguments: List[str], call: str) -> None:
        """Stop at a keyword of ``call`` that is near one of its ``arguments``. Such a keyword is a misspelt argument.
        Every other keyword goes to the figure."""
        for keyword in kwargs:
            near = near_name(keyword, arguments)
            if near:
                raise TypeError(f"{call} takes no `{keyword}`. Did you mean `{near}`?")

    def _units_of_a_figure(self, kwargs: Dict[str, Any], call: str) -> str:
        """Take ``units`` out of ``kwargs``, the keywords of ``call``. A call that leaves it unset draws the units of
        this result."""
        units = kwargs.pop('units', None)
        if units is None:
            return setting(self.settings, 'units')
        check_value(call.replace('()', '(units=...)'), BASE_PARAMS_SCHEMA['units'], units, UNITS)
        return units

    def _in_units(self, units: str) -> 'Results':
        """This result with every value of information in ``units``, for a figure. It is the result itself where these
        are its units, and a copy otherwise. ``neural_mi/units.py`` names the fields that the copy converts."""
        factor = mi_report_units(units=units)[0] / mi_report_units(self.settings)[0]
        if factor == 1:
            return self

        def scaled(value):
            if isinstance(value, dict):
                return {key: scaled(entry) for key, entry in value.items()}
            if isinstance(value, (list, tuple)):
                return [scaled(entry) for entry in value]
            return None if value is None else value * factor

        def converted(value):
            if isinstance(value, dict):
                return {key: scaled(entry) if isinstance(key, str) and is_information(key) else converted(entry)
                        for key, entry in value.items()}
            if isinstance(value, pd.DataFrame):
                return value.assign(**{name: value[name].map(scaled) for name in value if is_information(name)})
            return value

        return replace(self, settings={**self.settings, 'units': units}, estimate=scaled(self.estimate),
                       dataframe=converted(self.dataframe), repeats=converted(self.repeats),
                       details=converted(self.details))

    def _draw(self, ax: Optional[plt.Axes], config_id: Optional[int], grouped: List[str], units: str, show: bool,
              kwargs: Dict[str, Any]) -> Tuple[plt.Axes, bool]:
        """Draw the figure of :meth:`plot` into ``ax``: the MI over the keys ``grouped`` of the grid, or the figure of
        one configuration when ``grouped`` is empty. ``kwargs`` are the keywords of the call that its figure reads.
        Returns the axes and whether the figure was shown already."""
        if grouped:
            # The figure of one transfer configuration reads direction_band. A curve over configurations does not.
            self._warn_unread(kwargs, 'direction_band', "the figure over the swept settings")
            kind = kwargs.pop('kind', None)
            title = kwargs.pop('title', None)
            # A setting with one value is fixed, as a lag that the call gives as a number.
            swept = self._swept_keys()
            if kind is None:
                kind = {1: 'line', 2: 'heatmap'}.get(len(swept), 'bar')
            check_value("plot(kind=...)", _KIND, kind)
            name = quantity_name(self.view)
            # With the rigorous correction the error bars are the half-widths of the fits.
            errors = {'std_col': 'estimate_error'} if fit_errors(self, self.dataframe) else {}
            if kind == 'line':
                if len(swept) != 1:
                    others = "kind='heatmap' or kind='bar'" if len(swept) == 2 else "kind='bar'"
                    raise ValueError(f"kind='line' needs exactly 1 swept setting with several values, found "
                                     f"{len(swept)}: {swept}. Use {others}.")
                plot_sweep_curve(self.dataframe, setting_col=swept[0], units=units,
                                 ax=ax, show=False, _quantity=name, **errors, **kwargs)
            elif kind == 'heatmap':
                # A call for a heatmap over two keys gets it also when one of them has one value.
                pair = swept if len(grouped) != 2 else grouped
                if len(pair) != 2:
                    raise ValueError(
                        f"kind='heatmap' needs exactly 2 swept settings, found {len(pair)}: "
                        f"{pair}. Use kind='bar' for 3 or more."
                    )
                plot_sweep_heatmap(self.dataframe, setting_x=pair[0], setting_y=pair[1],
                                   units=units, ax=ax, show=False, _quantity=name, **kwargs)
            else:
                plot_sweep_bar(self.dataframe, setting_cols=swept, units=units,
                               ax=ax, show=False, _quantity=name, **errors, **kwargs)
            # The figure names its swept settings in its title unless the call gives one.
            if title is not None:
                ax.set_title(title)
            return ax, False

        # The figure of one configuration is the figure of the quantity that the configuration estimated.
        cid = self._one_config(config_id, "Results.plot()")
        view = self._view_of(cid)
        self._warn_unread(kwargs, 'kind', "the figure of one configuration")
        row = self.dataframe[self.dataframe['config_id'] == cid] if self.dataframe is not None else None
        # The band chooses the words of the title of the two directions, about the directionality index.
        if view.get('figure') != 'directions' or 'directionality_index_mean' not in row.columns:
            self._warn_unread(kwargs, 'direction_band', "this figure")
        elif 'title' in kwargs:
            self._warn_unread(kwargs, 'direction_band', "a figure with title=")
        runs = self.repeats[self.repeats['config_id'] == cid] if self.repeats is not None else None
        panel = SimpleNamespace(cid=cid, view=view, row=row, repeats=runs, entry=self.details.get(cid, {}),
                                units=units, show=show, kwargs=kwargs)
        return FIGURES[view.get('figure')](self, ax, panel)

    @staticmethod
    def _warn_unread(kwargs: Dict[str, Any], keyword: str, figure: str) -> None:
        """Take ``keyword`` out of ``kwargs`` and warn that ``figure`` does not read it. plot() names the keyword
        among its own, and only some of its figures read it."""
        if keyword in kwargs:
            value = kwargs.pop(keyword)
            reader = ("It chooses the figure of a result of several configurations over its swept settings."
                      if keyword == 'kind' else
                      "It chooses the words of the title that the figure of a transfer entropy estimated in both "
                      "directions writes.")
            warnings.warn(f"plot() does not read {keyword}={value!r} for {figure}. {reader}",
                          UserWarning, stacklevel=user_stacklevel())

    @staticmethod
    def compare(results_list: List['Results'], labels: Optional[List[str]] = None,
                ax: Optional[plt.Axes] = None, **kwargs) -> plt.Axes:
        """Overlay several results of the same analysis on one axis.

        Results of an estimate overlay their training curves. Results over the
        same setting, such as grids of one setting or lists of lags, overlay
        their curves. Rigorous results overlay their extrapolations. Every result must
        hold one configuration for the curve and extrapolation overlays.

        Parameters
        ----------
        results_list : list of Results
            Two or more results of the same analysis.
        labels : list of str, optional
            Legend labels, ``'Result 0'``, ``'Result 1'``, ... by default.
        ax : matplotlib.axes.Axes, optional
            Axes to draw into.
        **kwargs
            ``show``, ``figsize``, ``units`` and plot keyword arguments.
            ``units`` is the unit of the figure, as in :meth:`plot`. Every
            result is drawn in this unit. A call without ``units`` takes the
            units of the first result. ``figsize`` is the size of a new
            figure, so a call with ``ax`` does not read it and warns. The
            overlay of curves over a swept setting gives its other keywords to
            matplotlib. The overlays of training curves and of extrapolations
            stop at a keyword that they do not read. The overlay of
            extrapolations reads ``title``.
        """
        if not results_list:
            raise ValueError("results_list is empty.")
        if len(results_list) < 2:
            raise ValueError("results_list must contain at least two Results objects to compare.")
        # A result whose view names no overlay draws one curve over its one swept key.
        overlays = [r.view.get('overlay') or 'curves' for r in results_list]
        if len(set(overlays)) > 1:
            drawn = ' '.join(f"Result {i} draws {OVERLAY_WORDS[overlay]}." for i, overlay in enumerate(overlays))
            raise ValueError(f"compare() overlays results that draw the same figure. {drawn}")
        if labels is None:
            labels = [f"Result {i}" for i in range(len(results_list))]
        if len(labels) != len(results_list):
            raise ValueError(
                f"labels length ({len(labels)}) must match results_list length ({len(results_list)})."
            )

        show = kwargs.pop('show', True)
        units = results_list[0]._units_of_a_figure(kwargs, 'compare()')
        Results._refuse_misspelt(kwargs, ['labels', 'ax', 'show', 'units'], 'compare()')
        figsize, made = read_figsize(ax, kwargs, 'compare()'), ax is None
        with closed_on_error():
            if made:
                _, ax = plt.subplots(1, 1, figsize=figsize or (10, 6))
            OVERLAYS[overlays[0]]([r._in_units(units) for r in results_list], labels, ax, units, kwargs)
            if made:
                fit_layout(ax.figure)
        if show:
            plt.show()
        return ax

    def animate(self, config_id: Optional[int] = None, repeat_id: Any = None, **kwargs):
        """Animate one network's training history as a GIF or MP4.

        A thin wrapper around :func:`neural_mi.visualize.animate_training`.
        ``config_id``, ``repeat_id`` and the values of the axis, under the names
        that ``view['axis']`` gives, pick the network when the result holds more
        than one. These are the two channels of a pair, or ``channel_split_id``
        and ``embedding_dim`` of :func:`neural_mi.dimensionality`. Every other
        keyword argument is forwarded unchanged.
        """
        return animate_training(self, config_id=config_id, repeat_id=repeat_id, **kwargs)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _free_path(self, method: str, path: Optional[str], extension: str) -> str:
        """The absolute path of the file that ``method`` writes for ``path`` (:func:`neural_mi.places.file_to_write`).
        Its folder exists after the call. The name of an existing file gets a number at its end."""
        place, path = f"Results.{method}(path=...)", os.getcwd() if path is None else path
        file = os.path.abspath(file_to_write(place, path, self._stem(), extension))
        refuse_unwritable(place, path, os.path.dirname(file))
        os.makedirs(os.path.dirname(file), exist_ok=True)
        (root, suffix), number = os.path.splitext(file), 0
        while os.path.exists(file):
            number += 1
            file = f"{root}_{number}{suffix}"
        return file

    def save(self, path: Optional[str] = None) -> str:
        """Pickle this result and return the absolute path written.

        With no `path`, or a directory, the file is named
        ``neuralmi_{function}_{YYYYMMDD_HHMMSS}.pkl`` after the function of the
        call. A path that ends in a separator is a directory. The directory of
        the file is created when it does not exist. A file name without an
        extension gets ``.pkl``. A numeric suffix is appended to avoid
        overwriting an existing file.
        """
        filepath = self._free_path('save', path, '.pkl')
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        logger.info(f"Results saved to {filepath}")
        return filepath

    @classmethod
    def load(cls, path: Union[str, os.PathLike]) -> 'Results':
        """Load a result written by :meth:`save`. A file that pickle cannot read raises ``ValueError``."""
        path = saved_file("Results.load(path=...)", path, "Results.save")
        with open(path, 'rb') as f:
            # A file that save() writes starts with the byte pickle.PROTO. pickle can raise any error on another file,
            # such as ModuleNotFoundError on a table of text.
            saved = f.peek(1)[:1] == pickle.PROTO
            try:
                obj = pickle.load(f)
            except Exception as error:
                if saved and not isinstance(error, UNREADABLE):
                    raise
                raise ValueError(f"'{path}' is not a result saved by `Results.save`. pickle cannot read it.") from error
        if not isinstance(obj, cls):
            raise TypeError(f"'{path}' is not a result saved by `Results.save`. It contains an object of the type "
                            f"{type(obj).__name__!r}.")
        return obj

    def to_dict(self) -> dict:
        """A JSON-ready dict: arrays as nested lists, tables as lists of records.

        JSON has no value for NaN or for an infinity, so a number that is not finite becomes ``None``. One of them is
        ``estimate_std`` of a result with one repeat.
        """
        def number(value):
            return None if isinstance(value, float) and not math.isfinite(value) else value

        def cvt(obj):
            if obj is None or isinstance(obj, (bool, int, float, str)):
                return number(obj)
            if isinstance(obj, np.generic):
                return number(obj.item())
            if isinstance(obj, dict):
                return {str(k): cvt(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [cvt(v) for v in obj]
            if isinstance(obj, pd.DataFrame):
                return [{str(k): cvt(v) for k, v in rec.items()} for rec in obj.to_dict(orient='records')]
            if hasattr(obj, 'tolist'):
                # The numbers of an array go through the conversion of a list.
                return cvt(obj.tolist())
            return f"<{type(obj).__name__}>"

        return {
            'estimate': cvt(self.estimate),
            'settings': cvt(self.settings or {}),
            'dataframe': cvt(self.dataframe) if self.dataframe is not None else None,
            'repeats': cvt(self.repeats) if self.repeats is not None else None,
            'details': cvt(self.details or {}),
            'view': cvt(self.view or {}),
        }

    def to_json(self, path: Optional[str] = None) -> str:
        """Write :meth:`to_dict` as JSON and return the absolute path written.

        Arrays are written in full as nested lists. `path` is read as in
        :meth:`save`, with the extension ``.json``. For an exact round trip use
        :meth:`save` and :meth:`load`.
        """
        payload = self.to_dict()
        filepath = self._free_path('to_json', path, '.json')
        with open(filepath, 'w') as f:
            json.dump(payload, f, indent=2)
        logger.info(f"Results exported to {filepath}")
        return filepath
