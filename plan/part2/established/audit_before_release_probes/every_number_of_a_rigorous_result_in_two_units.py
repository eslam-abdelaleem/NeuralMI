"""Every number of the tables of a rigorous result, in bits and in nats (entry R132 of
plan/part2/7_audit_before_release.md, step F-74).

Seven calls with the rigorous correction run once with Output(units='bits') and once with Output(units='nats'): mi(),
conditional_mi(), transfer_entropy() in one direction and in both, a list of pairs, a list of lags and mi() with a
network. The script reads every column of ``repeats`` and of ``dataframe`` and says how the value in bits relates to
the value in nats. A value "in the units" is the value in nats divided by ln 2. A value that is "the same" has no unit
of information. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/every_number_of_a_rigorous_result_in_two_units.py

``record FILE`` writes every value to a file. ``compare FILE FILE`` counts the values that differ between two such
files, so that the code before a step and the code after it can be compared.

OUTPUT_BEFORE (commit a1f9de4, before step F-74)

726 values of 7 calls in two units. The columns whose values are numbers, by how the value in bits relates to the value in nats:
  0 in both: channel_x (2), channel_y (2), config_id (16), estimate (1), estimate_mean (1), lag (2), n_failed_repeats (8), n_failed_repeats_reverse (1), n_reliable_repeats (9), n_unresolved_chunks (8), n_zero_chunks (9), n_zero_repeats (9), repeat_id (9)
  in the units: estimate (7), estimate_error (16), estimate_mean (7), estimate_prediction_error (8), estimate_raw (8), estimate_raw_mean (8), estimate_reverse (1), estimate_reverse_error (2), estimate_reverse_mean (1), estimate_reverse_raw (1), slope (8)
  the same: channel_x (2), channel_y (2), config_id (2), curvature_coefficient (8), curvature_se (8), curvature_slope (8), curvature_t (8), directionality_index (1), directionality_index_mean (1), lag (2), leverage (8), max_residual (8), n_failed_repeats (1), n_repeats (9), n_tasks (9), n_unresolved_chunks (1), n_windows_built (2), n_windows_retained (2), r_squared (8), retained_window_fraction (9)

OUTPUT_AFTER (step F-74)

726 values of 7 calls in two units. The columns whose values are numbers, by how the value in bits relates to the value in nats:
  0 in both: channel_x (2), channel_y (2), config_id (16), estimate (1), estimate_mean (1), lag (2), n_failed_repeats (8), n_failed_repeats_reverse (1), n_reliable_repeats (9), n_unresolved_chunks (8), n_zero_chunks (9), n_zero_repeats (9), repeat_id (9)
  in the units: curvature_coefficient (8), curvature_se (8), curvature_slope (8), estimate (7), estimate_error (16), estimate_mean (7), estimate_prediction_error (8), estimate_raw (8), estimate_raw_mean (8), estimate_reverse (1), estimate_reverse_error (2), estimate_reverse_mean (1), estimate_reverse_raw (1), slope (8)
  the same: channel_x (2), channel_y (2), config_id (2), curvature_t (8), directionality_index (1), directionality_index_mean (1), lag (2), leverage (8), max_residual (8), n_failed_repeats (1), n_repeats (9), n_tasks (9), n_unresolved_chunks (1), n_windows_built (2), n_windows_retained (2), r_squared (8), retained_window_fraction (9)

COMPARISON of the record of the commit a1f9de4 with the record after the step F-74

726 values in the first record, 726 in the second | 24 differ
  8 values of curvature_coefficient in bits
  8 values of curvature_se in bits
  8 values of curvature_slope in bits
  the second value over the first: [1.442695] | 1 / ln 2 is 1.442695
"""
import collections
import json
import math
import sys
import warnings

import numpy as np

import neural_mi as nmi

nmi.set_verbosity('critical')
rng = np.random.default_rng(0)
N = 600
x = rng.normal(size=(N, 3))
x[:, 1] += x[:, 0]
x[:, 2] += 0.5 * x[:, 0]
y = x + rng.normal(size=(N, 3))
w = x[:, :1] + rng.normal(size=(N, 1))
KSG = dict(estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)
LADDER = nmi.Rigorous(n_chunks=[1, 2, 3, 4])
NETWORK = dict(training=nmi.Training(max_epochs=6, batch_size=64), model=nmi.Model(hidden_dim=8, n_layers=1, embedding_dim=2),
               seed=0, n_workers=1, show_progress=False)
CALLS = {
    'mi': lambda units: nmi.mi(x, y, rigorous=LADDER, output=nmi.Output(units=units), **KSG),
    'conditional_mi': lambda units: nmi.conditional_mi(x, y, given=w, rigorous=LADDER, output=nmi.Output(units=units), **KSG),
    'transfer_entropy': lambda units: nmi.transfer_entropy(source=x, target=y, history_window=1, rigorous=LADDER,
                                                           output=nmi.Output(units=units), **KSG),
    'transfer_entropy in both directions': lambda units: nmi.transfer_entropy(
        source=x, target=y, history_window=1, both_directions=True, rigorous=LADDER, output=nmi.Output(units=units), **KSG),
    'a list of pairs': lambda units: nmi.mi(x, y, pairwise=[(0, 0), (1, 1)], rigorous=LADDER, output=nmi.Output(units=units), **KSG),
    'a list of lags': lambda units: nmi.mi(x, y, lag=[0, 1], window_size=1, rigorous=LADDER, output=nmi.Output(units=units), **KSG),
    'mi with a network': lambda units: nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), output=nmi.Output(units=units),
                                              **NETWORK),
}


def values():
    """Every value of ``repeats``, of ``dataframe`` and ``estimate`` of the seven calls in the two units, as text."""
    out = {}
    for name, call in CALLS.items():
        for units in ('bits', 'nats'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                result = call(units)
            for table in ('repeats', 'dataframe'):
                frame = getattr(result, table)
                for i in range(len(frame)):
                    for column in frame.columns:
                        value = frame[column].iloc[i]
                        out[f'{name} | {units} | {table}[{i}] | {column}'] = repr(value.tolist() if hasattr(value, 'tolist') else value)
            out[f'{name} | {units} | estimate'] = repr(result.estimate)
    return out


def relation(in_bits: str, in_nats: str):
    """How a value in bits relates to the value of the same call in nats, or None for a value that is no number."""
    if in_bits in ('True', 'False'):
        return None
    try:
        bits, nats = float(in_bits), float(in_nats)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(bits) and math.isfinite(nats)):
        return None
    if bits == nats == 0:
        return '0 in both'
    if math.isclose(bits, nats / math.log(2), rel_tol=1e-6):
        return 'in the units'
    return 'the same' if math.isclose(bits, nats, rel_tol=1e-9) else f'another ratio ({bits / nats:.4f})'


def report(found):
    kinds = collections.defaultdict(collections.Counter)
    for key, value in found.items():
        parts = key.split(' | ')
        if len(parts) != 4 or parts[1] != 'bits':
            continue
        kind = relation(value, found[' | '.join([parts[0], 'nats', parts[2], parts[3]])])
        if kind is not None:
            kinds[kind][parts[3]] += 1
    print(f"{len(found)} values of {len(CALLS)} calls in two units. The columns whose values are numbers, by how the value "
          "in bits relates to the value in nats:")
    for kind in sorted(kinds):
        print(f"  {kind}: " + ', '.join(f"{column} ({n})" for column, n in sorted(kinds[kind].items())))


def compare(first, second):
    differ = collections.Counter()
    ratios = set()
    for key in sorted(set(first) | set(second)):
        if first.get(key) != second.get(key):
            parts = key.split(' | ')
            differ[(parts[1], parts[-1])] += 1
            try:
                ratios.add(round(float(second[key]) / float(first[key]), 6))
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                ratios.add('no ratio')
    print(f"{len(first)} values in the first record, {len(second)} in the second | {sum(differ.values())} differ")
    for (units, column), n in sorted(differ.items()):
        print(f"  {n} values of {column} in {units}")
    if ratios:
        print(f"  the second value over the first: {sorted(ratios, key=str)} | 1 / ln 2 is {1 / math.log(2):.6f}")


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'record':
        with open(sys.argv[2], 'w') as f:
            json.dump(values(), f, indent=0, sort_keys=True)
    elif len(sys.argv) == 4 and sys.argv[1] == 'compare':
        compare(json.load(open(sys.argv[2])), json.load(open(sys.argv[3])))
    else:
        report(values())
