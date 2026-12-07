"""Where each setting of `nmi.Processing` is written when the description travels with the signal.

Run it with `python plan/part2/established/signal_settings.py`. It trains nothing.

The script is behind `plan/part2/signals.md`. On 7 Dec 2026 the owner took the shape in which a
signal carries its own description, as in `nmi.Spikes(spike_times, bin_size=0.01)`. The script reads
the record of the settings (`names_readings.jsonl`, through `call_forms.py`) and the schema of the
library (`neural_mi/defaults.py`). It prints one row for each setting that a call of today writes
in `nmi.Processing`, with the place where shape C writes it. It stops when a setting of the schema
has no row, so the list is complete.

The class names `nmi.Continuous`, `nmi.Spikes` and `nmi.Categorical` are working names.

The output of the run of 7 Dec 2026, at commit fd39886:

33 settings of today and where shape C writes them.
| Today | After the renaming | Where shape C writes it |
|---|---|---|
| `Processing(x=...)` | `processor_x` | the class of the signal: `nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical` |
| `Processing(x_params=...)` | `processor_params_x` | the arguments of that class. The three settings of the grid are arguments of the function |
| `Processing(y=...)` | `processor_y` | the class of the signal: `nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical` |
| `Processing(y_params=...)` | `processor_params_y` | the arguments of that class. The three settings of the grid are arguments of the function |
| `Processing(w=...)` | `processor_w` | the class of the signal: `nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical` |
| `Processing(w_params=...)` | `processor_params_w` | the arguments of that class. The three settings of the grid are arguments of the function |
| `Processing(x_time=...)` | `timestamps_x` | `timestamps` of `nmi.Continuous` and of `nmi.Categorical` |
| `Processing(y_time=...)` | `timestamps_y` | `timestamps` of `nmi.Continuous` and of `nmi.Categorical` |
| `Processing(w_time=...)` | `timestamps_w` | `timestamps` of `nmi.Continuous` and of `nmi.Categorical` |
| `Output(channel_names_x=...)` | `channel_names_x` | `channel_names` of each of the three classes |
| `Output(channel_names_y=...)` | `channel_names_y` | `channel_names` of each of the three classes |
| `window_size` of every kind of stream | `window_size` | an argument of the function |
| `step_size` of every kind of stream | `step_size` | an argument of the function |
| `min_coverage_fraction` of a continuous or a categorical stream | `min_coverage_fraction` | `nmi.Categorical(min_coverage_fraction=...)`. It goes for a continuous signal |
| `sample_rate` of a continuous or a categorical stream | `sample_rate` | `nmi.Continuous(sample_rate=...)` and `nmi.Categorical(sample_rate=...)` |
| `period_tolerance` of a continuous stream | `warn_period_deviation_above` | `nmi.Continuous(warn_period_deviation_above=...)` |
| `padded_share` of a continuous stream | goes | goes |
| `gap_multiple` of a continuous stream | `gap_factor` | `nmi.Continuous(gap_factor=...)` |
| `bridged_share` of a continuous stream | `warn_bridged_fraction_above` | `nmi.Continuous(warn_bridged_fraction_above=...)` |
| `bin_size` of a spike stream | `bin_size` | `nmi.Spikes(bin_size=...)` |
| `normalize_bins` of a spike stream | `convert_counts_to_rates` | `nmi.Spikes(convert_counts_to_rates=...)` |
| `max_spikes_per_window` of a spike stream | `max_spikes_per_window` | `nmi.Spikes(max_spikes_per_window=...)` |
| `no_spike_value` of a spike stream | `padding_value` | `nmi.Spikes(padding_value=...)` |
| `n_seconds` of a spike stream | `duration` | `nmi.Spikes(duration=...)` |
| `drop_empty_windows` of a spike stream | `drop_empty_windows` | `nmi.Spikes(drop_empty_windows=...)` |
| `exclude_bursty_neurons` of a spike stream | `drop_bursty_neurons` | `nmi.Spikes(drop_bursty_neurons=...)` |
| `burst_threshold_multiplier` of a spike stream | `burst_factor` | `nmi.Spikes(burst_factor=...)` |
| `encoding` of a categorical stream | `encoding_method` | `nmi.Categorical(encoding_method=...)` |
| `max_encoding_width` of a categorical stream | `warn_encoding_width_above` | `nmi.Categorical(warn_encoding_width_above=...)` |
| no setting of today, new for a continuous stream | `step_fraction` | an argument of the function |
| no setting of today, new for a continuous stream | `interpolation_method` | `nmi.Continuous(interpolation_method=...)` |
| no setting of today, new for a spike stream | `warn_window_start_spike_fraction_above` | `nmi.Spikes(warn_window_start_spike_fraction_above=...)` |
| no setting of today, new for a spike stream | `start_pad_fraction` | `nmi.Spikes(start_pad_fraction=...)` |

The settings of each class.
  nmi.Continuous: 7 settings: timestamps, sample_rate, warn_period_deviation_above, gap_factor, warn_bridged_fraction_above, interpolation_method, channel_names
  nmi.Spikes: 11 settings: bin_size, convert_counts_to_rates, max_spikes_per_window, padding_value, duration, drop_empty_windows, drop_bursty_neurons, burst_factor, warn_window_start_spike_fraction_above, start_pad_fraction, channel_names
  nmi.Categorical: 6 settings: timestamps, encoding_method, warn_encoding_width_above, sample_rate, min_coverage_fraction, channel_names
The functions that take window_size, step_size, step_fraction: mi, conditional_mi, interaction_information, dimensionality, coding_precision.
"""
import contextlib
import io
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    import call_forms as cf
from neural_mi.defaults import PROCESSOR_PARAMS_SCHEMA

CLASS = {'continuous': 'nmi.Continuous', 'spike': 'nmi.Spikes', 'categorical': 'nmi.Categorical'}
# The settings of the one grid of a call. They are arguments of the functions that cut windows.
GRID = ('window_size', 'step_size', 'step_fraction')
# The functions that cut windows. A function over time works at one time step and takes none of the three.
CUT_WINDOWS = ('mi', 'conditional_mi', 'interaction_information', 'dimensionality', 'coding_precision')
# Two settings of a continuous stream that the owner removed for that kind on 4 Dec 2026 (twelfth answer).
GONE_FOR_CONTINUOUS = ('min_coverage_fraction', 'padded_share')


def records(group: str) -> list:
    return [r for r in cf.RECORD if r['group'] == group]


def rows() -> list:
    """(the name of today, the name after the renaming, where shape C writes it)."""
    out = []
    for r in records('nmi.Processing'):
        today = r['today']
        if today in ('x', 'y', 'w'):
            where = "the class of the signal: " + ', '.join(f"`{c}`" for c in CLASS.values())
        elif today.endswith('_params'):
            where = "the arguments of that class. The three settings of the grid are arguments of the function"
        else:
            where = "`timestamps` of `nmi.Continuous` and of `nmi.Categorical`"
        out.append((f"`Processing({today}=...)`", r['final'], where))
    for r in cf.RECORD:
        if r.get('moves_to') == 'nmi.Processing':
            out.append((f"`{r['group'][4:]}({r['today']}=...)`", r['final'],
                        "`channel_names` of each of the three classes"))

    # A setting of a stream goes to the class of every kind whose processor reads it today.
    final_of, new = {}, []
    for kind in CLASS:
        for r in records(f"x_params of a '{kind}' stream"):
            if r['today'] is None:
                new.append((kind, r['final']))
            else:
                final_of[r['today']] = r['final']
    listed = set()
    for kind, keys in PROCESSOR_PARAMS_SCHEMA.items():
        for key in keys:
            assert key in final_of, f"the record has no row for {key!r} of a {kind} stream"
            listed.add(key)
    assert listed == set(final_of), sorted(set(final_of) - listed)
    for key, final in final_of.items():
        kinds = [k for k, keys in PROCESSOR_PARAMS_SCHEMA.items() if key in keys]
        if key in GRID:
            where = "an argument of the function"
        else:
            takers = [k for k in kinds if not (k == 'continuous' and key in GONE_FOR_CONTINUOUS)]
            if takers and final:
                where = ' and '.join(f"`{CLASS[k]}({final}=...)`" for k in takers)
                where += '. It goes for a continuous signal' if len(takers) < len(kinds) else ''
            else:
                where = 'goes'
        of = 'every kind of stream' if len(kinds) == 3 else f"a {' or a '.join(kinds)} stream"
        out.append((f"`{key}` of {of}", final, where))
    for kind, final in new:
        where = "an argument of the function" if final in GRID else f"`{CLASS[kind]}({final}=...)`"
        out.append((f"no setting of today, new for a {kind} stream", final, where))
    return out


def classes() -> dict:
    """The settings of each class, in the order of the record."""
    out = {}
    for kind, cls in CLASS.items():
        names = []
        if kind != 'spike':
            names.append('timestamps')
        for r in records(f"x_params of a '{kind}' stream"):
            final = r['final']
            if final and final not in GRID and not (kind == 'continuous' and r['today'] in GONE_FOR_CONTINUOUS):
                names.append(final)
        for key in PROCESSOR_PARAMS_SCHEMA[kind]:      # a setting that the record lists under another kind
            final = next(r['final'] for k in CLASS for r in records(f"x_params of a '{k}' stream")
                         if r['today'] == key)
            if final and final not in GRID and final not in names and not (
                    kind == 'continuous' and key in GONE_FOR_CONTINUOUS):
                names.append(final)
        names.append('channel_names')
        out[cls] = names
    return out


def main():
    table = rows()
    print(f"{len(table)} settings of today and where shape C writes them.")
    print("| Today | After the renaming | Where shape C writes it |")
    print("|---|---|---|")
    for today, final, where in table:
        print(f"| {today} | {f'`{final}`' if final else 'goes'} | {where} |")
    print()
    print("The settings of each class.")
    for cls, names in classes().items():
        print(f"  {cls}: {len(names)} settings: {', '.join(names)}")
    print(f"The functions that take {', '.join(GRID)}: {', '.join(CUT_WINDOWS)}.")
    assert all(name in cf.OWN for name in CUT_WINDOWS)


if __name__ == '__main__':
    main()
