"""Where each setting of `nmi.Processing` is written when the description travels with the signal.

Run it with `python plan/part2/established/signal_settings.py`. It trains nothing.

The script is behind `plan/part2/signals.md`. On 7 Dec 2026 the owner took the shape in which a
signal carries its own description, as in `nmi.Spikes(spike_times, bin_size=0.01)`. The owner
accepted the class names `nmi.Continuous`, `nmi.Spikes` and `nmi.Categorical` on the same day.

The script does two things.

1. It derives the place of each setting from the schema of the library
   (`PROCESSOR_PARAMS_SCHEMA`, neural_mi/defaults.py). A setting of a stream goes to the class of
   every kind whose processor reads it today. The window and the step are arguments of the
   function. The script stops when a setting of the schema has no line in the record of the names
   (`names_readings.jsonl`), or when the place in the record differs from the derived place.
2. It prints one row for each setting that a call of today writes in `nmi.Processing`, with its
   name in the finished library and the place where it is written.

The first run of 7 Dec 2026 (commit fd39886) derived the places. The record then had no places for
the settings of a signal. The record has them since the rewrite of the same day, so the script
now checks the record.

The output of the run of 7 Dec 2026, with the record of the twentieth answer:

33 settings of today and where the finished library writes them.
| Today | In the finished library | Where it is written |
|---|---|---|
| `Processing(x=...)` | no name | the class of the signal: `nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical` |
| `Processing(x_params=...)` | no name | the arguments of that class. The three settings of the grid are arguments of the function |
| `Processing(y=...)` | no name | the class of the signal: `nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical` |
| `Processing(y_params=...)` | no name | the arguments of that class. The three settings of the grid are arguments of the function |
| `Processing(w=...)` | no name | the class of the signal: `nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical` |
| `Processing(w_params=...)` | no name | the arguments of that class. The three settings of the grid are arguments of the function |
| `Processing(x_time=...)` | `timestamps` | `nmi.Continuous(timestamps=...)` and `nmi.Categorical(timestamps=...)` |
| `Processing(y_time=...)` | `timestamps` | `nmi.Continuous(timestamps=...)` and `nmi.Categorical(timestamps=...)` |
| `Processing(w_time=...)` | `timestamps` | `nmi.Continuous(timestamps=...)` and `nmi.Categorical(timestamps=...)` |
| `Output(channel_names_x=...)` | `channel_names` | `nmi.Continuous(channel_names=...)` and `nmi.Spikes(channel_names=...)` and `nmi.Categorical(channel_names=...)` |
| `Output(channel_names_y=...)` | `channel_names` | `nmi.Continuous(channel_names=...)` and `nmi.Spikes(channel_names=...)` and `nmi.Categorical(channel_names=...)` |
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
| no setting of today, new for every kind of stream | `step_fraction` | an argument of the function |
| no setting of today, new for a continuous stream | `interpolation_method` | `nmi.Continuous(interpolation_method=...)` |
| no setting of today, new for a spike stream | `warn_window_start_spike_fraction_above` | `nmi.Spikes(warn_window_start_spike_fraction_above=...)` |
| no setting of today, new for a spike stream | `start_pad_fraction` | `nmi.Spikes(start_pad_fraction=...)` |

The settings of each class, as `call_forms.py` reads them from the record.
  nmi.Continuous: 7 settings: timestamps, sample_rate, warn_period_deviation_above, gap_factor, warn_bridged_fraction_above, channel_names, interpolation_method
  nmi.Spikes: 11 settings: bin_size, convert_counts_to_rates, max_spikes_per_window, padding_value, duration, drop_empty_windows, drop_bursty_neurons, burst_factor, warn_window_start_spike_fraction_above, start_pad_fraction, channel_names
  nmi.Categorical: 6 settings: timestamps, min_coverage_fraction, sample_rate, encoding_method, warn_encoding_width_above, channel_names
The functions that take window_size, step_size, step_fraction: mi, conditional_mi, interaction_information, dimensionality, coding_precision.
The place of every setting in the record is the place that the schema of the library gives.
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

CLASS = {kind: f"nmi.{cls}" for kind, cls in cf.SIGNALS.items()}
FUNCTION = 'a quantity function'
# The settings of the one grid of a call. They are arguments of the functions that cut windows.
GRID = ('window_size', 'step_size', 'step_fraction')
# Two settings of a continuous stream that the owner removed for that kind on 4 Dec 2026 (twelfth answer).
GONE_FOR_CONTINUOUS = ('min_coverage_fraction', 'padded_share')


def records(group: str) -> list:
    return [r for r in cf.RECORD if r['group'] == group]


def derived(key: str) -> tuple:
    """The places of a setting of a stream of today, from the schema of the library."""
    if key in GRID:
        return (FUNCTION,)
    kinds = [k for k, keys in PROCESSOR_PARAMS_SCHEMA.items() if key in keys]
    return tuple(CLASS[k] for k in kinds if not (k == 'continuous' and key in GONE_FOR_CONTINUOUS))


def written(record: dict) -> str:
    """Where the finished library writes a setting, from its line in the record."""
    final, places = record['final'], cf.homes(record)
    if final is None:
        return 'goes'
    if places == (FUNCTION,):
        return 'an argument of the function'
    return ' and '.join(f"`{place}({final}=...)`" for place in places)


def rows() -> list:
    """(the name of today, the name in the finished library, where it is written)."""
    out = []
    for r in records('nmi.Processing'):
        today = r['today']
        if today in ('x', 'y', 'w'):
            assert r['final'] is None
            out.append((f"`Processing({today}=...)`", 'no name',
                        "the class of the signal: " + ', '.join(f"`{c}`" for c in CLASS.values())))
        elif today.endswith('_params'):
            assert r['final'] is None
            out.append((f"`Processing({today}=...)`", 'no name', "the arguments of that class. The "
                        "three settings of the grid are arguments of the function"))
        else:
            assert cf.homes(r) == (CLASS['continuous'], CLASS['categorical']), r
            out.append((f"`Processing({today}=...)`", f"`{r['final']}`", written(r)))
    for r in records('nmi.Output'):
        if r['today'] in ('channel_names_x', 'channel_names_y'):
            assert cf.homes(r) == tuple(CLASS.values()), r
            out.append((f"`Output({r['today']}=...)`", f"`{r['final']}`", written(r)))

    stream = {r['today']: r for kind in CLASS for r in records(cf.STREAMS[kind]) if r['today']}
    new = [(kind, r) for kind in CLASS for r in records(cf.STREAMS[kind]) if r['today'] is None]
    listed = {key for keys in PROCESSOR_PARAMS_SCHEMA.values() for key in keys}
    assert listed == set(stream), sorted(listed ^ set(stream))
    for key, r in stream.items():
        if r['final'] is not None:      # the record and the schema give the same places
            assert set(cf.homes(r)) == set(derived(key)), (key, cf.homes(r), derived(key))
        kinds = [k for k, keys in PROCESSOR_PARAMS_SCHEMA.items() if key in keys]
        of = 'every kind of stream' if len(kinds) == 3 else f"a {' or a '.join(kinds)} stream"
        where = written(r)
        if r['final'] and 'continuous' in kinds and CLASS['continuous'] not in cf.homes(r) and key not in GRID:
            where += '. It goes for a continuous signal'
        out.append((f"`{key}` of {of}", f"`{r['final']}`" if r['final'] else 'goes', where))
    for kind, r in new:
        assert cf.homes(r) in ((FUNCTION,), (CLASS[kind],)), r
        of = 'every kind of stream' if cf.homes(r) == (FUNCTION,) else f'a {kind} stream'
        out.append((f"no setting of today, new for {of}", f"`{r['final']}`", written(r)))
    return out


def main():
    table = rows()
    print(f"{len(table)} settings of today and where the finished library writes them.")
    print("| Today | In the finished library | Where it is written |")
    print("|---|---|---|")
    for today, final, where in table:
        print(f"| {today} | {final} | {where} |")
    print()
    print("The settings of each class, as `call_forms.py` reads them from the record.")
    for cls in CLASS.values():
        names = cf.SETTINGS[cls[4:]]
        print(f"  {cls}: {len(names)} settings: {', '.join(names)}")
    print(f"The functions that take {', '.join(GRID)}: {', '.join(cf.CUT_WINDOWS)}.")
    for name in cf.CUT_WINDOWS:
        assert all(setting in cf.SIGNATURES[name].parameters for setting in GRID), name
    print("The place of every setting in the record is the place that the schema of the library gives.")


if __name__ == '__main__':
    main()
