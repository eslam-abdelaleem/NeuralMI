"""A stream with a hole in its time stamps, with and without `sample_rate`.

Run with `python plan/part2/established/hole_with_sample_rate.py`. The script reads the library and
changes nothing.

The question. The rule of 3 Dec 2026 says that no window crosses a hole of a recording. A plan of
regular streams that start together is cut by sample number (the unfold route), and every other plan
is put on a grid in time (the grid route). Which route does a stream take when its time stamps
contain a hole?

What the script does. It builds two continuous streams of 100 Hz with the same time stamps. The
stamps lack the 1.95 s after sample 504. The window is 0.1 s (10 samples). It builds the row plan
once with the time stamps alone and once with the time stamps and `sample_rate=100`. For each plan it
prints the route, the rows, and how many of the kept windows reach into the hole.

The output on 7 Dec 2026:

    time stamps only            | route grid   | 181 of 200 windows kept | 1 kept window reaches into the hole
    time stamps and sample_rate | route unfold | 180 of 180 windows kept | 1 kept window reaches into the hole
    with sample_rate, row 60 starts at 6 s by the plan, and its first sample is stamped 7.95 s
    GridShifter.moves for rows one sample apart: True

What it shows.

1. With the time stamps alone the plan takes the grid route. It drops the 19 windows that lie inside
   the hole. It keeps the window that starts 0.05 s before the hole, because half of that window was
   recorded and the test of today asks for 20 % (`min_coverage_fraction`). The other half of the
   window lies on a line across the hole.
2. With `sample_rate` beside the time stamps the plan takes the unfold route. `stream_period`
   (data/shift_windowing.py:330) returns `1 / sample_rate` and does not read the time stamps. One
   window then contains five samples from before the hole and five samples from after it. No message
   says so. The plan also gives every later row a start time that is 1.95 s too early.
3. `GridShifter.moves` answers that the rows of a plan on the grid in time always move, also when
   they are one sample apart (data/plan.py:469-472). `WindowShifter.moves` answers for a plan that is
   cut by sample number that such rows never move (data/shift_windowing.py:180-183).
"""
import warnings
from collections import OrderedDict

import numpy as np

from neural_mi.data.plan import RowPlan, resolve_stream

RATE, WINDOW, FIRST_MISSING, LAST_MISSING = 100.0, 0.1, 505, 700


def main():
    rng = np.random.default_rng(0)
    stamps = np.arange(2000) / RATE
    keep = np.ones(len(stamps), dtype=bool)
    keep[FIRST_MISSING:LAST_MISSING] = False
    stamps = stamps[keep]
    x = rng.normal(size=(len(stamps), 2)).astype('float32')
    y = rng.normal(size=(len(stamps), 2)).astype('float32')
    samples = int(round(WINDOW * RATE))

    for label, params in (('time stamps only           ', {'window_size': WINDOW}),
                          ('time stamps and sample_rate', {'window_size': WINDOW, 'sample_rate': RATE})):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            plan = RowPlan(OrderedDict(x=resolve_stream(x, stamps, 'continuous', params),
                                       y=resolve_stream(y, stamps, 'continuous', params)))
            rows = plan.rows()
        starts = np.asarray(rows['times'], dtype=float)
        if plan.route == 'unfold':
            first = np.arange(len(starts)) * samples
            both = int(np.sum((first < FIRST_MISSING) & (first + samples > FIRST_MISSING)))
            built = kept = len(starts)
        else:
            built, kept, _ = rows['retention']
            before, after = stamps[FIRST_MISSING - 1], stamps[FIRST_MISSING]
            both = int(np.sum((starts <= before) & (starts + WINDOW - 1.0 / RATE > before + 1e-9)))
        print(f"{label} | route {plan.route:<6} | {kept} of {built} windows kept | "
              f"{both} kept window reaches into the hole")
        if plan.route == 'unfold':
            print(f"with sample_rate, row 60 starts at {starts[60]:g} s by the plan, and its first sample is "
                  f"stamped {stamps[60 * samples]:g} s")

    one = {'window_size': 1.0 / RATE}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        late = stamps[:400] + 0.3
        plan = RowPlan(OrderedDict(x=resolve_stream(x[:400], stamps[:400], 'continuous', one),
                                   y=resolve_stream(y[:400], late, 'continuous', one)), shift=True)
        shifter = plan.rows()['shifter']
    print(f"GridShifter.moves for rows one sample apart: {shifter.moves}")


if __name__ == '__main__':
    main()
