"""A chunk of a plan must contain the rows of its parent: same count, same values, same route.
Also: on every plan, row i of every stream must start at the same time (no drift)."""
import itertools, warnings, collections, logging, sys
from collections import OrderedDict
import numpy as np
warnings.simplefilter('ignore'); logging.disable(logging.CRITICAL)
import neural_mi
from neural_mi.data.plan import RowPlan, resolve_stream

rng = np.random.default_rng(0)

def cont(n, rate, t0=0.0, with_time=False, stamp=False):
    t = t0 + np.arange(n) / rate
    data = t[:, None].copy() if stamp else np.stack([np.sin(3.1 * t), np.cos(1.7 * t)], 1)
    return data.astype('float64'), (t if with_time else None), rate

def cat(n, rate, t0=0.0, with_time=False):
    t = t0 + np.arange(n) / rate
    return rng.integers(0, 4, size=(n, 1)), (t if with_time else None), rate

def spikes(seconds, n=3):
    return [np.sort(rng.uniform(0, seconds, int(seconds * 20))) for _ in range(n)]

def make(kind_x, kind_y, rx, ry, window, step, shift, apart=0.0, with_time=False, seconds=40, stamp=False):
    streams = OrderedDict()
    for name, kind, rate, t0 in (('x', kind_x, rx, 0.0), ('y', kind_y, ry, apart)):
        params = {'window_size': window}
        if step is not None: params['step_size'] = step
        if kind == 'spike':
            streams[name] = resolve_stream(spikes(seconds), None, 'spike', dict(params, bin_size=window / 4))
            continue
        wt = with_time or t0 != 0.0
        data, time, rate = (cont(int(seconds * rate), rate, t0, wt, stamp) if kind == 'continuous'
                            else cat(int(seconds * rate), rate, t0, wt))
        if time is None: params['sample_rate'] = rate
        streams[name] = resolve_stream(data, time, kind, params)
    return RowPlan(streams, shift=shift)

tally = collections.defaultdict(collections.Counter); examples = collections.defaultdict(list)
def note(key, kind, text):
    tally[key][kind] += 1
    if len(examples[key]) < 3: examples[key].append(text)

cases = []
for (rx, ry), w, s, shift in itertools.product([(25, 25), (1, 1), (25, 100), (100, 25), (30, 100), (30, 1000)],
                                               [0.5, 0.3, 0.62, 1.0, 0.04, 0.2, 2, 5],
                                               [None, 0.25, 0.3, 0.5, 0.1, 1.0, 0.04, 1, 2], [False, True]):
    for wt in (False, True):
        cases.append((f'continuous {rx}/{ry}' + (' time vectors' if wt else ''), dict(kind_x='continuous', kind_y='continuous', rx=rx, ry=ry, window=w, step=s, shift=shift, with_time=wt)))
for (rx, ry), w, s, shift, apart in itertools.product([(25, 25), (25, 100), (30, 100)], [0.5, 0.48, 1.0, 0.3], [None, 0.5, 0.25],
                                                      [False, True], [5.0, 5.013, 0.5]):
    cases.append((f'continuous {rx}/{ry} starting apart', dict(kind_x='continuous', kind_y='continuous', rx=rx, ry=ry, window=w, step=s, shift=shift, apart=apart)))
for (rx, ry), w, s, shift, kinds in itertools.product([(25, 25), (25, 100), (30, 100)], [0.5, 0.48, 1.0, 0.3], [None, 0.5, 0.25], [False, True],
                                                      [('categorical', 'continuous'), ('categorical', 'categorical'), ('spike', 'continuous'), ('spike', 'categorical'), ('spike', 'spike')]):
    cases.append((f'{kinds[0]}/{kinds[1]} {rx}/{ry}', dict(kind_x=kinds[0], kind_y=kinds[1], rx=rx, ry=ry, window=w, step=s, shift=shift)))
    if 'spike' not in kinds:
        cases.append((f'{kinds[0]}/{kinds[1]} {rx}/{ry} starting apart', dict(kind_x=kinds[0], kind_y=kinds[1], rx=rx, ry=ry, window=w, step=s, shift=shift, apart=5.013)))

for label, kw in cases:
    try:
        p = make(**kw); full = p.rows()
    except Exception as e:
        continue
    route = p.route
    key = (label, route, 'shift' if kw['shift'] else 'fixed')
    N = len(p)
    # drift: with the time stamp as data, compare where the last row starts in x and in y
    if kw['kind_x'] == kw['kind_y'] == 'continuous' and route == 'unfold':
        q = make(**dict(kw, stamp=True)).rows()['windows']
        d = abs(float(q['y'][-1, 0, 0]) - float(q['x'][-1, 0, 0]))
        tally[key]['plans'] += 1
        if d > 0.5 / min(kw['rx'], kw['ry']) + 1e-9:
            note(key, 'drift', f"w={kw['window']} s={kw['step']} last rows {d:.3f} s apart")
    for lo, hi in [(0, 5), (3, 9), (N - 6, N), (N // 2, N // 2 + 1), (0, N), (N - 1, N)]:
        if lo < 0 or hi > N or hi <= lo:
            continue
        tally[key]['tried'] += 1
        desc = f"w={kw['window']} s={kw['step']} apart={kw.get('apart', 0)} rows {lo}:{hi}"
        try:
            c = p.cut(np.arange(lo, hi)); r = c.rows()
            if c.route != route:
                note(key, 'route', f'{desc} -> route {c.route}')
            if len(c) != hi - lo:
                note(key, 'count', f'{desc} -> {len(c)}')
            elif not all(np.allclose(r["windows"][k].numpy(), full["windows"][k][lo:hi].numpy(), rtol=0, atol=1e-6) for k in r["windows"] if kw["kind_" + k] != "categorical" or hi - lo > 4):
                note(key, 'data', f'{desc} -> other rows')
            elif kw['shift'] and r['shifter'] is None:
                note(key, 'noshifter', desc)
        except Exception as e:
            note(key, 'error', f'{desc} -> {type(e).__name__}: {str(e)[:50]}')

total = collections.Counter()
for key in sorted(tally):
    t = tally[key]; total.update(t)
    flag = '' if not (t['count'] or t['data'] or t['error'] or t['route'] or t['drift'] or t['noshifter']) else '   <-- ' + str(examples[key])
    print(f"{key[0]:45} {key[1]:6} {key[2]:5}: tried {t['tried']:4} count {t['count']:3} data {t['data']:3} error {t['error']:3} route {t['route']:3} drift {t['drift']:3}{flag}")
print('TOTAL', dict(total))
