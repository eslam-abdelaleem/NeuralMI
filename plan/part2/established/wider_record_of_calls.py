"""A wider record of calls, and the rows of the two routes of a row plan side by side (the review of 14 Dec 2026 in
plan/part2/6_audit_fixes.md).

`rules_as_checks.py` records 638 calls. None of them has a lag on signals with a clock, time stamps with jitter beside
exact ones, a second signal at another rate or the two readings of labels. This script records 142 such calls. Every
call uses create_dataset or the Gaussian estimator, so nothing is trained. X is a continuous signal at 100 Hz. Y
follows X two samples later, so nmi.mi peaks at a lag of 0.02 s. Each call runs on exact time stamps and on the same
stamps with a jitter of 0.01 ms. The first take the route by sample number where the signals start and step together.
The second take the grid in time.

    python plan/part2/established/wider_record_of_calls.py record FILE     (set PYTHONPATH to a clone for another commit)
    python plan/part2/established/wider_record_of_calls.py compare FILE FILE
    python plan/part2/established/wider_record_of_calls.py rows

`compare` lists the calls that return something else in the second record. `rows` builds the rows of 108 pairs of
calls, one on exact time stamps and one with the jitter. Each sample holds its own number, so a row shows which
samples it holds. It compares the rows that start at the same time and prints the pairs in which such a row holds
other samples, in which more than two rows stand on one side only, or in which one call stops. `record` takes about
5 seconds and `rows` about 20.

The lines below compare the record of commit b542968, before the 53 commits of 14 Dec 2026, with the record of
12369ec. The 109 changed calls are of three kinds.

142 calls in the first record, 142 in the second | 109 return something else
68 rows of create_dataset: one window fewer in 64, two fewer in 2, one built window fewer in 2, the same first rows in all (F-26)
36 calls of mi at a lag on signals with a clock, and the 2 calls of the pairs at a lag (F-24). At b542968 every lag
   gave the estimate of the lag 0: 0.04086 bits at lag=0.02, where 12369ec gives 2.01149 bits at the delay of Y
3 calls of transfer_entropy at a lag (F-24). At b542968 the two calls on stamps with jitter stopped with
   "time_vector length (2000) must match the number of data time points (1998)"

The lines below are the last line of `rows` on the two commits. At b542968 the rows of four pairs held other samples
at equal starts. All four have a second signal that lies 0.46 periods after X, as a continuous signal and as labels,
with a window of one sample (1999 rows each) and with a window of 2.5 samples (133 rows each). F-25 names the case in
its item 12. On 12369ec no row at an equal start holds other samples. The 36 pairs that the line still counts are of
two kinds. A window of 2.5 samples gives 666 windows on the route by sample number and 798 on the grid in time (F-25,
item 2). A second signal that starts 0.3 or 0.46 periods late gives, on the grid in time, rows that start one sample
of X later than the rows of the route by sample number, so that no two rows start at the same time.

b542968 | 108 pairs of calls | 48 differ in a row at the same start, in more than 2 rows at the ends, or in a refusal | rows that hold other samples at an equal start: 4264 in 4 pairs
12369ec | 108 pairs of calls | 36 differ in a row at the same start, in more than 2 rows at the ends, or in a refusal | rows that hold other samples at an equal start: 0
"""
import json, sys, warnings
import numpy as np
import neural_mi as nmi

P, N = 0.01, 2000
QUIET = dict(show_progress=False, verbose=False, seed=0)


def the_data():
    rng = np.random.default_rng(11)
    noise = rng.standard_normal(N)
    x = noise.copy()
    for i in range(1, N):
        x[i] = 0.5 * x[i - 1] + noise[i]
    y = np.roll(x, 2) + 0.3 * rng.standard_normal(N)            # Y follows X two samples later
    y[:2] = 0.0
    return x, y, rng


def stamps_of(kind, rng):
    t = np.arange(N) * P
    return t if kind == 'exact' else t + rng.normal(0, 1e-5, N)


def second_signals(y, t, rng):
    """The kinds of second signal. Each is built on the time stamps t of X or on a part of them."""
    labels = (y > 0).astype(int) + (y > 1).astype(int)
    counts_at = np.sort(np.concatenate([t[i] + rng.uniform(0, P, int(c)) for i, c in enumerate(np.clip(np.rint(y + 1.5), 0, 4))]))
    return {
        'continuous at the rate of X': lambda: nmi.Continuous(y[:, None], timestamps=t),
        'continuous at half the rate': lambda: nmi.Continuous(y[::2, None], timestamps=t[::2]),
        'continuous 0.3 periods late': lambda: nmi.Continuous(y[:, None], timestamps=t + 0.3 * P),
        'labels on the samples of X': lambda: nmi.Categorical(labels, timestamps=t),
        'labels at a fifth of the rate': lambda: nmi.Categorical(labels[::5], timestamps=t[::5]),
        'labels on the samples of X, full_trajectory': lambda: nmi.Categorical(labels, timestamps=t, encoding_method='full_trajectory'),
        'spike times': lambda: nmi.Spikes([counts_at]),
        'spike times with bin_size': lambda: nmi.Spikes([counts_at], bin_size=P),
    }


def digest(rows, key):
    data = np.asarray(rows.stream(key).data, dtype=float)
    data = np.where(np.isfinite(data), data, 0.0).reshape(len(data), -1)
    return f"{data.shape[1]} wide, sum {data.sum():.3f}, weighted {float((data * np.arange(1, data.shape[1] + 1)).sum()):.3f}, first row {np.round(data[0, :3], 3).tolist()}"


def one(record, name, call):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            record[name] = call()
        except Exception as e:
            record[name] = f"{type(e).__name__}: {' '.join(str(e).split())[:100]}"


def build(record):
    for kind in ('exact', 'jitter'):
        x, y, rng = the_data()
        t = stamps_of(kind, rng)
        seconds = second_signals(y, t, np.random.default_rng(5))
        X = lambda: nmi.Continuous(np.arange(N, dtype=float)[:, None], timestamps=t)      # each sample holds its number
        Xv = lambda: nmi.Continuous(x[:, None], timestamps=t)
        for second, make in seconds.items():
            for window, step in ((0.05, None), (0.05, 0.02), (0.01, None), (0.2, 0.1)):
                settings = dict(window_size=window) if step is None else dict(window_size=window, step_size=step)
                def rows():
                    built = nmi.data.create_dataset(X(), make(), **settings)
                    starts = np.asarray(built.window_times)
                    return (f"{built.n_windows_retained} of {built.n_windows_built} windows from {starts[0]:.3f} | x {digest(built, 'x')} | "
                            f"y {digest(built, 'y')}")
                one(record, f"rows | {kind} | {second} | window {window:g} step {step if step else window:g}", rows)
            if second.startswith('continuous') or second.startswith('spike times with'):
                for lag in (-0.03, -0.02, 0.0, 0.02, 0.03, 0.025):
                    def estimate():
                        out = nmi.mi(Xv(), make(), window_size=0.01, lag=lag, estimator=nmi.Estimator('gaussian'), **QUIET)
                        row = out.dataframe.iloc[0]
                        n = out.details[int(row['config_id'])].get('n_samples')
                        return f"{n} rows, {float(row['estimate_mean']):.5f}"
                    one(record, f"mi at a lag | {kind} | {second} | lag {lag:g}", estimate)
        # functions over time and pairs on continuous signals
        def te(**more):
            out = nmi.transfer_entropy(source=Xv(), target=nmi.Continuous(y[:, None], timestamps=t), history_window=2,
                                       estimator=nmi.Estimator('gaussian'), **more, **QUIET)
            return ", ".join(f"{float(v):.5f}" for v in out.dataframe['estimate_mean'])
        for lag in (-2, 0, 2):
            one(record, f"transfer_entropy | {kind} | lag {lag}", lambda: te(lag=lag))
        def pairs(**more):
            three = nmi.Continuous(np.stack([x, y, np.roll(y, 1)], axis=1), timestamps=t)
            out = nmi.mi(three, pairwise=True, window_size=0.01, estimator=nmi.Estimator('gaussian'), **more, **QUIET)
            return f"{len(out.dataframe)} rows of the table, sum {float(out.dataframe['estimate_mean'].sum()):.5f}"
        one(record, f"mi of the pairs | {kind} | no lag", pairs)
        one(record, f"mi of the pairs | {kind} | lag 0.02", lambda: pairs(lag=0.02))
        # the two readings of labels at irregular times
        events = np.sort(np.random.default_rng(7).uniform(0, N * P - 1, 150))
        values = np.random.default_rng(8).integers(0, 3, 150)
        for reading in ('clock', 'timestamps'):
            for encoding in ('majority_vote', 'probability', 'full_trajectory'):
                def rows():
                    built = nmi.data.create_dataset(X(), nmi.Categorical(values, timestamps=events, reading_method=reading,
                                                                         encoding_method=encoding), window_size=0.5)
                    return f"{built.n_windows_retained} of {built.n_windows_built} windows | y {digest(built, 'y')}"
                one(record, f"rows | {kind} | labels at random times, {reading}, {encoding} | window 0.5", rows)
    # plain arrays and rows built already
    x, y, rng = the_data()
    for window, step in ((5, None), (5, 2), (1, None)):
        settings = dict(window_size=window) if step is None else dict(window_size=window, step_size=step)
        def rows():
            built = nmi.data.create_dataset(np.arange(N, dtype=float)[:, None], y[:, None], **settings)
            return f"{built.n_windows_retained} of {built.n_windows_built} windows | x {digest(built, 'x')} | y {digest(built, 'y')}"
        one(record, f"rows | plain arrays | window {window} step {step if step else window}", rows)
    for lag in (-3, -2, 0, 2, 3):
        def estimate():
            out = nmi.mi(x[:, None], y[:, None], window_size=1, lag=lag, estimator=nmi.Estimator('gaussian'), **QUIET)
            row = out.dataframe.iloc[0]
            return f"{out.details[int(row['config_id'])].get('n_samples')} rows, {float(row['estimate_mean']):.5f}"
        one(record, f"mi at a lag | plain arrays | lag {lag}", estimate)


def seconds(t, late=0.0):
    idx = np.arange(N)
    return {
        'continuous at the rate of X': lambda: nmi.Continuous(idx[:, None].astype(float), timestamps=t + late),
        'continuous at half the rate': lambda: nmi.Continuous(idx[::2, None].astype(float), timestamps=t[::2] + late),
        'continuous at a fifth of the rate': lambda: nmi.Continuous(idx[::5, None].astype(float), timestamps=t[::5] + late),
        'labels on the samples of X': lambda: nmi.Categorical(idx % 50, timestamps=t + late, encoding_method='full_trajectory'),
        'labels at half the rate': lambda: nmi.Categorical((idx[::2] // 2) % 50, timestamps=t[::2] + late, encoding_method='full_trajectory'),
        'labels at a fifth of the rate': lambda: nmi.Categorical((idx[::5] // 5) % 50, timestamps=t[::5] + late, encoding_method='full_trajectory'),
    }


def rows_at_starts(t, make, settings):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            built = nmi.data.create_dataset(nmi.Continuous(np.arange(N, dtype=float)[:, None], timestamps=t), make(), **settings)
        except Exception as e:
            return None, f"{type(e).__name__}: {str(e)[:80]}", None
    starts = np.round(np.asarray(built.window_times), 4)
    x = np.asarray(built.stream('x').data).reshape(len(starts), -1)
    y = np.asarray(built.stream('y').data).reshape(len(starts), -1)
    return built.plan.route, {s: (x[i], y[i]) for i, s in enumerate(starts)}, (built.n_windows_retained, built.n_windows_built)


def rows_of_both_routes():
    rng = np.random.default_rng(3)
    exact = np.arange(N) * P
    jitter = exact + rng.normal(0, 1e-5, N)
    total = bad = other_rows = other_pairs = 0
    for late, words in ((0.0, 'on the clock of X'), (0.3 * P, '0.3 periods late'), (0.46 * P, '0.46 periods late')):
        for name in seconds(exact):
            for window, step in ((0.01, None), (0.05, None), (0.05, 0.02), (0.05, 0.1), (0.2, 0.1), (0.025, None)):
                settings = dict(window_size=window) if step is None else dict(window_size=window, step_size=step)
                ra, a, ca = rows_at_starts(exact, seconds(exact, late)[name], settings)
                rb, b, cb = rows_at_starts(jitter, seconds(jitter, late)[name], settings)
                total += 1
                if isinstance(a, str) or isinstance(b, str):
                    if isinstance(a, str) != isinstance(b, str):
                        bad += 1
                        print(f"{name}, {words}, window {window:g} step {step or window:g} | exact: {ra} {a if isinstance(a, str) else ca} | jitter: {rb} {b if isinstance(b, str) else cb}")
                    continue
                common = sorted(set(a) & set(b))
                differ = [s for s in common if not (np.array_equal(a[s][0], b[s][0]) and np.array_equal(a[s][1], b[s][1]))]
                only = (len(a) - len(common), len(b) - len(common))
                other_rows += len(differ)
                other_pairs += bool(differ)
                if differ or max(only) > 2 or not common:
                    bad += 1
                    s = differ[0] if differ else None
                    show = '' if s is None else f" | at {s}: x {a[s][0][:3].astype(int).tolist()} against {b[s][0][:3].astype(int).tolist()}, y {np.flatnonzero(a[s][1])[:3].tolist() if 'labels' in name else a[s][1][:3].astype(int).tolist()} against {np.flatnonzero(b[s][1])[:3].tolist() if 'labels' in name else b[s][1][:3].astype(int).tolist()}"
                    print(f"{name}, {words}, window {window:g} step {step or window:g} | routes {ra} and {rb} | kept {ca[0]} of {ca[1]} and {cb[0]} of {cb[1]} | "
                          f"{len(common)} rows start at the same time, {len(differ)} of them hold other samples | {only[0]} and {only[1]} rows only on one side{show}")
    print(f"{total} pairs of calls | {bad} differ in a row at the same start, in more than 2 rows at the ends, or in a refusal | "
          f"rows that hold other samples at an equal start: {other_rows}" + (f" in {other_pairs} pairs" if other_pairs else ""))


def main(args):
    if args[0] == 'record':
        record = {}
        build(record)
        json.dump(record, open(args[1], 'w'), indent=0, sort_keys=True)
        print(len(record), 'calls |', sum(isinstance(v, str) and ('Error' in v.split(':')[0]) for v in record.values()), 'refusals')
    elif args[0] == 'compare':
        a, b = (json.load(open(p)) for p in args[1:3])
        changed = sorted(k for k in a if k in b and a[k] != b[k])
        print(f"{len(a)} calls in the first record, {len(b)} in the second | {len(changed)} return something else")
        for k in changed:
            print(f"CHANGED | {k}\n   before: {a[k]}\n   after:  {b[k]}")
    elif args[0] == 'rows':
        rows_of_both_routes()


if __name__ == '__main__':
    main(sys.argv[1:])
