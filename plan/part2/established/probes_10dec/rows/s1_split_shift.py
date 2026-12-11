import sys, itertools
sys.path.insert(0, __import__('os').path.dirname(__file__))
from harness import *

OFF = 100000.0


def make(route, n=1500, rate_y=None, ystart=0.0):
    """Values are times in ms: x[i] = 10*i (100 Hz). Y: same samples + OFF (unfold), or other clock (grid)."""
    ix = np.arange(n)
    if route == 'unfold':
        x = (ix.astype(float) * 10)[:, None]
        y = (ix.astype(float) * 10 + OFF)[:, None]
        return x, y, 10.0, 10.0
    if route == 'grid_start':   # Y starts 7 samples later, same rate -> forced onto a grid (start > half a sample)
        x = nmi.Continuous((ix * 10.0)[:, None], timestamps=ix / 100.0)
        jy = np.arange(n - 7)
        y = nmi.Continuous(((jy + 7) * 10.0 + OFF)[:, None], timestamps=(jy + 7) / 100.0 + 0.0)
        return x, y, 10.0, 10.0
    if route == 'grid_rate':    # Y at 50 Hz
        x = nmi.Continuous((ix * 10.0)[:, None], timestamps=ix / 100.0)
        jy = np.arange(n // 2)
        y = nmi.Continuous((jy * 20.0 + OFF)[:, None], timestamps=jy / 50.0)
        return x, y, 10.0, 20.0
    raise ValueError


def union(rows, idx):
    s = set()
    for i in idx:
        s |= set(np.round(rows[i, 0]).astype(np.int64).tolist())
    return s


def check(tag, x, y, px, py, window, step, **kw):
    try:
        res, recs = probe(x, y, window_size=window, step_size=step, epochs=4, **kw)
    except Exception as e:
        print(tag, 'ERROR', type(e).__name__, str(e)[:150]); return
    for r in recs[:1]:
        tr, te = r['split']
        X0, Y0 = r['initial']
        n = r['n']
        shared0 = len(union(X0, tr) & union(X0, te))
        sharedY0 = len(union(Y0, tr) & union(Y0, te))
        # nearest training row to a held-out row, in rows
        trs = np.sort(tr)
        dmin = min(int(np.min(np.abs(trs - t))) for t in te) if len(tr) and len(te) else None
        gaps = None
        # shifted training rows vs unshifted test rows
        worst = 0; worstY = 0; align_bad = 0; moved = 0
        for (Xs, Ys) in r['shifts']:
            worst = max(worst, len(union(Xs, tr) & union(X0, te)))
            worstY = max(worstY, len(union(Ys, tr) & union(Y0, te)))
            if not np.array_equal(Xs, X0):
                moved += 1
            # row alignment: start of X row vs start of Y row, in ms
            dx = Xs[:, 0, 0] - (Ys[:, 0, 0] - OFF)
            align_bad = max(align_bad, np.max(np.abs(dx)))
        d0 = (X0[:, 0, 0] - (Y0[:, 0, 0] - OFF))
        print(f"{tag:48s} n={n:4d} train={len(tr):4d} test={len(te):4d} min_row_dist={dmin} shared(unmoved)={shared0}/{sharedY0}Y "
              f"shared(moved train vs test) X={worst} Y={worstY} shifts_moved={moved}/{len(r['shifts'])} "
              f"|x-y|start(max over shifts)={align_bad:.0f} at0={np.max(np.abs(d0)):.0f}")


if __name__ == '__main__':
    for route in ['unfold', 'grid_start', 'grid_rate']:
        x, y, px, py = make(route)
        print('=== route', route)
        # windows touching / overlapping, in samples (unfold) or in seconds (grid). window units: unfold -> samples, grid -> s
        U = 1.0 if route == 'unfold' else 0.01
        for (w, s) in [(10, 10), (10, 5), (10, 2), (20, 4), (10, 15)]:
            for method in ['blocked', 'random']:
                for gap in ([0.5, 0.0, 1.0] if method == 'blocked' else [0.5]):
                    check(f"{route} w={w} s={s} {method} gap={gap}", x, y, px, py, w * U, s * U,
                          split=nmi.Split(split_method=method, split_gap_fraction=gap))
        print('-- default call')
        check(f"{route} default w=10 s=10", x, y, px, py, 10 * U, 10 * U)
        check(f"{route} default w=10 s=3", x, y, px, py, 10 * U, 3 * U)
