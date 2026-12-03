"""What a categorical stream does with a gap and with a jittered clock, for each encoding."""
import warnings
import numpy as np
from neural_mi.data import create_dataset

def build(kind, data, t, **params):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ds = create_dataset(data, data.copy(), x_time=t, y_time=t, processor_type_x=kind,
                            processor_params_x={'window_size': 1.0, **params},
                            processor_type_y=kind, processor_params_y={'window_size': 1.0, **params})
    return ds, sorted({str(w.message)[:70] for w in caught})

def main():
    period = 0.1
    t_full = np.arange(60) * period                       # 6 s at 10 Hz, 10 samples per window
    labels = (np.arange(60) % 3).reshape(-1, 1)           # 0 1 2 0 1 2 ... one channel, 3 categories
    # A gap inside the first window: the samples stamped 0.3 ... 0.6 are missing.
    keep = np.ones(60, bool); keep[3:7] = False
    t_gap, lab_gap = t_full[keep], labels[keep]

    print("== full_trajectory, first window, complete clock")
    ds, w = build('categorical', labels, t_full, encoding='full_trajectory')
    traj = ds.x_data[0, 0].reshape(10, 3).argmax(1).tolist(); filled = ds.x_data[0, 0].reshape(10, 3).sum(1).tolist()
    print("   category in each of the 10 slots:", [c if f else '-' for c, f in zip(traj, filled)], "| warnings:", w)

    print("== full_trajectory, first window, samples at 0.3-0.6 s missing")
    ds, w = build('categorical', lab_gap, t_gap, encoding='full_trajectory')
    traj = ds.x_data[0, 0].reshape(10, 3).argmax(1).tolist(); filled = ds.x_data[0, 0].reshape(10, 3).sum(1).tolist()
    print("   category in each of the 10 slots:", [c if f else '-' for c, f in zip(traj, filled)], "| warnings:", w)
    print("   the true slots would be        :", [int(labels[i, 0]) if keep[i] else '-' for i in range(10)])
    print("   windows kept:", ds.x_data.shape[0], "of 6")

    for enc in ('majority_vote', 'probability'):
        ds, w = build('categorical', lab_gap, t_gap, encoding=enc)
        print(f"== {enc}, first window with the gap:", np.round(ds.x_data[0, 0].numpy(), 2).tolist(), "| windows kept:", ds.x_data.shape[0], "| warnings:", w)

    # The same gap on a continuous stream
    x = np.sin(np.arange(60) * 0.7).reshape(-1, 1)
    ds, w = build('continuous', x[keep], t_gap)
    print("== continuous, the same gap: windows kept:", ds.x_data.shape[0], "| warnings:", w)

    # A jittered clock: every stamp moved by up to 45 % of a period, first interval kept regular
    rng = np.random.default_rng(3)
    t_jit = t_full + rng.uniform(-0.45, 0.45, 60) * period; t_jit[:2] = t_full[:2]; t_jit = np.sort(t_jit)
    ds, w = build('categorical', labels, t_jit, encoding='full_trajectory')
    counts = ds.x_dataset._window_counts.tolist() if hasattr(ds, 'x_dataset') else None
    print("== full_trajectory, jittered clock: samples stamped in each window:", counts, "(10 slots each) | warnings:", w)
    ds, w = build('continuous', x, t_jit)
    print("== continuous, the same jittered clock: | warnings:", w)

if __name__ == '__main__':
    main()
