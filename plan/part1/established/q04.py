import warnings, numpy as np
import neural_mi as nmi
from neural_mi.config import Processing, Training, Model
from neural_mi.data import create_dataset
from neural_mi.run import _deferred_window_count

def spikes(seed, dur_active=60.0, n=3):
    r = np.random.default_rng(seed)
    return [np.sort(r.uniform(0, dur_active, 300)) for _ in range(n)]

if __name__ == '__main__':
    x, y = spikes(0), spikes(1)
    # recording is 300 s long (n_seconds) but spikes occur only in the first 60 s
    for drop in (True, False):
        p = {'window_size': 1.0, 'step_size': 1.0, 'n_seconds': 300.0, 'drop_empty_windows': drop}
        pred = _deferred_window_count(x, {'processor_params_x': p, 'shift_windows': False})
        ds = create_dataset(x, y, processor_type_x='spike', processor_params_x=p,
                            processor_type_y='spike', processor_params_y=p)
        print(f"drop_empty_windows={drop}: predicted={pred}  built={ds.x_data.shape[0]}")
    # binned form: n_seconds is ignored by BinnedSpikeDataset but read by the count
    pb = {'window_size': 1.0, 'step_size': 1.0, 'bin_size': 0.1, 'n_seconds': 300.0}
    dsb = create_dataset(x, y, processor_type_x='spike', processor_params_x=pb,
                         processor_type_y='spike', processor_params_y=pb)
    print('binned, n_seconds=300: predicted', _deferred_window_count(x, {'processor_params_x': pb}), 'built', dsb.x_data.shape[0])
    # effect in a real run: small_sample default is 200
    p = {'window_size': 1.0, 'step_size': 1.0, 'n_seconds': 300.0}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = nmi.run(x, y, mode='estimate', processing=Processing(x='spike', x_params=p, y='spike', y_params=p),
                    training=Training(n_epochs=1, patience=1, shift_windows=True, batch_size=16),
                    model=Model(hidden_dim=8, embedding_dim=4, n_layers=1), n_workers=1, seed=0, show_progress=False)
    print('run: warnings mentioning "reach the estimator":', [str(m.message)[:60] for m in w if 'reach the estimator' in str(m.message)])
    print('run: any other small-sample/held-out warnings:', [str(m.message)[:80] for m in w if 'windows' in str(m.message)][:3])
