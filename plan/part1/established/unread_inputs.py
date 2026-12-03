"""How the library treats inputs that a spike stream cannot use: which are refused, which are reported."""
import warnings
import numpy as np
import neural_mi as nmi

def call(label, x_data, y_data, **proc):
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = nmi.run(x_data, y_data, processing=nmi.Processing(**proc), training=nmi.Training(n_epochs=1, patience=1),
                        model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1), seed=0, verbose=False, show_progress=False)
        said = sorted({str(c.message)[:150] for c in caught if any(k in str(c.message) for k in ('spike', 'Spike', 'time vector', 'no effect', 'not used', 'ignored'))})
        print(f"{label:58s} runs, mi={r.dataframe['mi_mean'].iloc[0]:.4f} | {said if said else 'no message about it'}")
    except Exception as e:
        print(f"{label:58s} REFUSED {type(e).__name__}: {str(e)[:210]}")

def main():
    rng = np.random.default_rng(0)
    spikes = [np.sort(rng.uniform(0, 60, 500)) for _ in range(3)]
    spikes2 = [np.sort(rng.uniform(0, 60, 500)) for _ in range(2)]
    t = np.arange(600) * 0.1
    sp = {'window_size': 1.0}
    call('1 spike X, nothing extra', spikes, spikes2, x='spike', x_params=sp, y='spike', y_params=sp)
    call('2 spike X with a time vector (B-20)', spikes, spikes2, x='spike', x_params=sp, y='spike', y_params=sp, x_time=t)
    call('3 spike X with sample_rate in its settings (B-02)', spikes, spikes2, x='spike', x_params={**sp, 'sample_rate': 100.0}, y='spike', y_params=sp)
    call('4 spike X with a setting of the other form (B-17)', spikes, spikes2, x='spike', x_params={**sp, 'normalize_bins': True}, y='spike', y_params=sp)
    call('5 spike X with an unknown setting', spikes, spikes2, x='spike', x_params={**sp, 'no_such_setting': 1}, y='spike', y_params=sp)
    raster = (rng.uniform(size=(600, 3)) < 0.1).astype(float)
    call('6 a 0/1 raster given as spike X, with a time vector', raster, spikes2, x='spike', x_params=sp, y='spike', y_params=sp, x_time=t)
    call('7 a 0/1 raster given as spike X, no time vector', raster, spikes2, x='spike', x_params=sp, y='spike', y_params=sp)
    cont = rng.standard_normal((600, 2))
    call('8 continuous X with a time vector of the wrong length', cont, spikes2, x='continuous', x_params=sp, y='spike', y_params=sp, x_time=t[:500])
    call('9 no processor on X and Y, with a time vector', cont, cont.copy(), x_time=t)

if __name__ == '__main__':
    main()
