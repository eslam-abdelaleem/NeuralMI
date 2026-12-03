"""What a user sees today for one settings warning, with one, two and four workers.

Run on commit b712070 on 3 Dec 2026. The call has four tasks and a spike setting that the binned
form does not read. The warning is shown once in every case. With one worker no count follows.
With two workers a line says that it was raised 3 times, and with four workers 5 times. The count
is one for the calling process and one for each worker that built data, because the sets of
`data/handler.py` suppress the repeats inside one process only. Step W-07 of Part 2 uses this.
"""
import warnings, numpy as np
import neural_mi as nmi


def call(n_workers):
    rng = np.random.default_rng(0)
    x = [np.sort(rng.uniform(0, 20, 100)) for _ in range(3)]
    params = {'window_size': 1.0, 'bin_size': 0.1, 'max_spikes_per_window': 7}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.run(x, x[::-1], mode='sweep', sweep_grid={'run_id': [0, 1, 2, 3]},
                processing=nmi.Processing(x='spike', x_params=params, y='spike', y_params=params),
                model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                training=nmi.Training(n_epochs=1, patience=1),
                n_workers=n_workers, seed=0, show_progress=False)
    return [str(w.message)[:118] for w in caught if 'given but not used' in str(w.message)]


if __name__ == '__main__':
    for nw in (1, 2, 4):
        print(f'--- today, 4 tasks, n_workers={nw}:', flush=True)
        for m in call(nw):
            print('   ', m, flush=True)
