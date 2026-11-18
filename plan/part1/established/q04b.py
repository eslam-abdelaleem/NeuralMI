import warnings
import neural_mi as nmi
from neural_mi.config import Processing, Training, Model
from q04 import spikes
if __name__ == '__main__':
    x, y = spikes(0), spikes(1)
    p = {'window_size': 1.0, 'step_size': 1.0, 'n_seconds': 300.0}
    for shift in (True, False):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            nmi.run(x, y, mode='estimate', processing=Processing(x='spike', x_params=p, y='spike', y_params=p),
                    training=Training(n_epochs=1, patience=1, shift_windows=shift, batch_size=16),
                    model=Model(hidden_dim=8, embedding_dim=4, n_layers=1), n_workers=1, seed=0, show_progress=False)
        print('shift_windows=', shift, [str(m.message)[:50] for m in w if 'reach the estimator' in str(m.message)] or 'NO small-sample warning')
