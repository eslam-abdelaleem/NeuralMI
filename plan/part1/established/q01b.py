import warnings, numpy as np
from neural_mi.data import create_dataset
from q01 import spikes
if __name__ == '__main__':
    for form in ('padded', 'binned'):
        for ns in (None, 20.0):
            p = {'window_size': 1.0, 'step_size': 1.0, 'drop_empty_windows': False, 'n_seconds': ns}
            if form == 'binned': p['bin_size'] = 0.1
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                ds = create_dataset(spikes(), spikes(1), processor_type_x='spike', processor_params_x=p,
                                    processor_type_y='spike', processor_params_y=p)
            print(form, 'n_seconds=', ns, 'windows', ds.x_data.shape[0], 'msgs', [str(m.message)[:40] for m in w if 'n_seconds' in str(m.message)])
