"""E-05 h1: the rows that the terms of mi_rate train on when a stride of 3 thins them and they shift.

Run from the root of a checkout. It prints the number of rows of the dataset of each training task.

On the commit before E-05 h1 (f8ed3cb): {'rows_of_each_task': [897]}
After E-05 h1:                          {'rows_of_each_task': [299]}

mi_rate with h=2 is conditional MI. Its rows are built at every step so that they can shift, and a task is to
keep one in every stride. Before E-05 h1 the plan of the conditional rows had no phases, so every task trained
on all 897 rows and the stride had no effect. After it the plan carries the phases, and a task keeps 299 rows.
"""
import numpy as np
import torch
import neural_mi as nmi
from neural_mi.analysis import task as task_module


def main():
    torch.set_num_threads(1)
    seen = []
    real = task_module.TermRows.dataset

    def spy(self, *args, **kwargs):
        dataset = real(self, *args, **kwargs)
        seen.append(len(dataset))
        return dataset
    task_module.TermRows.dataset = spy
    rng = np.random.default_rng(0)
    x = rng.standard_normal((900, 1)).astype(np.float32)
    y = (np.roll(x, 1, axis=0) + rng.standard_normal((900, 1))).astype(np.float32)
    nmi.mi_rate(x, y, h=2, half_width=1, stride=3, seed=0, show_progress=False, verbose=False,
                model=nmi.Model(embedding_dim=4, hidden_dim=16),
                training=nmi.Training(n_epochs=2, batch_size=64, shift_windows=True))
    print({'rows_of_each_task': sorted(set(seen))})


if __name__ == '__main__':
    main()
