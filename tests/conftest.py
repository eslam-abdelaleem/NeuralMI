# tests/conftest.py
"""One thread for each process of a parallel run.

``pytest.ini`` runs the tests in several processes at once (pytest-xdist). Torch and the libraries behind NumPy start
one thread for each core in every process, so the processes would slow each other down. Each process therefore gets one
thread. A run in a single process (``pytest -n0``) keeps its threads.
"""
import os

if os.environ.get('PYTEST_XDIST_WORKER'):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    import torch
    torch.set_num_threads(1)
