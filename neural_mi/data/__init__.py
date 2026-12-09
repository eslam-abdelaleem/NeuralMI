# neural_mi/data/__init__.py
"""This package contains modules for data processing and handling.

It provides `create_dataset`, the rows of any number of signals on the row plan that an estimate trains on, and
`build_offset_arrays`, the arrays that a spec of time offsets defines.
"""
from .create import create_dataset
from .dataset import RowsDataset
from .offsets import build_offset_arrays

__all__ = ['create_dataset', 'build_offset_arrays', 'RowsDataset']
