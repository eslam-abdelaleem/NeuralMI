API reference
=============

Configuration objects
---------------------

Every function is configured with grouped, typed dataclasses. The shared configs apply to every function. All are importable from ``neural_mi``, as in ``from neural_mi import Model, Training``. :doc:`PARAMETERS` describes every field with its default.

Shared configs:

.. autoclass:: neural_mi.Model
.. autoclass:: neural_mi.Training
.. autoclass:: neural_mi.Evaluation
.. autoclass:: neural_mi.Split
.. autoclass:: neural_mi.Estimator
.. autoclass:: neural_mi.Output
.. autoclass:: neural_mi.Preprocessing

The records of a signal:

.. autoclass:: neural_mi.Continuous
.. autoclass:: neural_mi.Spikes
.. autoclass:: neural_mi.Categorical

The steps:

.. autoclass:: neural_mi.Rigorous
.. autoclass:: neural_mi.Permutation

The functions
-------------

Functions for the standard information-theoretic quantities. Each names its quantity and returns a ``Results``. Every function takes the groups of settings and the arguments that :doc:`PARAMETERS` lists. None adds estimation logic of its own. All are importable from ``neural_mi``, as in ``from neural_mi import transfer_entropy``.

A window of a quantity (``history_window``, ``future_window``, ``half_window_x``) and the window of a call
(``window_size``) take a scalar or an iterable. An iterable runs every value, in
parallel across ``n_workers``, and returns one ``Results`` with a configuration
per value. ``rigorous=True`` extrapolates each repeat to infinite data.

The conditional quantities are chain-rule differences of larger estimates and
report an ``amplification_factor`` in ``result.dataframe``. :doc:`THEORY`
explains how to read it before quoting a small value.

.. autofunction:: neural_mi.mi
.. autofunction:: neural_mi.conditional_mi
.. autofunction:: neural_mi.interaction_information
.. autofunction:: neural_mi.active_information_storage
.. autofunction:: neural_mi.predictive_information
.. autofunction:: neural_mi.cross_predictive_information
.. autofunction:: neural_mi.transfer_entropy
.. autofunction:: neural_mi.conditional_transfer_entropy
.. autofunction:: neural_mi.mi_rate
.. autofunction:: neural_mi.instantaneous_exchange
.. autofunction:: neural_mi.directed_information_rate
.. autofunction:: neural_mi.offset_quantity
.. autofunction:: neural_mi.dimensionality
.. autofunction:: neural_mi.coding_precision

The ``Results`` object
----------------------

Every function of a quantity and every measurement returns a ``Results``.
``repeats`` holds one row per repeat, ``dataframe`` one row per configuration and
axis value, ``estimate`` the headline when there is exactly one such row,
``details`` the structured diagnostics of each configuration, and ``settings`` the
full configuration of the call. :doc:`USING` describes each field.

.. autoclass:: neural_mi.Results
   :members:
   :show-inheritance:

Saved models are reloaded with ``extract_embeddings``.

.. autofunction:: neural_mi.extract_embeddings

Data (``data``)
---------------

The rows of signals on the row plan of an estimate, and the arrays of a spec of time offsets.

.. automodule:: neural_mi.data
   :members:

Data generation (``generators``)
--------------------------------

Synthetic data for testing estimators and validating models. Every generator
reports the quantity an estimate should be checked against, whether that is a
mutual information or a lag.

.. automodule:: neural_mi.generators
   :members:
   :undoc-members:

Preprocessing, estimators and models (``preprocessing``, ``estimators``, ``models``)
-------------------------------------------------------------------------------------

The transforms of a stream before rows are built from it, the estimators of MI and the networks.

.. automodule:: neural_mi.preprocessing
   :members:

.. automodule:: neural_mi.estimators
   :members:

.. automodule:: neural_mi.models
   :members:

Visualisation (``visualize``)
-----------------------------

The functions behind ``Results.plot()`` and ``Results.animate()``, each also
callable on its own.

.. automodule:: neural_mi.visualize
   :members:
   :undoc-members:

Logging
-------

These functions set the library's logging level and group repeated warnings.

.. autodata:: neural_mi.logger
.. autofunction:: neural_mi.set_verbosity
.. autofunction:: neural_mi.grouped_warnings

Exceptions
----------

The library's own exceptions, all derived from ``NeuralMIError``, and ``CombinationWarning``
for the warnings about a quantity combined from several estimates.

.. autoclass:: neural_mi.NeuralMIError
.. autoclass:: neural_mi.DataShapeError
.. autoclass:: neural_mi.InsufficientDataError
.. autoclass:: neural_mi.TrainingError
.. autoclass:: neural_mi.TrainingFailedWarning
.. autoclass:: neural_mi.CombinationWarning