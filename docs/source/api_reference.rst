API reference
=============

Configuration objects
---------------------

Every function is configured with grouped, typed dataclasses. The shared configs apply to every function. All are importable from ``neural_mi``, as in ``from neural_mi import Model, Training``. :doc:`PARAMETERS` describes every field with its default.

Shared configs:

.. autoclass:: neural_mi.Model
.. autoclass:: neural_mi.Training
.. autoclass:: neural_mi.Split
.. autoclass:: neural_mi.Estimator
.. autoclass:: neural_mi.Output

The records of a signal:

.. autoclass:: neural_mi.Continuous
.. autoclass:: neural_mi.Spikes
.. autoclass:: neural_mi.Categorical

The steps:

.. autoclass:: neural_mi.Rigorous
.. autoclass:: neural_mi.Permutation

Named quantities (``quantities``)
---------------------------------

Functions for the standard information-theoretic quantities. Each names its quantity and returns a ``Results``. Every function takes the groups of settings and the arguments that :doc:`PARAMETERS` lists. None adds estimation logic of its own. All are importable from ``neural_mi``, as in ``from neural_mi import transfer_entropy``.

A window of a quantity (``history_window``, ``future_window``, ``half_width``) and the window of a call
(``window_size``) take a scalar or an iterable. An iterable runs every value, in
parallel across ``n_workers``, and returns one ``Results`` with a configuration
per value. ``rigorous=True`` extrapolates each repeat to infinite data.

The conditional quantities are chain-rule differences of larger estimates and
report an ``amplification_factor`` in ``result.dataframe``. :doc:`THEORY`
explains how to read it before quoting a small value.

.. automodule:: neural_mi.quantities
   :members:
   :undoc-members:

The ``Results`` object
----------------------

Every function of a quantity and every measurement returns a ``Results``.
``runs`` holds one row per repeat, ``dataframe`` one row per configuration and
axis value, ``mi_estimate`` the headline when there is exactly one such row,
``details`` the structured diagnostics of each configuration, and ``params`` the
full configuration of the call. :doc:`USING` describes each field.

.. autoclass:: neural_mi.results.Results
   :members:
   :show-inheritance:

Saved models are reloaded with ``extract_embeddings``.

.. autofunction:: neural_mi.extract_embeddings

Data generation (``generators``)
--------------------------------

Synthetic data for testing estimators and validating models. Every generator
reports the quantity an estimate should be checked against, whether that is a
mutual information or a lag.

.. automodule:: neural_mi.generators
   :members:
   :undoc-members:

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

.. autofunction:: neural_mi.messages.set_verbosity
.. autofunction:: neural_mi.repeats.grouped_warnings

Exceptions
----------

The library's own exceptions, all derived from ``NeuralMIError``, and ``CombinationWarning``
for the warnings about a quantity combined from several estimates.

.. automodule:: neural_mi.exceptions
   :members:
   :undoc-members: