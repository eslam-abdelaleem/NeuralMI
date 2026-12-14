# tests/call_factory.py
"""Records of a call (:class:`neural_mi.engine.Call`) with chosen fields, for the tests of the checks that read a
record.

A call of :func:`neural_mi.run` builds its record with :func:`neural_mi.engine.resolve_call`. These records skip
that function, so that a test can give the checks settings that no config passes on.
"""
from collections import OrderedDict

from neural_mi.analysis.quantity import QUANTITIES
from neural_mi.engine import Call


def make_call(analysis='estimate', settings=None, streams=None, analysis_settings=None, rigorous=None, **fields):
    """A record of a call of ``analysis`` with the given base settings, streams as ``{name: (processor,
    parameters)}``, settings of the analysis and settings of the rigorous correction. Every other field is empty,
    and ``fields`` sets any field by its name."""
    entries = OrderedDict((name, {'data': None, 'processor': processor, 'params': params, 'time': None})
                          for name, (processor, params) in (streams or {}).items())
    record = dict(analysis=analysis, quantity=QUANTITIES['mi'], quantity_parameters={}, quantity_named=False, several_terms=False,
                  settings=dict(settings or {}), set_by_caller=frozenset(settings or {}),
                  analysis_settings=dict(analysis_settings or {}), rigorous=rigorous, permutation=None, grid={},
                  streams=entries, preprocessing=None, labels={}, n_workers=1, seed=0, verbose=None,
                  show_progress=False, device=None, warn_networks_above=100)
    record.update(fields)
    return Call(**record)
