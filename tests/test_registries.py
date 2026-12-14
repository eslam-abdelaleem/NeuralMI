"""Each table of names in the code is the one list of its names.

The check of the settings (``ALLOWED_VALUES`` in ``neural_mi/validation.py``) limits nine settings to sets of
values. It reads the names of the critics, estimators, optimisers, schedulers and activations from their
tables, and the values of four more settings from constants beside the code that reads them. The names of
the encoders are the table of the library and the networks of torchvision. ``check_encoders`` reads both
(``tests/test_torchvision_encoder.py``). The
processors are the records of ``PROCESSORS``. These tests check that every name of a table passes the check and
that every value the check allows comes from a table. A name added to a table therefore needs no other edit to
be accepted.
"""
import pytest

from neural_mi.data.plan import resolve_stream
from neural_mi.data.processors import PROCESSORS
from neural_mi.defaults import NO_NORM_LAYER, PROCESSOR_DEFAULTS
from neural_mi.estimators import ESTIMATORS
from neural_mi.models.critics import CRITICS
from neural_mi.models.decoders import OUTPUT_ACTIVATIONS
from neural_mi.models.embeddings import ACTIVATIONS, NORM_LAYERS, POOLING_METHODS
from neural_mi.training.epochs import EPOCH_RULES
from neural_mi.training.optim import OPTIMIZERS, SCHEDULER_NAMES
from neural_mi.training.spectrum import WHITENING_METHODS
from neural_mi.training.split import SPLIT_MODES
from neural_mi.units import UNITS
from neural_mi.validation import ALLOWED_VALUES, ParameterValidator
from tests.call_factory import make_call

# Each setting whose values the check limits, with the tables of the code that hold the values, in the order
# in which the check lists them.
TABLES = {
    'critic': (CRITICS,),
    'estimator': (ESTIMATORS,),
    'optimizer': (OPTIMIZERS,),
    'scheduler': (SCHEDULER_NAMES,),
    'activation': (ACTIVATIONS,),
    'split_method': (SPLIT_MODES,),
    'units': (UNITS,),
    'norm_layer': (NO_NORM_LAYER, NORM_LAYERS),
    'embedding_whitening_method': (WHITENING_METHODS,),
    'epoch_selection_method': (EPOCH_RULES,),
    'pooling_method': (POOLING_METHODS,),
    'decoder_output_activation_x': (OUTPUT_ACTIVATIONS,),
    'decoder_output_activation_y': (OUTPUT_ACTIVATIONS,),
}


def names(key):
    return [name for table in TABLES[key] for name in table]


def test_every_limited_setting_reads_a_table():
    """A setting that the check limits to a set of values names the tables of its values in TABLES."""
    assert set(ALLOWED_VALUES) == set(TABLES)


@pytest.mark.parametrize('key', sorted(TABLES))
def test_the_check_allows_the_names_of_the_tables(key):
    """The check allows the names of the tables in their order. It allows None as well where a setting can be
    left unset."""
    assert [value for value in ALLOWED_VALUES[key] if value is not None] == names(key)


@pytest.mark.parametrize('key,name', [(key, name) for key in sorted(TABLES) for name in names(key)])
def test_every_name_of_a_table_passes_the_check(key, name):
    ParameterValidator(make_call(settings={key: name})).validate()


def test_every_processor_has_a_record():
    """The check reads the settings of a processor from PROCESSOR_DEFAULTS. Each processor there has a record,
    and the record reads the same entry."""
    assert set(PROCESSORS) == set(PROCESSOR_DEFAULTS)
    for name, processor in PROCESSORS.items():
        assert processor.settings is PROCESSOR_DEFAULTS[name]


@pytest.mark.parametrize('processor', sorted(PROCESSORS))
def test_every_processor_takes_its_own_settings(processor):
    """The settings of a processor resolve on a stream of its kind (data.plan.resolve_stream), and a setting that
    the processor does not take is refused with the message of its record."""
    stream = resolve_stream(None, None, processor, dict(PROCESSOR_DEFAULTS[processor]))
    assert stream.params == dict(PROCESSOR_DEFAULTS[processor])
    with pytest.raises(TypeError, match='has no setting `no_such_setting`'):
        resolve_stream(None, None, processor, {'no_such_setting': 1})


def test_the_two_forms_of_the_spike_processor_read_their_own_settings():
    """The settings of a form are the arguments of its class. A setting that only the other form reads is the
    one that the warning about unread settings names."""
    spike = PROCESSORS['spike']
    binned = spike.resolve({'window_size': 1.0, 'bin_size': 0.1})
    times = spike.resolve({'window_size': 1.0})
    assert spike.unread(binned) == ('max_spikes_per_window', 'padding_value', 'drop_bursty_neurons',
                                    'burst_factor', 'warn_window_start_spike_fraction_above',
                                    'start_pad_fraction')
    assert spike.unread(times) == ('convert_counts_to_rates',)
    assert PROCESSORS['continuous'].unread(PROCESSORS['continuous'].resolve({'window_size': 1.0})) == ()
