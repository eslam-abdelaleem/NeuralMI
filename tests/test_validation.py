# tests/test_validation.py
import pytest
import numpy as np
import neural_mi as nmi
from neural_mi import Training, Estimator, Rigorous
from neural_mi.validation import ParameterValidator, DataValidator, check_values
from neural_mi.exceptions import DataShapeError
from tests.call_factory import make_call

def test_param_validator_success():
    ParameterValidator(make_call(settings={"max_epochs": 1}, streams={'x': ('continuous', {})})).validate()

def test_data_validator_success():
    x = np.random.randn(5, 100)
    DataValidator(x, x, processor_x='continuous', processor_y='continuous').validate()

def test_data_validator_wrong_shape():
    x = np.random.randn(100) # Should be 2D or 3D
    with pytest.raises(DataShapeError):
        DataValidator(x, x, processor_x='continuous', processor_y='continuous').validate()

def test_a_stream_with_a_value_that_is_not_finite_is_refused():
    from neural_mi.data.plan import Stream
    from neural_mi.data.check import refuse_values_that_are_not_finite
    x = np.random.randn(5, 100)
    x[2, 5] = np.nan
    x[3, 7] = np.inf
    with pytest.raises(ValueError, match=r"`x` holds 2 values that are NaN or infinite, in channels \[5, 7\]"):
        refuse_values_that_are_not_finite({'x': Stream(x, processor='continuous')})

def test_the_check_of_values_refuses_a_wrong_type_and_a_value_out_of_bounds():
    """The one check of the values of a call (validation.check_values) refuses a value of a type that the setting
    does not take with a TypeError and a value out of its bounds with a ValueError."""
    with pytest.raises(TypeError, match=r"nmi.Training\(max_epochs=...\) must be a whole number of at least 1. It is '5'."):
        check_values(settings={"max_epochs": "5"})
    with pytest.raises(ValueError, match=r"nmi.Training\(max_epochs=...\) must be a whole number of at least 1. It is 0."):
        check_values(settings={"max_epochs": 0})

def test_a_sweep_without_a_grid_runs_one_estimate():
    """A sweep needs no grid. Without one it is a single estimate."""
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 2)).astype(np.float32)
    result = nmi.mi(x, x + rng.standard_normal((200, 2)).astype(np.float32),
                    model=nmi.Model(embedding_dim=4, hidden_dim=8), training=nmi.Training(max_epochs=1),
                    show_progress=False, verbose=False)
    assert len(result.repeats) == 1

def test_data_validator_spike_data_errors():
    with pytest.raises(ValueError, match="`x` holds no data"):
        DataValidator([], None, processor_x="spike", processor_y="spike").validate()
    
    with pytest.raises(TypeError, match="must be a 1D np.ndarray"):
        DataValidator([np.array([[1],[2]])], None, processor_x="spike", processor_y="spike").validate()

def test_data_validator_non_numeric_continuous_data():
    x = np.array([['a'], ['b'], ['c']])
    with pytest.raises(TypeError):
        DataValidator(x, x, 'continuous', 'continuous').validate()

def test_data_validator_categorical_success():
    x = np.random.randint(0, 3, size=(2, 100))
    DataValidator(x, x, processor_x='categorical', processor_y='categorical').validate()

def test_data_validator_categorical_non_integer_passes_validation():
    """Non-integer numeric data for the categorical processor is not a
    DataValidator error -- CategoricalWindowDataset relabels it to integer
    category codes automatically (and warns when it does; see
    tests/test_data_processors.py for that behavior)."""
    x = np.random.rand(2, 100)
    DataValidator(x, x, processor_x='categorical', processor_y='categorical').validate()

def test_data_validator_categorical_rejects_non_numeric():
    x = np.array([['a'] * 100, ['b'] * 100])
    with pytest.raises(TypeError, match="must contain numeric data"):
        DataValidator(x, x, processor_x='categorical', processor_y='categorical').validate()

def test_data_validator_numeric_list_passes_continuous_validation():
    """A plain Python list of numeric values (documented as an accepted
    x_data/y_data type by the call) must not crash: lists have no .dtype
    attribute, so the numeric check must convert first rather than access
    data.dtype directly (that raised an unrelated AttributeError)."""
    x = [[float(i)] for i in range(10)]
    DataValidator(x, x, processor_x='continuous', processor_y='continuous').validate()

def test_data_validator_non_numeric_list_raises_clean_type_error():
    x = [['a'], ['b'], ['c']]
    with pytest.raises(TypeError, match="must contain numeric data"):
        DataValidator(x, x, processor_x='continuous', processor_y='continuous').validate()


# --- Integration-level validation tests (through a public function) ---

@pytest.fixture
def small_data():
    x = np.random.randn(50, 1).astype(np.float32)
    y = np.random.randn(50, 1).astype(np.float32)
    return x, y


def test_run_rejects_unknown_config_field(small_data):
    x, y = small_data
    with pytest.raises(TypeError, match=r"nmi\.Model\(\) has no setting `typo_param`"):
        nmi.mi(x, y, model=nmi.Model(typo_param=10), n_workers=1)


def test_run_validates_types(small_data):
    x, y = small_data
    with pytest.raises(TypeError, match=r"nmi.Training\(max_epochs=...\) must be a whole number"):
        nmi.mi(x, y, training=nmi.Training(max_epochs='50'), n_workers=1)


def test_run_validates_min_values(small_data):
    x, y = small_data
    with pytest.raises(ValueError, match=r"nmi.Training\(batch_size=...\) must be a whole number of at least 2"):
        nmi.mi(x, y, training=nmi.Training(max_epochs=1, batch_size=1), n_workers=1)


def test_run_detects_invalid_choice_values(small_data):
    x, y = small_data
    with pytest.raises(ValueError, match=r"nmi.Model\(critic=...\) must be one of 'separable', 'hybrid' or 'concat'. It is 'bla'."):
        nmi.mi(x, y, model=nmi.Model(critic='bla'), n_workers=1)


def test_a_record_refuses_a_setting_that_it_does_not_have(small_data):
    x, _ = small_data
    with pytest.raises(TypeError, match=r"nmi.Continuous\(\) has no setting `invalid_param`"):
        nmi.Continuous(x, invalid_param=5)


def test_validator_apply_defaults_logic():
    call = make_call(settings={'max_epochs': 10})
    ParameterValidator(call).apply_defaults()
    bp = call.settings
    assert bp['n_layers'] == 2
    assert bp['embedding_dim'] == 64
    assert bp['hidden_dim'] == 64
    assert bp['max_epochs'] == 10  # Existing value not overwritten


def test_a_call_logs_its_defaults_at_the_debug_level(small_data, caplog):
    """Each setting that a call leaves unset gets one line at the debug level, whatever the argument verbose
    says."""
    x, y = small_data
    with caplog.at_level('DEBUG', logger='neural_mi'):
        result = nmi.mi(x, y, training=nmi.Training(max_epochs=2, batch_size=16), n_workers=1)
    lines = [record for record in caplog.records if 'is not set, so the call uses its default' in record.getMessage()]
    assert "Model(n_layers=...) is not set, so the call uses its default 2" in caplog.text
    assert "Model(embedding_dim=...) is not set, so the call uses its default 64" in caplog.text
    assert {record.levelname for record in lines} == {'DEBUG'}
    assert result.estimate is not None


def test_verbose_shows_no_line_of_a_default(small_data, caplog):
    """verbose=True shows the lines of the info level. The lines of the defaults are not among them."""
    x, y = small_data
    with caplog.at_level('INFO', logger='neural_mi'):
        nmi.mi(x, y, training=nmi.Training(max_epochs=1, batch_size=16), verbose=True, n_workers=1)
    assert 'is not set, so the call uses its default' not in caplog.text


def test_run_preserves_optimizer_params(small_data):
    """Dict params carried on a config survive into the resolved settings of the result."""
    x, y = small_data
    result = nmi.mi(
        x, y,
        training=Training(max_epochs=1, batch_size=16,
                                optimizer_params={'weight_decay': 1e-2}),
        n_workers=1)
    assert result.settings['optimizer_params'] == {'weight_decay': 1e-2}


def test_run_preserves_the_options_of_the_estimator(small_data):
    x, y = small_data
    result = nmi.mi(
        x, y, estimator=Estimator('smile', clip=5.0),
        training=Training(max_epochs=1, batch_size=16), n_workers=1)
    assert result.settings['clip'] == 5.0


def test_run_preserves_scheduler_params(small_data):
    x, y = small_data
    result = nmi.mi(
        x, y,
        training=Training(max_epochs=1, batch_size=16,
                                scheduler='step', scheduler_params={'gamma': 0.5}),
        n_workers=1)
    assert result.settings['scheduler_params'] == {'gamma': 0.5}


def test_run_rejects_bool_for_int_param(small_data):
    """bool is an int subclass in Python; max_epochs=True must not silently validate."""
    x, y = small_data
    with pytest.raises(TypeError, match=r"nmi.Training\(max_epochs=...\) must be a whole number"):
        nmi.mi(x, y, training=Training(max_epochs=True), n_workers=1)


def test_run_validates_the_settings_of_the_correction(small_data):
    """The settings of the rigorous correction (Rigorous(...)) are type-checked like the settings of an analysis."""
    x, y = small_data
    with pytest.raises(TypeError, match="warn_residual_above"):
        nmi.mi(x, y, rigorous=Rigorous(warn_residual_above='bad'), training=Training(max_epochs=1), n_workers=1)


def test_run_refuses_a_config_it_does_not_take(small_data):
    x, y = small_data
    with pytest.raises(TypeError, match="sweep"):
        nmi.mi(x, y, sweep_grid={'embedding_dim': [4, 8]}, sweep={'max_samples_per_task': 10},
               training=Training(max_epochs=1), n_workers=1)


def test_a_missing_required_setting_names_its_function():
    """A setting that an analysis needs and the record of a call leaves out is refused with the function that
    takes it."""
    with pytest.raises(ValueError, match=r"coding_precision\(\) needs corruption_levels"):
        ParameterValidator(make_call(analysis='coding_precision')).validate()


def test_the_defaults_of_the_analysis_and_of_the_correction_are_filled():
    """apply_defaults fills the settings of the analysis from its declaration and those of the correction from
    RIGOROUS_SETTINGS."""
    from neural_mi.defaults import rigorous_settings
    call = make_call(analysis='pairwise', analysis_settings={}, rigorous={'min_fit_points': 3})
    ParameterValidator(call).apply_defaults()
    assert call.analysis_settings == {'pairs': None}
    assert call.rigorous == rigorous_settings({'min_fit_points': 3})


# The settings that an estimator without a network cannot read, and the one check of values that are not finite.

def test_an_estimator_without_a_network_warns_about_the_settings_of_output():
    """KSG trains no network, so it returns no embeddings and saves no network. The units of the result are read."""
    import warnings
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 2))
    y = x + rng.normal(size=(300, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        nmi.mi(x, y, estimator=Estimator('ksg'), output=nmi.Output(return_embeddings=True, units='nats'),
               show_progress=False)
    unread = [str(w.message) for w in caught if 'have no effect in this call' in str(w.message)]
    assert unread and 'Output(return_embeddings=...)' in unread[0] and 'units' not in unread[0]


def _with_one_value_that_is_not_finite(shape, channel, value=np.nan, seed=0):
    data = np.random.default_rng(seed).normal(size=shape)
    data[5, channel] = value
    return data


_NET = dict(model=nmi.Model(hidden_dim=8, embedding_dim=4, n_layers=1), training=Training(max_epochs=1),
            show_progress=False, seed=0)
_X, _Y = np.random.default_rng(1).normal(size=(400, 2)), np.random.default_rng(2).normal(size=(400, 1))
_SPIKES = [np.sort(np.random.default_rng(3).uniform(0, 4, 60)) for _ in range(2)]
_PATHS = {
    'rows as given': (lambda: nmi.mi(_with_one_value_that_is_not_finite((400, 2), 1), _Y, **_NET), '`x`', 1, 'value'),
    'a window': (lambda: nmi.mi(_with_one_value_that_is_not_finite((400, 2), 0, np.inf), _Y, window_size=1, **_NET),
                 '`x`', 0, 'value'),
    'KSG': (lambda: nmi.mi(_with_one_value_that_is_not_finite((400, 2), 1), _Y, estimator=Estimator('ksg'),
                           show_progress=False), '`x`', 1, 'value'),
    'the conditioning signal': (lambda: nmi.conditional_mi(_X, _Y, given=_with_one_value_that_is_not_finite((400, 1), 0),
                                                           **_NET), '`given`', 0, 'value'),
    'a source': (lambda: nmi.transfer_entropy(source=_with_one_value_that_is_not_finite((400, 2), 1), target=_Y,
                                              history_window=2, **_NET), '`source`', 1, 'value'),
    'a named stream': (lambda: nmi.custom_quantity({'A': _X, 'B': _Y, 'C': _with_one_value_that_is_not_finite((400, 1), 0)},
                                                   {'A': [('A', -1)], 'B': [('B', 0)], 'C': [('C', -1)]}, **_NET),
                       '`C`', 0, 'value'),
    'spike times': (lambda: nmi.mi(nmi.Spikes([_SPIKES[0], np.r_[_SPIKES[1][:4], np.nan, _SPIKES[1][5:]]]),
                                   nmi.Spikes(_SPIKES), window_size=0.2, **_NET), '`x`', 1, 'spike time'),
    'labels': (lambda: nmi.mi(nmi.Categorical(_with_one_value_that_is_not_finite((400, 1), 0)), _Y, window_size=1,
                              **_NET), '`x`', 0, 'value'),
    'the rows of create_dataset': (lambda: nmi.data.create_dataset(_with_one_value_that_is_not_finite((400, 2), 1), _Y,
                                                                   window_size=1), '`x`', 1, 'value'),
    'data of objects': (lambda: nmi.mi(_with_one_value_that_is_not_finite((400, 2), 1).astype(object), _Y,
                                       estimator=Estimator('ksg'), show_progress=False), '`x`', 1, 'value'),
    'the pairs of one recording': (lambda: nmi.transfer_entropy(_with_one_value_that_is_not_finite((400, 2), 1),
                                                                history_window=2, pairwise=True,
                                                                estimator=Estimator('ksg'), show_progress=False),
                                   '`x`', 1, 'value'),
}


@pytest.mark.parametrize('path', sorted(_PATHS))
def test_a_value_that_is_not_finite_is_refused_on_every_path(path):
    """One check before any work refuses NaN and infinity in every kind of signal and on every path, with the
    argument, the count and the channel."""
    call, name, channel, kind = _PATHS[path]
    with pytest.raises(ValueError, match=f"{name} holds 1 {kind} that is NaN or infinite, in channel {channel}"):
        call()


def test_a_value_that_an_interpolation_or_a_transform_makes_is_refused():
    """The values that a function of the user for interpolation_method returns, and those that a transform of
    the preprocessing makes, are refused where they arise."""
    def interpolation_with_a_nan(stamps, values, targets):
        out = np.interp(targets, stamps, values[:, 0])[:, None].repeat(values.shape[1], 1)
        out[0, 0] = np.nan
        return out

    class TransformWithANan(nmi.transforms.Transform):
        domain = 'channel'

        def fit(self, x):
            return self

        def transform(self, x):
            x = np.array(x, dtype=float)
            x[0, 0] = np.nan
            return x

    with pytest.raises(ValueError, match="interpolation_method=.*returned 1 value that is NaN or infinite"):
        nmi.mi(nmi.Continuous(_X, interpolation_method=interpolation_with_a_nan), nmi.Continuous(_Y), window_size=2,
               **_NET)
    with pytest.raises(ValueError, match="After its preprocessing, `x` holds 1 value that is NaN or infinite"):
        nmi.mi(_X, _Y, preprocessing=nmi.Preprocessing(channel_transform=TransformWithANan()), **_NET)


def test_the_count_reads_parts_that_form_no_single_array():
    """The two parts of the rows of a joint term have different shapes. Each part is counted on its own."""
    import torch
    from neural_mi.data.arrays import not_finite
    first, second = torch.zeros(5, 2, 3), torch.zeros(5, 1, 3)
    second[1, 0, 2] = float('inf')
    assert not_finite((first, second)) == (1, [0])


_ROWS = {name: np.random.default_rng(seed).normal(size=(400, 2)) for name, seed in (('x', 11), ('y', 12), ('z', 13))}
_DIRECT = {
    'ksg_mi': (nmi.estimators.ksg_mi, ('x', 'y'), [dict(gaussianize=True), dict(gaussianize=False),
                                                    dict(exclusion_window=0), dict(gaussianize=False, exclusion_window=0)]),
    'ksg_cmi': (nmi.estimators.ksg_cmi, ('x', 'y', 'z'), [dict(gaussianize=True), dict(gaussianize=False)]),
    'gaussian_mi': (nmi.estimators.gaussian_mi, ('x', 'y'), [dict()]),
    'gaussian_cmi': (nmi.estimators.gaussian_cmi, ('x', 'y', 'z'), [dict()]),
}


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('function', sorted(_DIRECT))
def test_a_direct_call_of_an_estimator_refuses_a_value_that_is_not_finite(function, value):
    """A direct call of an estimator without a network refuses rows with a value that is NaN or infinite in each of
    its arguments, as a call of the library refuses such a signal. The message gives the argument, the count and the
    channel. Both values of gaussianize and both kinds of exclusion_window give the refusal."""
    import warnings
    fn, arguments, settings = _DIRECT[function]
    for bad in arguments:
        rows = [_ROWS[name].copy() for name in arguments]
        rows[arguments.index(bad)][7, 1] = value
        for options in settings:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                with pytest.raises(ValueError) as stopped:
                    fn(*rows, **options)
            assert str(stopped.value) == (f"`{bad}` holds 1 value that is NaN or infinite, in channel 1. Remove or fill "
                                          f"each such value before the call.")
            assert not caught


def test_the_refusal_of_a_direct_call_reads_every_form_of_rows():
    """The rows of a direct call are an array, a tensor or a list, of samples or of windows. The refusal counts the
    values and names the channels on the second axis."""
    import torch
    from neural_mi.estimators import gaussian_mi, ksg_cmi, ksg_mi
    x, y = _ROWS['x'], _ROWS['y'].copy()
    y[[7, 8, 300], [0, 1, 1]] = np.nan, np.inf, np.nan
    message = "`y` holds 3 values that are NaN or infinite, in channels \\[0, 1\\]"
    for rows in (y, torch.tensor(y), y.tolist(), y.astype(np.float32)):
        for call in (lambda: ksg_mi(x, rows), lambda: gaussian_mi(x, rows), lambda: ksg_cmi(x, rows, _ROWS['z'])):
            with pytest.raises(ValueError, match=message):
                call()
    windows = np.random.default_rng(14).normal(size=(400, 3, 4))
    windows[100, 2, 1] = np.nan
    with pytest.raises(ValueError, match="`x` holds 1 value that is NaN or infinite, in channel 2"):
        ksg_mi(windows, x)
    with pytest.raises(ValueError, match="`y` holds 1 value that is NaN or infinite, in channel 2"):
        gaussian_mi(x, windows)
    with pytest.raises(ValueError, match="`x` holds 800 values that are NaN or infinite, in channels \\[0, 1\\]"):
        ksg_mi(np.full((400, 2), np.nan), x)


def test_a_direct_call_computes_in_64_bits_and_a_call_passes_rows_of_32_bits():
    """A value beyond the range of 32 bits is infinite in the rows of a call, so a call refuses it. A direct call of
    an estimator computes in 64 bits. The value is a finite number there, so the direct call reads it. Rows of
    integers have no such value."""
    from neural_mi.data.arrays import not_finite
    from neural_mi.estimators import gaussian_mi, ksg_mi
    x, y = _ROWS['x'], _ROWS['y'].copy()
    y[7, 1] = 1e39
    assert not_finite(y) == (1, [1]) and not_finite(y, in_single_precision=False) == (0, [])
    assert np.isfinite(ksg_mi(x, y, exclusion_window=0)) and np.isfinite(gaussian_mi(x, y))
    with pytest.raises(ValueError, match="`y` holds 1 value that is NaN or infinite, in channel 1"):
        nmi.mi(x, y, estimator=Estimator('gaussian'), show_progress=False)
    whole = (100 * x).astype(int)
    assert not_finite(whole, in_single_precision=False) == (0, [])
    assert np.isfinite(gaussian_mi(whole, (100 * _ROWS['y']).astype(int)))


def test_a_padding_value_that_is_not_finite_is_refused():
    """The value of an empty slot of a spike window reaches the rows, so it is checked as a value of a signal."""
    spikes = [np.sort(np.random.default_rng(4).uniform(0, 4, 60)) for _ in range(2)]
    for value in (float('nan'), float('inf')):
        with pytest.raises(ValueError, match=r"nmi\.Spikes\(padding_value=\.\.\.\) of `x` must be a finite number"):
            nmi.mi(nmi.Spikes(spikes, padding_value=value), nmi.Spikes(spikes), window_size=0.2, **_NET)


def test_the_path_of_a_saved_network_is_checked_only_where_a_network_trains(tmp_path):
    """KSG trains no network and writes none, so it does not check the path. A file that exists and that the
    process may not write to is refused before any training."""
    import os
    import stat
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nmi.mi(_X, _Y, estimator=Estimator('ksg'), output=nmi.Output(save_best_model_path='/nonexistent_dir/x.pt'),
               show_progress=False)
    read_only = tmp_path / 'net.pt'
    read_only.write_text('')
    os.chmod(read_only, stat.S_IREAD)
    try:
        with pytest.raises(ValueError, match="The file exists and this process may not write to it"):
            nmi.mi(_X, _Y, output=nmi.Output(save_best_model_path=str(read_only)), **_NET)
    finally:
        os.chmod(read_only, stat.S_IREAD | stat.S_IWRITE)
