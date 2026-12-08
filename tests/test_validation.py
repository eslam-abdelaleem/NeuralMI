# tests/test_validation.py
import pytest
import numpy as np
import neural_mi as nmi
from neural_mi import Training, Estimator, Processing, Rigorous
from neural_mi.validation import ParameterValidator, DataValidator
from neural_mi.exceptions import DataShapeError
from tests.call_factory import make_call

def test_param_validator_success():
    ParameterValidator(make_call(settings={"n_epochs": 1}, streams={'x': ('continuous', {})})).validate()

def test_data_validator_success():
    x = np.random.randn(5, 100)
    DataValidator(x, x, processor_type_x='continuous', processor_type_y='continuous').validate()

def test_data_validator_wrong_shape():
    x = np.random.randn(100) # Should be 2D or 3D
    with pytest.raises(DataShapeError):
        DataValidator(x, x, processor_type_x='continuous', processor_type_y='continuous').validate()

def test_data_validator_contains_nan():
    x = np.random.randn(5, 100)
    x[2, 5] = np.nan
    with pytest.raises(ValueError, match="contains NaN"):
        DataValidator(x, x, processor_type_x='continuous', processor_type_y='continuous').validate()

def test_param_validator_invalid_types():
    with pytest.raises(TypeError):
        ParameterValidator(make_call(settings={"n_epochs": "5"})).validate()

def test_param_validator_invalid_values():
    with pytest.raises(ValueError):
        ParameterValidator(make_call(settings={"n_epochs": 0})).validate()

def test_a_sweep_without_a_grid_runs_one_estimate():
    """A sweep needs no grid. Without one it is a single estimate."""
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 2)).astype(np.float32)
    result = nmi.run(x, x + rng.standard_normal((200, 2)).astype(np.float32), model=nmi.Model(embedding_dim=4, hidden_dim=8), training=nmi.Training(n_epochs=1),
                     show_progress=False, verbose=False)
    assert len(result.runs) == 1

def test_data_validator_spike_data_errors():
    with pytest.raises(TypeError, match="must be a non-empty list"):
        DataValidator([], None, processor_type_x="spike", processor_type_y="spike").validate()
    
    with pytest.raises(TypeError, match="must be a 1D np.ndarray"):
        DataValidator([np.array([[1],[2]])], None, processor_type_x="spike", processor_type_y="spike").validate()

def test_data_validator_non_numeric_continuous_data():
    x = np.array([['a'], ['b'], ['c']])
    with pytest.raises(TypeError):
        DataValidator(x, x, 'continuous', 'continuous').validate()

def test_data_validator_categorical_success():
    x = np.random.randint(0, 3, size=(2, 100))
    DataValidator(x, x, processor_type_x='categorical', processor_type_y='categorical').validate()

def test_data_validator_categorical_non_integer_passes_validation():
    """Non-integer numeric data for the categorical processor is not a
    DataValidator error -- CategoricalWindowDataset relabels it to integer
    category codes automatically (and warns when it does; see
    tests/test_data_processors.py for that behavior)."""
    x = np.random.rand(2, 100)
    DataValidator(x, x, processor_type_x='categorical', processor_type_y='categorical').validate()

def test_data_validator_categorical_rejects_non_numeric():
    x = np.array([['a'] * 100, ['b'] * 100])
    with pytest.raises(TypeError, match="must contain numeric data"):
        DataValidator(x, x, processor_type_x='categorical', processor_type_y='categorical').validate()

def test_data_validator_numeric_list_passes_continuous_validation():
    """A plain Python list of numeric values (documented as an accepted
    x_data/y_data type by run()) must not crash: lists have no .dtype
    attribute, so the numeric check must convert first rather than access
    data.dtype directly (that raised an unrelated AttributeError)."""
    x = [[float(i)] for i in range(10)]
    DataValidator(x, x, processor_type_x='continuous', processor_type_y='continuous').validate()

def test_data_validator_non_numeric_list_raises_clean_type_error():
    x = [['a'], ['b'], ['c']]
    with pytest.raises(TypeError, match="must contain numeric data"):
        DataValidator(x, x, processor_type_x='continuous', processor_type_y='continuous').validate()


# --- Integration-level validation tests (via nmi.run) ---

@pytest.fixture
def small_data():
    x = np.random.randn(50, 1).astype(np.float32)
    y = np.random.randn(50, 1).astype(np.float32)
    return x, y


def test_run_rejects_unknown_config_field(small_data):
    x, y = small_data
    with pytest.raises(TypeError, match=r"nmi\.Model\(\) has no setting `typo_param`"):
        nmi.run(x, y, model=nmi.Model(typo_param=10), n_workers=1)


def test_run_validates_types(small_data):
    x, y = small_data
    with pytest.raises(TypeError, match="Parameter 'n_epochs' must be of type"):
        nmi.run(x, y, training=nmi.Training(n_epochs='50'), n_workers=1)


def test_run_validates_min_values(small_data):
    x, y = small_data
    with pytest.raises(ValueError, match="Parameter 'batch_size' must be >= 1"):
        nmi.run(x, y, training=nmi.Training(n_epochs=1, batch_size=0), n_workers=1)


def test_run_detects_invalid_choice_values(small_data):
    x, y = small_data
    with pytest.raises(ValueError, match="Parameter 'critic_type' has invalid value 'bla'"):
        nmi.run(x, y, model=nmi.Model(critic_type='bla'), n_workers=1)


def test_run_detects_invalid_processor_params(small_data):
    x, y = small_data
    with pytest.raises(TypeError, match="A 'continuous' stream has no setting `invalid_param`"):
        nmi.run(x, y,
                processing=Processing(x='continuous',
                                      x_params={'window_size': 1, 'invalid_param': 5}),
                training=nmi.Training(n_epochs=1), n_workers=1)


def test_validator_apply_defaults_logic():
    call = make_call(settings={'n_epochs': 10})
    ParameterValidator(call).apply_defaults()
    bp = call.settings
    assert bp['n_layers'] == 2
    assert bp['embedding_dim'] == 64
    assert bp['hidden_dim'] == 64
    assert bp['n_epochs'] == 10  # Existing value not overwritten


def test_run_applies_defaults(small_data, caplog):
    x, y = small_data
    with caplog.at_level('INFO', logger='neural_mi'):
        result = nmi.run(x, y, training=nmi.Training(n_epochs=2, batch_size=16), verbose=True, n_workers=1)
    assert "Parameter 'n_layers' not specified. Defaulting to 2" in caplog.text
    assert "Parameter 'embedding_dim' not specified. Defaulting to 64" in caplog.text
    assert result.mi_estimate is not None


def test_run_defaults_logging_suppressed_if_not_verbose(small_data, caplog):
    x, y = small_data
    caplog.clear()
    with caplog.at_level('INFO'):
        nmi.run(x, y, training=nmi.Training(n_epochs=1, batch_size=16), verbose=False, n_workers=1)
    assert "Parameter 'n_layers' not specified" not in caplog.text


def test_run_preserves_optimizer_params(small_data):
    """Dict params carried on a config survive into the resolved base_params."""
    x, y = small_data
    result = nmi.run(
        x, y, training=Training(n_epochs=1, batch_size=16,
                                optimizer_params={'weight_decay': 1e-2}),
        n_workers=1,
    )
    assert result.params['base_params']['optimizer_params'] == {'weight_decay': 1e-2}


def test_run_preserves_estimator_params(small_data):
    x, y = small_data
    result = nmi.run(
        x, y, estimator=Estimator(name='smile', params={'clip': 5.0}),
        training=Training(n_epochs=1, batch_size=16), n_workers=1,
    )
    assert result.params['base_params']['estimator_params'] == {'clip': 5.0}


def test_run_preserves_scheduler_params(small_data):
    x, y = small_data
    result = nmi.run(
        x, y, training=Training(n_epochs=1, batch_size=16,
                                scheduler='step', scheduler_params={'gamma': 0.5}),
        n_workers=1,
    )
    assert result.params['base_params']['scheduler_params'] == {'gamma': 0.5}


def test_run_rejects_bool_for_int_param(small_data):
    """bool is an int subclass in Python; n_epochs=True must not silently validate."""
    x, y = small_data
    with pytest.raises(TypeError, match="Parameter 'n_epochs' must be of type"):
        nmi.run(x, y, training=Training(n_epochs=True), n_workers=1)


def test_run_validates_the_settings_of_the_correction(small_data):
    """The settings of the rigorous correction (Rigorous(...)) are type-checked like the settings of a mode."""
    x, y = small_data
    with pytest.raises(TypeError, match="residual_threshold"):
        nmi.run(x, y, rigorous=Rigorous(residual_threshold='bad'),
                training=Training(n_epochs=1), n_workers=1)


def test_run_refuses_a_config_it_does_not_take(small_data):
    x, y = small_data
    with pytest.raises(TypeError, match="sweep"):
        nmi.run(x, y, sweep_grid={'embedding_dim': [4, 8]},
                sweep={'max_samples_per_task': 10},
                training=Training(n_epochs=1), n_workers=1)


def test_a_missing_required_mode_setting_names_its_config():
    """A setting that a mode needs and the call leaves out is refused with the config that takes it."""
    with pytest.raises(ValueError, match=r"mode='lag' needs lag_range\. Pass it in the config of the mode, as in "
                                         r"Lag\(lag_range=\.\.\.\)"):
        ParameterValidator(make_call(mode='lag')).validate()
    with pytest.raises(ValueError, match=r"mode='precision' needs tau_grid"):
        ParameterValidator(make_call(mode='precision')).validate()


def test_the_defaults_of_the_mode_and_of_the_correction_are_filled():
    """apply_defaults fills the settings of the mode from its declaration and those of the correction from
    RIGOROUS_SETTINGS."""
    from neural_mi.defaults import rigorous_settings
    call = make_call(mode='lag', mode_settings={'lag_range': [0, 1]}, rigorous={'min_gamma_points': 3})
    ParameterValidator(call).apply_defaults()
    assert call.mode_settings == {'lag_range': [0, 1], 'equalize_n': False}
    assert call.rigorous == rigorous_settings({'min_gamma_points': 3})
