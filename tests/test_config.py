"""Unit tests for the typed configuration objects in neural_mi.config."""
import dataclasses
import pytest

from neural_mi import config as cfg
from neural_mi.analysis.modes import MODES
from neural_mi.defaults import BASE_PARAMS_SCHEMA


def _fill_all(cls):
    """Instantiate a dataclass with every field set to a non-None sentinel."""
    kwargs = {f.name: 1 for f in dataclasses.fields(cls)}
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# as_config coercion
# ---------------------------------------------------------------------------

def test_as_config_none():
    assert cfg.as_config(None, cfg.Model) is None


def test_as_config_passthrough_instance():
    m = cfg.Model(embedding_dim=8)
    assert cfg.as_config(m, cfg.Model) is m


def test_as_config_from_dict():
    m = cfg.as_config({"embedding_dim": 8, "hidden_dim": 32}, cfg.Model)
    assert isinstance(m, cfg.Model)
    assert m.embedding_dim == 8 and m.hidden_dim == 32


def test_as_config_unknown_key_raises():
    with pytest.raises(TypeError, match="Unknown key"):
        cfg.as_config({"embedding_dim": 8, "nonsense": 1}, cfg.Model)


def test_as_config_wrong_type_raises():
    with pytest.raises(TypeError):
        cfg.as_config(42, cfg.Model)


# ---------------------------------------------------------------------------
# settings(): the fields that are set, under their schema names
# ---------------------------------------------------------------------------

def test_unset_fields_dropped():
    # Only explicitly-set fields should appear; everything else defers to schema defaults.
    assert cfg.Model(embedding_dim=16).settings() == {"embedding_dim": 16}
    assert cfg.Training().settings() == {}


def test_split_renames():
    d = cfg.Split(mode="random", gap_fraction=0.0).settings()
    assert d == {"split_mode": "random", "split_gap_fraction": 0.0}


def test_estimator_renames():
    d = cfg.Estimator(name="smile", params={"clip": 5.0}).settings()
    assert d == {"estimator_name": "smile", "estimator_params": {"clip": 5.0}}


def test_output_units_are_renamed_and_labels_keep_their_names():
    o = cfg.Output(units="nats", channel_names_x=["a", "b"])
    assert o.settings() == {"output_units": "nats", "channel_names_x": ["a", "b"]}
    assert cfg.LABELS == ("channel_names_x", "channel_names_y")


def test_processing_renames():
    d = cfg.Processing(x="continuous", x_params={"window_size": 1}).settings()
    assert d == {"processor_type_x": "continuous", "processor_params_x": {"window_size": 1}}


def test_conditional_gives_w_and_the_correction_is_an_argument_of_its_own():
    """Conditional holds W only. The rigorous correction is the argument rigorous of the call."""
    assert cfg.Conditional(w_data=[1, 2]).settings() == {"w_data": [1, 2]}
    with pytest.raises(TypeError):
        cfg.Conditional(w_data=[1, 2], rigorous=True)


@pytest.mark.parametrize("value", [{"confidence_level": 0.9}, "yes", None])
def test_a_correction_in_another_form_is_refused_with_the_form_to_write(value):
    """rigorous takes True, for the defaults, or a Rigorous(...). A dict stops the call with the object to write."""
    with pytest.raises(TypeError, match=r"run\(\) takes `rigorous` as True, for the defaults, or as nmi\.Rigorous"):
        cfg.check_form('run', 'rigorous', value)
    if isinstance(value, dict):
        with pytest.raises(TypeError, match=r"Write rigorous=nmi\.Rigorous\(confidence_level=0\.9\)"):
            cfg.check_form('run', 'rigorous', value)


# ---------------------------------------------------------------------------
# Consistency: every emitted base_params key must be a real schema key
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", [cfg.Model, cfg.Training, cfg.Split, cfg.Estimator, cfg.Output])
def test_shared_config_keys_are_valid_schema_keys(cls):
    emitted = set(_fill_all(cls).settings()) - set(cfg.LABELS)
    unknown = emitted - set(BASE_PARAMS_SCHEMA)
    assert not unknown, (
        f"{cls.__name__} emits base_params keys not in BASE_PARAMS_SCHEMA: {sorted(unknown)}"
    )


def test_processing_keys_are_run_processor_keys():
    emitted = set(_fill_all(cfg.Processing).settings())
    expected = {"processor_type_x", "processor_params_x",
                "processor_type_y", "processor_params_y", "x_time", "y_time",
                "w_processor_type", "w_processor_params", "w_time"}
    assert emitted == expected


@pytest.mark.parametrize("cls,mode", [
    (cfg.Precision, "precision"),
    (cfg.Lag, "lag"),
    (cfg.Dimensionality, "dimensionality"),
])
def test_mode_config_keys_are_valid_mode_kwargs(cls, mode):
    # Precision, Lag, and Dimensionality map exactly onto their modes' settings.
    # (Rigorous/Transfer/Conditional also carry keys consumed directly by their
    # analysis functions, such as gamma_range, so they are not asserted against
    # the schema here; their lowering is covered above.)
    emitted = set(_fill_all(cls).settings())
    allowed = set(MODES[mode].settings)
    unknown = emitted - allowed
    assert not unknown, f"{cls.__name__} emits unknown {mode} kwargs: {sorted(unknown)}"
