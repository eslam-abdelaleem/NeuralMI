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
# One form of a group, and one constructor that every group shares
# ---------------------------------------------------------------------------

def test_a_group_is_an_object_of_its_class_or_none():
    cfg.check_form('run', 'model', None)
    cfg.check_form('run', 'model', cfg.Model(embedding_dim=8))


@pytest.mark.parametrize("value,written", [
    ({"embedding_dim": 8, "hidden_dim": 32}, r"Write model=nmi\.Model\(embedding_dim=8, hidden_dim=32\)\."),
    (True, "Leave it out for the defaults."),
    (42, r"takes `model` as nmi\.Model\(\.\.\.\)\.$"),
    (cfg.Training(), r"takes `model` as nmi\.Model\(\.\.\.\)\.$"),
])
def test_a_group_in_another_form_is_refused_with_the_form_to_write(value, written):
    with pytest.raises(TypeError, match=written):
        cfg.check_form('mi', 'model', value)


def test_an_estimator_as_a_string_shows_the_object_to_write():
    with pytest.raises(TypeError, match=r"mi\(\) takes `estimator` as nmi\.Estimator\(\.\.\.\)\. "
                                        r"Write estimator=nmi\.Estimator\('smile'\)\."):
        cfg.check_form('mi', 'estimator', 'smile')


def test_a_setting_that_a_group_does_not_have_names_the_group_that_has_it():
    """The constructor that every group shares answers with the rule on a name that a place does not have."""
    with pytest.raises(TypeError, match=r"nmi\.Model\(\) has no setting `batch_size`\. It is a setting of "
                                        r"nmi\.Training\(\), as in training=nmi\.Training\(batch_size=\.\.\.\)\."):
        cfg.Model(batch_size=64)
    with pytest.raises(TypeError, match=r"No other part of the library has it\. help\(nmi\.Model\) lists"):
        cfg.Model(nonsense=1)


def test_the_shared_constructor_keeps_the_signature_of_each_group():
    import inspect
    assert list(inspect.signature(cfg.Model).parameters)[:2] == ['embedding_model', 'embedding_dim']
    assert cfg.Estimator('ksg').name == 'ksg'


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
