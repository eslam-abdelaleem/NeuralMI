"""Unit tests for the typed configuration objects in neural_mi.config."""
import dataclasses
import pytest

from neural_mi import config as cfg
from neural_mi.defaults import BASE_PARAMS_SCHEMA


def _fill_all(cls):
    """Instantiate a dataclass with every field set to a non-None sentinel, and an Estimator with the options of KSG."""
    if cls is cfg.Estimator:
        from neural_mi.estimators import options_of
        return cls('ksg', **{option: 1 for option in options_of('ksg')})
    kwargs = {f.name: 1 for f in dataclasses.fields(cls)}
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# One form of a group, and one constructor that every group shares
# ---------------------------------------------------------------------------

def test_a_group_is_an_object_of_its_class_or_none():
    cfg.check_form('mi', 'model', None)
    cfg.check_form('mi', 'model', cfg.Model(embedding_dim=8))


@pytest.mark.parametrize("value,written", [
    ({"embedding_dim": 8, "hidden_dim": 32}, r"Write model=nmi\.Model\(embedding_dim=8, hidden_dim=32\)\."),
    (True, "Leave it out for the defaults."),
    (42, r"takes `model` as nmi\.Model\(\.\.\.\)\.$"),
    (cfg.Training(), r"takes `model` as nmi\.Model\(\.\.\.\)\. The value is nmi\.Training\(\.\.\.\)\. mi\(\) takes it as "
                     r"training=\.\.\.$"),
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
    assert list(inspect.signature(cfg.Model).parameters)[:2] == ['encoder', 'embedding_dim']
    assert cfg.Estimator('ksg').name == 'ksg'


# ---------------------------------------------------------------------------
# settings(): the fields that are set, under their schema names
# ---------------------------------------------------------------------------

def test_unset_fields_dropped():
    # Only explicitly-set fields should appear; everything else defers to schema defaults.
    assert cfg.Model(embedding_dim=16).settings() == {"embedding_dim": 16}
    assert cfg.Training().settings() == {}


def test_a_split_gives_its_settings():
    d = cfg.Split(split_method="random", split_gap_fraction=0.0).settings()
    assert d == {"split_method": "random", "split_gap_fraction": 0.0}


def test_an_estimator_gives_its_name_and_its_options_as_settings():
    d = cfg.Estimator("smile", clip=5.0).settings()
    assert d == {"estimator": "smile", "clip": 5.0}


def test_the_help_of_estimator_names_every_estimator_and_every_option():
    """The message for an option that an estimator does not have points to help(nmi.Estimator)."""
    from neural_mi import places
    for name, options in places.ESTIMATOR_OPTIONS.items():
        assert f"``'{name}'``" in cfg.Estimator.__doc__, name
        for option in options:
            assert f"``{option}``" in cfg.Estimator.__doc__, option


def test_the_units_keep_the_name_of_their_field():
    assert cfg.Output(units="nats").settings() == {"units": "nats"}


@pytest.mark.parametrize("value", [{"confidence_level": 0.9}, "yes", None])
def test_a_correction_in_another_form_is_refused_with_the_form_to_write(value):
    """rigorous takes True, for the defaults, or a Rigorous(...). A dict stops the call with the object to write."""
    with pytest.raises(TypeError, match=r"mi\(\) takes `rigorous` as True, for the defaults, or as nmi\.Rigorous"):
        cfg.check_form('mi', 'rigorous', value)
    if isinstance(value, dict):
        with pytest.raises(TypeError, match=r"Write rigorous=nmi\.Rigorous\(confidence_level=0\.9\)"):
            cfg.check_form('mi', 'rigorous', value)


# ---------------------------------------------------------------------------
# Consistency: every emitted base_params key must be a real schema key
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", [cfg.Model, cfg.Training, cfg.Split, cfg.Estimator, cfg.Output])
def test_shared_config_keys_are_valid_schema_keys(cls):
    emitted = set(_fill_all(cls).settings())
    unknown = emitted - set(BASE_PARAMS_SCHEMA)
    assert not unknown, (
        f"{cls.__name__} emits base_params keys not in BASE_PARAMS_SCHEMA: {sorted(unknown)}"
    )



