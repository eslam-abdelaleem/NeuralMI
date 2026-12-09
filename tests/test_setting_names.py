"""The name of every setting follows the grammar of the names of the library.

A name has up to four parts in one order: a role, the thing, a unit and a side.

    warn_ + bridged        + _fraction + _above     warn_bridged_fraction_above
    max_  + eval           + _rows                  max_eval_rows
            reconstruction + _weight   + _x         reconstruction_weight_x

The role is the first word. It says what kind of setting it is (``ROLES``). A switch whose action has a verb of
its own starts with that verb (``OWN_VERBS``). The unit is the last word before the side. It says what kind of
value the setting takes (``UNITS``). The side names the signal or the part of the network that the setting
belongs to (``SIDES``). A name without a role and without a unit names the thing itself, a part chosen by its
name or a term that every user of the field knows (``BARE``).

Each rule of ``RULES`` lists the settings that it covers, chosen by what each setting does. A rule also has a
mark that a name shows, such as the role ``n_`` of a count. The test checks both directions. Each setting that a
rule covers shows the mark of the rule. Each setting whose name shows the mark is in the list of the rule. A new
setting therefore goes into the list of every rule that covers it. The settings are read from the registers of
:mod:`neural_mi.places`: the arguments of the named functions, the settings of the groups, of the steps and of
the records of a signal, and the options of the estimators.
"""
import pytest

# The import runs the package, which fills the registers of the places.
from neural_mi import places

# The first word says what kind of setting it is.
ROLES = {
    'n_': 'how many of a thing the call makes or has',
    'min_': 'a limit that the call enforces, so a change of it changes the result',
    'max_': 'a limit that the call enforces, so a change of it changes the result',
    'warn_': 'a threshold that only makes the library speak, always with _above or _below at the end',
    'use_': 'a switch that turns a part of the model or of the training on',
    'drop_': 'a switch that removes data',
    'return_': 'a switch that adds something to the result',
    'track_': 'a switch that records something at every epoch',
    'show_': 'a switch that prints',
    'save_': 'something that is written to disk',
    'custom_': 'an object of the user that replaces a part',
}
# A switch whose action has a verb of its own keeps that verb.
OWN_VERBS = ('gaussianize', 'rotate_', 'convert_', 'freeze_', 'equalize_')
# The signal, or the part of the network, that the setting belongs to comes last.
SIDES = ('_x', '_y', '_w', '_head')
# The last word before the side says what kind of value it is.
UNITS = ('_fraction', '_factor', '_size', '_dim', '_dims', '_window', '_rate', '_weight', '_level', '_levels',
         '_method', '_transform', '_params', '_path', '_device', '_indices', '_names', '_channels', '_value',
         '_epochs', '_rows', '_points', '_steps', '_noise', '_se', '_t', '_lag', '_norm', '_activation',
         '_grid', '_sigma', '_at_once', '_per_window', '_above', '_below')
# A name without a role and without a unit: the value is the thing itself, a part chosen by its name or a term
# that every user of the field knows.
BARE = {'given', 'source', 'target', 'lag', 'pairwise', 'both_directions', 'rigorous', 'permutation', 'seed',
        'device', 'verbose', 'stride', 'encoder', 'critic', 'optimizer', 'scheduler', 'activation', 'norm_layer',
        'backbone', 'dropout', 'patience', 'clip', 'units', 'duration', 'timestamps', 'corrupted_signal',
        'first_side_channels', 'name'}


def strip_side(name):
    for side in SIDES:
        if name.endswith(side):
            return name[:-len(side)]
    return name


def known(name):
    """True when a name has a role or a unit, or is one of the plain things."""
    core = strip_side(name)
    role = core.startswith(tuple(ROLES)) or core.startswith(OWN_VERBS)
    unit = core.endswith(UNITS)
    return role or unit or core in BARE


# Each rule: what it says, the mark of a name that follows it and the settings that it covers.
RULES = {
    'switch': (
        'A switch starts with a verb',
        lambda n: n.startswith(('use_', 'drop_', 'return_', 'track_', 'show_')) or n.startswith(OWN_VERBS),
        {'convert_counts_to_rates', 'drop_bursty_neurons', 'drop_empty_windows', 'equalize_rows',
         'freeze_encoder', 'freeze_encoder_y', 'gaussianize', 'return_embeddings', 'return_rotated_embeddings',
         'return_rotation_matrices', 'rotate_each_epoch', 'show_progress', 'track_embedding_spectrum',
         'track_embeddings', 'track_train_mi', 'use_bias', 'use_bidirectional', 'use_decoder',
         'use_input_scaling', 'use_linear_path', 'use_mixed_precision', 'use_pretrained_weights',
         'use_pretrained_weights_y', 'use_random_window_offset', 'use_shared_encoder', 'use_spectral_norm',
         'use_variational', 'use_zero_start'}),
    'count': (
        'A number of things that the call makes or has starts with n_',
        lambda n: n.startswith('n_'),
        {'n_channel_splits', 'n_chunks', 'n_heads', 'n_layers', 'n_layers_head', 'n_layers_y', 'n_neighbors',
         'n_noise_draws', 'n_permutations', 'n_repeats', 'n_restarts', 'n_test_blocks', 'n_workers'}),
    'limit': (
        'A limit that the call enforces starts with min_ or max_',
        lambda n: n.startswith(('min_', 'max_')),
        {'max_epochs', 'max_eval_rows', 'max_failed_fraction', 'max_fit_curvature_t', 'max_gradient_norm',
         'max_nan_epochs', 'max_rows_at_once', 'max_spikes_per_window', 'min_coverage_fraction',
         'min_fit_points', 'min_improvement_fraction', 'min_shift_fraction'}),
    'warn': (
        'A threshold that only warns is warn_..._above or warn_..._below',
        lambda n: n.startswith('warn_') and n.endswith(('_above', '_below')),
        {'warn_bridged_fraction_above', 'warn_ceiling_fraction_above', 'warn_chunk_rows_below',
         'warn_constant_fraction_above', 'warn_encoding_width_above', 'warn_error_amplification_above',
         'warn_first_layer_parameters_above', 'warn_heavy_tail_above', 'warn_held_out_shortfall_above',
         'warn_leverage_above', 'warn_networks_above', 'warn_offset_above', 'warn_period_deviation_above',
         'warn_permutations_below', 'warn_predictable_fraction_above',
         'warn_reference_held_out_shortfall_above', 'warn_residual_above', 'warn_restart_spread_above',
         'warn_retained_window_fraction_below', 'warn_rows_below', 'warn_rows_per_dimension_below',
         'warn_saturated_epoch_fraction_above', 'warn_scale_factor_above', 'warn_scale_spread_above',
         'warn_tied_fraction_above', 'warn_window_start_spike_fraction_above'}),
    'fraction': (
        'A share between 0 and 1 ends in _fraction',
        lambda n: strip_side(n).endswith('_fraction'),
        {'flat_top_change_fraction', 'max_failed_fraction', 'min_coverage_fraction', 'min_improvement_fraction',
         'min_shift_fraction', 'peak_fraction', 'plateau_fraction', 'ridge_fraction',
         'saturated_above_ceiling_fraction', 'split_gap_fraction', 'start_pad_fraction', 'step_fraction',
         'threshold_fraction', 'train_fraction'}),
    'factor': (
        '"This many times something" ends in _factor',
        lambda n: strip_side(n).endswith('_factor'),
        {'burst_factor', 'gap_factor', 'learning_rate_factor_head'}),
    'method': (
        'A choice of how a step is done ends in _method or _transform',
        lambda n: n.endswith(('_method', '_transform')),
        {'channel_split_method', 'channel_transform', 'chunk_method', 'corruption_method',
         'embedding_whitening_method', 'encoding_method', 'epoch_selection_method', 'interpolation_method',
         'pooling_method', 'shuffle_method', 'split_method', 'time_transform'}),
    'side': (
        'The signal or the part that a setting belongs to comes last',
        lambda n: n.endswith(SIDES),
        {'augmentation_params_x', 'augmentation_params_y', 'custom_encoder_y', 'decoder_output_activation_x',
         'decoder_output_activation_y', 'embedding_dim_y', 'encoder_y', 'freeze_encoder_y', 'half_window_x',
         'hidden_dim_head', 'hidden_dim_y', 'learning_rate_factor_head', 'n_layers_head', 'n_layers_y',
         'reconstruction_weight_x', 'reconstruction_weight_y', 'use_pretrained_weights_y'}),
    'output': (
        'A request for more output starts with return_, track_ or save_',
        lambda n: n.startswith(('return_', 'track_', 'save_')),
        {'return_embeddings', 'return_rotated_embeddings', 'return_rotation_matrices', 'save_best_model_path',
         'track_embedding_spectrum', 'track_embeddings', 'track_train_mi'}),
    'params': (
        'A dict that is passed on to a part ends in _params',
        lambda n: strip_side(n).endswith('_params'),
        {'augmentation_params', 'augmentation_params_x', 'augmentation_params_y', 'optimizer_params',
         'scheduler_params'}),
    'custom': (
        'An object of the user that replaces a part starts with custom_',
        lambda n: n.startswith('custom_'),
        {'custom_critic', 'custom_encoder', 'custom_encoder_y'}),
}

# The arguments of a function that are no setting: the signals, the description of a custom quantity and the
# objects of the groups.
NOT_SETTINGS = {'x', 'y', 'w', 'data', 'spec', 'preprocessing', 'model', 'training', 'evaluation', 'split',
                'estimator', 'output'}
# A setting that a later step of the plan removes, with the step. The step deletes its line.
LEAVING = {'pytorch_predefined': 'A-11'}
# Three switches that step A-11 adds. The step deletes them here.
COMING = {'freeze_encoder', 'freeze_encoder_y', 'use_pretrained_weights_y'}


def _settings():
    """Every setting of the library, with the places that have it."""
    found = {}
    for function, parameters in places.FUNCTIONS.items():
        for name in parameters:
            found.setdefault(name, []).append(f'{function}()')
    for cls, (settings, _) in places.CLASSES.items():
        for name in settings:
            found.setdefault(name, []).append(f'nmi.{cls}()')
    for estimator, options in places.ESTIMATORS.items():
        for name in options:
            found.setdefault(name, []).append(f"the estimator '{estimator}'")
    return {name: where for name, where in found.items() if name not in NOT_SETTINGS}


def test_every_setting_has_a_part_that_the_rules_know():
    unknown = {name: where for name, where in _settings().items() if not known(name) and name not in LEAVING}
    assert not unknown, f"names without a role, without a unit and not a plain thing: {unknown}"


@pytest.mark.parametrize('rule', list(RULES))
def test_a_rule_covers_exactly_the_settings_that_show_its_mark(rule):
    text, marked, covered = RULES[rule]
    settings = _settings()
    broken = sorted(name for name in covered if not marked(name))
    assert not broken, f"{text}. These settings break the rule: {broken}"
    absent = sorted(covered - set(settings) - COMING)
    assert not absent, f"{text}. The rule lists settings that the library does not have: {absent}"
    unlisted = sorted(name for name in settings if marked(name) and name not in covered)
    assert not unlisted, (f"{text}. These names show the mark of the rule, so the list of the rule must "
                          f"name them: {unlisted}")


def test_the_settings_that_later_steps_change_are_listed_as_they_are():
    settings = _settings()
    removed = sorted(name for name in LEAVING if name not in settings)
    assert not removed, f"the library no longer has {removed}. Delete their lines of LEAVING."
    added = sorted(name for name in COMING if name in settings)
    assert not added, f"the library now has {added}. Delete them from COMING."


def _thresholds():
    """Every setting that only warns, with each place that takes it: a group, a step or a record of a signal
    (`class`), a function (`function`) or an estimator (`estimator`)."""
    found = {}
    for function, parameters in places.FUNCTIONS.items():
        for name in parameters:
            if name.startswith('warn_'):
                found.setdefault(name, []).append(('function', function))
    for cls, (settings, _) in places.CLASSES.items():
        for name in settings:
            if name.startswith('warn_'):
                found.setdefault(name, []).append(('class', cls))
    for estimator, options in places.ESTIMATORS.items():
        for name in options:
            if name.startswith('warn_'):
                found.setdefault(name, []).append(('estimator', estimator))
    return found


def test_every_threshold_that_only_warns_is_named_with_its_place():
    """A warning names its threshold with the place that takes it, as the call writes it:
    `Evaluation(warn_ceiling_fraction_above=...)` for a group or a step, `nmi.Continuous(warn_bridged_fraction_above=...)`
    for a record of a signal, `dimensionality(warn_restart_spread_above=...)` for an argument of a function and
    `nmi.Estimator('ksg', warn_tied_fraction_above=...)` for an option of an estimator. An argument of every function
    is named with the function of the call."""
    import pathlib
    source = '\n'.join(path.read_text() for path in pathlib.Path(places.__file__).parent.rglob('*.py'))
    missing = []
    for name, where in sorted(_thresholds().items()):
        forms = []
        for kind, place in where:
            if kind == 'class':
                forms.append(f"{'' if places.CLASSES[place][1] is not None else 'nmi.'}{place}({name}=")
            elif kind == 'function':
                forms += [f"{place}({name}=", f"}}({name}="]
            else:
                forms.append(f"nmi.Estimator('{place}', {name}=")
        if not any(form in source for form in forms):
            missing.append((name, where[0]))
    assert len(_thresholds()) >= 25
    assert not missing, f"thresholds that no message names with their place: {missing}"
