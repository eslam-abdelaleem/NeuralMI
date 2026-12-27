# tests/test_earlier_names.py
"""No text that a user reads names a setting, a function or a key of an earlier form of the library.

The drift test of the pages accepts a name that any part of the package holds, so a page could keep an earlier name
that the package still holds as a word. This test lists the earlier names themselves. It reads the reference pages,
`README.md`, `CONTRIBUTING.md`, the docstrings of the public names, the texts of the messages and the cells of the
notebooks. A name counts where it stands as code: in backticks, as an argument `name=`, as an attribute `.name` or
as a key `['name']`. A local name of an example, as in `name = ...`, does not count. The settings whose earlier name is a plain word, as mode, lag, time, bias and shuffle, are left
out, and so are the earlier names that the library holds again for something else.
"""
import ast
import inspect
import json
import pathlib
import re

import pytest
import torch

import neural_mi as nmi
from neural_mi import generators, visualize
from neural_mi.data.processors.continuous import sinc

ROOT = pathlib.Path(__file__).resolve().parents[1]

# The earlier name of each renamed setting, with its name of today.
EARLIER = {
    'amplification_threshold': 'warn_error_amplification_above', 'band_share': 'flat_top_change_fraction',
    'beta': 'mi_weight', 'bridged_share': 'warn_bridged_fraction_above',
    'burst_threshold_multiplier': 'burst_factor', 'ceiling_fraction': 'warn_ceiling_fraction_above',
    'channel_indices_x': 'first_side_channels', 'check_rows': 'check_rows_at_once', 'clear_se': 'above_zero_se',
    'cnn_pooling': 'pooling_method', 'corrupt_target': 'corrupted_signal', 'critic_type': 'critic',
    'curvature_t_threshold': 'max_fit_curvature_t', 'custom_embedding_cls': 'custom_encoder',
    'custom_embedding_cls_y': 'custom_encoder_y', 'decoder_lambda': 'reconstruction_weight',
    'decoder_lambda_x': 'reconstruction_weight_x', 'decoder_lambda_y': 'reconstruction_weight_y',
    'embedding_model': 'encoder', 'embedding_model_y': 'encoder_y', 'epoch_rule': 'epoch_selection_method',
    'eval_train': 'track_train_mi', 'exclude_bursty_neurons': 'drop_bursty_neurons',
    'fall_noise': 'too_fast_fall_noise', 'fast_epochs': 'too_fast_fall_epochs', 'gamma_range': 'n_chunks',
    'gap_multiple': 'gap_factor', 'gap_share': 'warn_held_out_shortfall_above',
    'gradient_clip_val': 'max_gradient_norm', 'half_width': 'half_window_x',
    'held_out_gap': 'warn_reference_held_out_shortfall_above', 'input_scaling': 'use_input_scaling',
    'large_first_layer': 'warn_first_layer_parameters_above', 'left_out_share': 'max_failed_fraction',
    'level_noise': 'top_within_noise', 'leverage_threshold': 'warn_leverage_above',
    'linear_path': 'use_linear_path', 'lr_head_multiplier': 'learning_rate_factor_head',
    'max_encoding_width': 'warn_encoding_width_above', 'max_eval_samples': 'max_eval_rows',
    'max_n_batches': 'max_rows_at_once', 'max_tied_share': 'warn_tied_fraction_above',
    'median_window': 'curve_median_window', 'min_gamma_points': 'min_fit_points',
    'min_improvement': 'min_improvement_fraction', 'min_permutations': 'warn_permutations_below',
    'min_reliable_samples': 'warn_chunk_rows_below', 'n_epochs': 'max_epochs', 'n_noise_samples': 'n_noise_draws',
    'n_seconds': 'duration', 'n_splits': 'n_channel_splits', 'nan_streak': 'max_nan_epochs',
    'no_spike_value': 'padding_value', 'normalize_bins': 'convert_counts_to_rates',
    'offset_band': 'warn_offset_above', 'p': 'prob', 'period_tolerance': 'warn_period_deviation_above',
    'predicted_share': 'warn_predictable_fraction_above', 'residual_threshold': 'warn_residual_above',
    'resolved_noise': 'resolved_above_noise', 'restart_spread': 'warn_restart_spread_above',
    'rising_epochs': 'still_rising_epochs', 'rising_noise': 'still_rising_noise',
    'rotated_embeddings_per_epoch': 'rotate_each_epoch', 'sample_rows': 'check_first_rows',
    'saturation_fraction': 'saturated_above_ceiling_fraction', 'saturation_ratio': 'plateau_fraction',
    'scale_band': 'warn_scale_factor_above', 'shared_encoder': 'use_shared_encoder',
    'shift_windows': 'use_random_window_offset', 'small_sample': 'warn_rows_below',
    'smoothing_sigma': 'curve_smoothing_sigma', 'spread_band': 'warn_scale_spread_above',
    'start_noise': 'plateau_start_within_noise', 'tail_band': 'warn_heavy_tail_above',
    'tau_grid': 'corruption_levels', 'temporal_chunking': 'chunk_method', 'test_subset_size': 'test_eval_rows',
    'threshold_ratio': 'threshold_fraction', 'tie_share': 'warn_constant_fraction_above',
    'top_se': 'band_within_se', 'track_spectral_history': 'track_embedding_spectrum',
    'train_subset_size': 'train_eval_rows', 'use_amp': 'use_mixed_precision', 'w_time': 'timestamps',
    'x_time': 'timestamps', 'y_time': 'timestamps', 'zero_start': 'use_zero_start',
    'random_seed': 'seed', 'data_device': 'dataset_device', 'validate_windows': 'keep_every_window',
}
# The functions, the arguments and the keys that went, with what stands in their place.
EARLIER.update({
    'nmi.run': 'a public function', 'neural_mi.run': 'a public function', 'dispatch_tasks': 'a pool of processes',
    'estimate_terms': 'estimates', 'combined_spread': None, 'base_params': 'the settings of a result',
    'mi_corrected': 'estimate', 'mi_estimate': 'estimate', 'variable_names_x': 'channel_names_x',
    'variable_names_y': 'channel_names_y', 'plot_bias_correction_fit': 'plot_rigorous_fit',
    'embedding_net_x': 'encoder', 'embedding_net_y': 'encoder_y', 'embedding_net': 'network', 'output_units': 'units',
    'raw_results_df': 'trainings', 'corrected_result': 'fit', 'summary_df': 'dataframe',
    'observed_dim': 'n_channels', 'dims': 'n_channels', 'reduction': 'reduction_method',
})


def _pattern(name):
    word = re.escape(name)
    if '.' in name:
        return re.compile(rf"(?<![\w.]){word}\b")
    return re.compile(rf"``?{word}``?|(?<![\w.\\]){word}=(?!=)|\.{word}\b|\[['\"]{word}['\"]\]")


PATTERNS = {name: _pattern(name) for name in EARLIER}


def _pages():
    paths = sorted((ROOT / 'reference').glob('*.md')) + [ROOT / 'README.md', ROOT / 'CONTRIBUTING.md']
    return [(path.relative_to(ROOT).as_posix(), path.read_text()) for path in paths if path.exists()]


def _docstrings():
    texts = []
    for name in nmi.__all__:
        value = getattr(nmi, name)
        texts.append((f"neural_mi.{name}", inspect.getdoc(value) or ''))
        if inspect.isclass(value):
            texts += [(f"neural_mi.{name}.{member}", inspect.getdoc(item) or '')
                      for member, item in vars(value).items() if callable(item) and not member.startswith('_')]
    return texts


def _messages():
    """The text of every message of the package: the strings of each raise, warning and line of the log."""
    texts = []
    for path in sorted((ROOT / 'neural_mi').rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text())):
            call = node.exc if isinstance(node, ast.Raise) else node
            if not isinstance(call, ast.Call):
                continue
            function = ast.unparse(call.func)
            if not (isinstance(node, ast.Raise) or function in ('warnings.warn', 'warn')
                    or function.startswith(('logger.', '_logger.'))):
                continue
            strings = [part.value for argument in call.args for part in ast.walk(argument)
                       if isinstance(part, ast.Constant) and isinstance(part.value, str)]
            texts.append((f"{path.relative_to(ROOT).as_posix()}:{node.lineno}", ' '.join(strings)))
    return texts


def _cells():
    texts = []
    for path in sorted(list((ROOT / 'tutorials').glob('*.ipynb')) + list((ROOT / 'docs').rglob('*.ipynb'))):
        for number, cell in enumerate(json.loads(path.read_text())['cells']):
            texts.append((f"{path.relative_to(ROOT).as_posix()} cell {number}", ''.join(cell['source'])))
    return texts


def _found(texts):
    return [f"{where}: `{name}`, today {EARLIER[name]}" for where, text in texts
            for name, pattern in PATTERNS.items() if pattern.search(text)]


def test_the_pages_name_no_earlier_name():
    found = _found(_pages())
    assert not found, "earlier names on the pages:\n" + "\n".join(found)


def test_the_docstrings_of_the_public_names_name_no_earlier_name():
    found = _found(_docstrings())
    assert not found, "earlier names in the docstrings:\n" + "\n".join(found)


def test_the_messages_name_no_earlier_name():
    found = _found(_messages())
    assert not found, "earlier names in the messages:\n" + "\n".join(found)


def test_the_notebooks_name_no_earlier_name():
    found = _found(_cells())
    assert not found, "earlier names in the cells of the notebooks:\n" + "\n".join(found)


# A call takes an estimator as nmi.Estimator(...) and refuses its name alone, so no text writes estimator='...'.
SHORT_ESTIMATOR = re.compile(r"estimator='")


def test_the_messages_and_the_pages_write_an_estimator_as_a_call_takes_it():
    found = [where for where, text in _messages() + _pages() if SHORT_ESTIMATOR.search(text)]
    assert not found, "estimator='...' where a call takes nmi.Estimator(...):\n" + "\n".join(found)


# A message names what a caller passes a signal. The word stream is the name of an object inside the library.
STREAM = re.compile(r"\bstreams?\b")


def test_the_messages_say_signal_for_what_a_caller_passes():
    found = [where for where, text in _messages() if STREAM.search(text)]
    assert not found, "stream in a message, where the pages say signal:\n" + "\n".join(found)


@pytest.mark.parametrize('build', [
    lambda net: nmi.models.VariationalWrapper(net, 4, bias=True),
    lambda net: nmi.models.SeparableCritic(embedding_net_x=net),
    lambda net: nmi.models.SeparableCritic(net, embedding_net_y=net),
    lambda net: nmi.models.HybridCritic(embedding_net_x=net, decision_head=net),
    lambda net: nmi.models.ConcatCritic(embedding_net=net),
    lambda net: sinc(None, None, None, half_window_x=1),
    lambda net: generators.mi_to_rho(dim=2, mi=1.0),
    lambda net: generators.generate_correlated_gaussians(10, dim=2, mi=1.0),
    lambda net: generators.generate_lagged_pair(10, dim=2),
    lambda net: generators.generate_nonlinear_from_latent(10, 2, observed_dim=3, mi=1.0),
    lambda net: generators.generate_shared_latent_gaussian(10, dims={'x': 2, 'y': 2}),
    lambda net: generators.LatentGaussian.shared(dims={'x': 2, 'y': 2}),
], ids=['bias', 'embedding_net_x', 'embedding_net_y', 'embedding_net_x of hybrid', 'embedding_net',
        'sinc half_window_x', 'mi_to_rho dim', 'generate_correlated_gaussians dim', 'generate_lagged_pair dim',
        'generate_nonlinear_from_latent observed_dim', 'generate_shared_latent_gaussian dims', 'shared dims'])
def test_an_argument_of_a_class_or_function_is_not_accepted_under_its_earlier_name(build):
    """A renamed argument keeps no alias."""
    with pytest.raises(TypeError, match='unexpected keyword argument|missing .* required'):
        build(torch.nn.Linear(4, 4))


@pytest.mark.parametrize('function', [visualize.plot_embeddings, visualize.animate_training], ids=lambda f: f.__name__)
def test_the_two_figures_of_embeddings_name_the_reduction_and_its_dimensions_alike(function):
    """A setting has one name everywhere."""
    parameters = inspect.signature(function).parameters
    assert {'reduction_method', 'n_components'} <= set(parameters)
    assert not {'method', 'reduction', 'dim'} & set(parameters)


def test_every_generator_names_the_width_of_a_signal_alike():
    widths = {name: [argument for argument in inspect.signature(getattr(generators, name)).parameters
                     if argument in ('n_channels', 'dim', 'dims', 'observed_dim')]
              for name in generators.__all__ if name != 'LatentGaussian'}
    widths['LatentGaussian.shared'] = list(inspect.signature(generators.LatentGaussian.shared).parameters)[:1]
    # The two functions of a table of probabilities take levels, and the pair of the exclusive or has fixed channels.
    without = {'symmetric_joint_pmf', 'pmf_mi_bits', 'generate_xor_pair'}
    assert {name for name, found in widths.items() if not found} == without
    assert {argument for found in widths.values() for argument in found} == {'n_channels'}
