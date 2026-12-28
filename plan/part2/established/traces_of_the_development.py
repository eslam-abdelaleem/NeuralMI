"""Traces of the development in the files that a user receives.

Part 2 kept these checks as tests: `tests/test_earlier_names.py` and the last part of `tests/test_docs_drift.py`. They
guard the development and not the library, so they left the test suite on 28 Dec 2026 together with the other tests of
the development. Run the script before a push and before a release:

    python plan/part2/established/traces_of_the_development.py

It prints each place that it finds and ends with an error when there is one. It has two kinds of check.

- The notes of the development. A user receives every tracked file except the notes of the branch `dev`, and the
  changelog without its development record. These files name no step, no file of the notes, no review of a phase and
  no choice made during the development, because a user cannot open what such a name points to.
- The earlier names. The pages, the docstrings of the public names, the messages and the cells of the notebooks name no
  setting, function or key of an earlier form of the library. A name counts where it stands as code: in backticks, as
  an argument `name=`, as an attribute `.name` or as a key `['name']`. The settings whose earlier name is a plain word,
  as mode, lag, time, bias and shuffle, are left out, and so are the earlier names that the library has again for
  something else. No message and no page writes `estimator='...'`, because a call takes nmi.Estimator(...). No message
  says stream, because the pages say signal.
"""
import ast
import inspect
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import neural_mi as nmi  # noqa: E402

# --- The notes of the development ---

NOTES = re.compile(r'plan/')
STAYS_ON_DEV = re.compile(r'plan/|IDEAS\.md$|CLAUDE\.md$|paper\.md$|paper\.bib$')
# The words that point into the notes: a step (a capital letter and two or three digits), the folder of the notes, the
# file of the rules or of the ideas, a review of a phase and a choice made during the development.
WORDS = (r'\b[SXLREWTANPBCVFG]-[0-9]{2,3}\b|plan/|of the plan,|step of the plan|[Tt]he owner|CLAUDE\.md|IDEAS\.md'
         r'|the review of phase|Part [12]\b|\bphase [A-Z]\b|\bphases [A-Z](?:, [A-Z])*,? (?:and|or) [A-Z]\b')
# The probes of the third pass of the audit have names of one plain word. A stored output of a tutorial may name such a
# file of its own, so the names of that folder are left out.
PROBES = re.compile(r'plan/part2/established/probes_10dec/')
# The lines that name the notes because they leave them out of an archive or of a copy of the files of a user.
ON_PURPOSE = {'.github/workflows/tests.yml': ('left_out = (', 'git rm ', 'rm -rf '), 'MANIFEST.in': ('exclude ',)}


def notes_in_the_files_of_a_user():
    listed = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    tracked = [name for name in listed.split('\0') if name]
    in_notes = {pathlib.PurePosixPath(n).name for n in tracked if NOTES.match(n) and not PROBES.match(n)}
    only_in_notes = sorted(in_notes - {pathlib.PurePosixPath(n).name for n in tracked if not NOTES.match(n)})
    pattern = re.compile(WORDS + r'|(?<![\w.])(?:' + '|'.join(map(re.escape, only_in_notes)) + r')\b')
    found = []
    for name in tracked:
        if STAYS_ON_DEV.match(name):
            continue
        try:
            text = (ROOT / name).read_text(encoding='utf-8')
        except (FileNotFoundError, UnicodeDecodeError):
            continue                                # removed from this tree, or an image or an archive of data
        if name == 'CHANGELOG.md':
            text = text.split('\n# Development record')[0]
        found += [f"{name}:{number}: {line.strip()[:120]}" for number, line in enumerate(text.splitlines(), 1)
                  if pattern.search(line) and not line.strip().startswith(ON_PURPOSE.get(name, ()))]
    return found


# --- The earlier names ---

# The earlier name of each renamed setting, with its present name.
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


def pattern_of(name):
    word = re.escape(name)
    if '.' in name:
        return re.compile(rf"(?<![\w.]){word}\b")
    return re.compile(rf"``?{word}``?|(?<![\w.\\]){word}=(?!=)|\.{word}\b|\[['\"]{word}['\"]\]")


PATTERNS = {name: pattern_of(name) for name in EARLIER}


def pages():
    paths = sorted((ROOT / 'reference').glob('*.md')) + [ROOT / 'README.md', ROOT / 'CONTRIBUTING.md']
    return [(path.relative_to(ROOT).as_posix(), path.read_text()) for path in paths]


def docstrings():
    texts = []
    for name in nmi.__all__:
        value = getattr(nmi, name)
        texts.append((f"neural_mi.{name}", inspect.getdoc(value) or ''))
        if inspect.isclass(value):
            texts += [(f"neural_mi.{name}.{member}", inspect.getdoc(item) or '')
                      for member, item in vars(value).items() if callable(item) and not member.startswith('_')]
    return texts


def messages():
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


def cells():
    texts = []
    for path in sorted([*(ROOT / 'tutorials').glob('*.ipynb'), *(ROOT / 'docs').rglob('*.ipynb')]):
        for number, cell in enumerate(json.loads(path.read_text())['cells']):
            texts.append((f"{path.relative_to(ROOT).as_posix()} cell {number}", ''.join(cell['source'])))
    return texts


def earlier_names():
    found = [f"{where}: `{name}`, present name {EARLIER[name]}"
             for where, text in pages() + docstrings() + messages() + cells()
             for name, pattern in PATTERNS.items() if pattern.search(text)]
    found += [f"{where}: estimator='...' where a call takes nmi.Estimator(...)" for where, text in messages() + pages()
              if re.search(r"estimator='", text)]
    return found + [f"{where}: stream in a message, where the pages say signal" for where, text in messages()
                    if re.search(r"\bstreams?\b", text)]


if __name__ == '__main__':
    found = {'the notes of the development in a file of a user': notes_in_the_files_of_a_user(),
             'an earlier name or a word of an earlier form': earlier_names()}
    for what, places in found.items():
        print(f"{what}: {len(places)} places")
        print(''.join(f"  {place}\n" for place in places), end='')
    sys.exit(any(found.values()))
