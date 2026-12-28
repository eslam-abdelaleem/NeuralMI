# tests/test_wrong_values.py
"""Every value that a call gives is checked before any work, and the refusal names the setting.

One function (``places.check_value``) checks a value against the entry of its setting: its type, its bounds, the
words that it takes, its choices and the items of a list. ``validation.check_values`` calls it for every value of a
call before any other check reads a value. A record of a signal checks its settings where the call first reads it.
Each test passes wrong values at one kind of place and expects the refusal that names the setting. The fixture
``no_training`` fails a test in which a network trains before the refusal.
"""
import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.training import trainer as trainer_module

RNG = np.random.default_rng(0)
X = RNG.normal(size=(240, 3))
Y = X + 0.5 * RNG.normal(size=(240, 3))
W = RNG.normal(size=(240, 2))
LABELS = RNG.integers(0, 4, size=(240, 1))
SPIKES = [np.sort(RNG.uniform(0, 20, size=300)) for _ in range(3)]
QUIET = dict(show_progress=False, verbose=False)
KSG = dict(estimator=nmi.Estimator('ksg'), **QUIET)
NET = dict(training=nmi.Training(max_epochs=1), **QUIET)


@pytest.fixture
def no_training(monkeypatch):
    """Fail the test when a network trains: the value should be refused before any work."""
    def train(*args, **kwargs):
        raise AssertionError("A network trained before the call refused the value.")
    monkeypatch.setattr(trainer_module.Trainer, 'train', train)


def _refused(call, error, match):
    with pytest.raises(error, match=match):
        call()


def test_each_value_of_a_grid_is_checked_as_the_setting_is(no_training):
    """A value of a grid takes the entry of its setting, and the refusal names the setting in its group."""
    _refused(lambda: nmi.mi(X, Y, sweep_grid={'dropout': [-0.5, 0.1]}, **NET), ValueError,
             r"nmi.Model\(dropout=...\) in sweep_grid must be a number of at least 0.0 and at most 1.0. It is -0.5.")
    _refused(lambda: nmi.mi(X, Y, sweep_grid={'max_epochs': [-1, 2]}, **NET), ValueError,
             r"nmi.Training\(max_epochs=...\) in sweep_grid must be a whole number of at least 1. It is -1.")
    _refused(lambda: nmi.mi(X, Y, sweep_grid={'learning_rate': ['a']}, **NET), TypeError,
             r"nmi.Training\(learning_rate=...\) in sweep_grid must be a number of at least 0.0. It is 'a'.")


def test_each_setting_of_a_record_is_checked(no_training):
    """A setting of a record of a signal takes its entry, with the record and the signal in the message."""
    _refused(lambda: nmi.mi(nmi.Spikes(SPIKES, burst_factor=-3.0, drop_bursty_neurons=True), nmi.Spikes(SPIKES),
                            window_size=1.0, **KSG),
             ValueError, r"nmi.Spikes\(burst_factor=...\) of `x` must be a number above 0.0. It is -3.0.")
    _refused(lambda: nmi.mi(nmi.Continuous(X, sample_rate=100.0, gap_factor=-1.0), nmi.Continuous(Y, sample_rate=100.0),
                            window_size=0.05, **KSG),
             ValueError, r"nmi.Continuous\(gap_factor=...\) of `x` must be a number of at least 1.0. It is -1.0.")
    _refused(lambda: nmi.mi(nmi.Categorical(LABELS, sample_rate=100.0, min_coverage_fraction=5.0),
                            nmi.Continuous(Y, sample_rate=100.0), window_size=0.05, **KSG),
             ValueError, r"nmi.Categorical\(min_coverage_fraction=...\) of `x` must be a number of at least 0.0 and at "
                         r"most 1.0. It is 5.0.")


def test_the_window_of_create_dataset_is_checked():
    """create_dataset checks its window with the entries that a call reads."""
    _refused(lambda: nmi.data.create_dataset(X, Y, window_size=-1), ValueError,
             r"create_dataset\(window_size=...\) must be a number above 0.0. It is -1.")
    _refused(lambda: nmi.data.create_dataset(nmi.Spikes(SPIKES, burst_factor=-3.0, drop_bursty_neurons=True),
                                             nmi.Spikes(SPIKES), window_size=1.0),
             ValueError, r"nmi.Spikes\(burst_factor=...\) of `x` must be a number above 0.0. It is -3.0.")


def test_the_arguments_of_a_call_are_checked(no_training):
    """The number of workers, the seed, the device and the other arguments of a call take their entries."""
    _refused(lambda: nmi.mi(X, Y, n_workers=0, **KSG), ValueError,
             r"n_workers=... must be a whole number of at least 1. It is 0.")
    _refused(lambda: nmi.mi(X, Y, seed='a', **KSG), TypeError,
             r"seed=... must be a whole number of at least 0 and at most 4294967295 or None. It is 'a'.")
    _refused(lambda: nmi.mi(X, Y, device='tpu', **NET), ValueError,
             r"device=... must be a device of the kind 'cpu', 'cuda' or 'mps'. It is 'tpu'.")
    _refused(lambda: nmi.mi(X, Y, equalize_rows='yes', **KSG), TypeError,
             r"equalize_rows=... must be True or False. It is 'yes'.")


def test_the_settings_of_the_steps_are_checked(no_training):
    """The settings of the rigorous correction and of the permutation test take their entries."""
    _refused(lambda: nmi.mi(X, Y, rigorous=nmi.Rigorous(n_chunks='a'), **KSG), TypeError,
             r"nmi.Rigorous\(n_chunks=...\) must be None or a range or a list of whole numbers of at least 1 that holds "
             r"at least 2 different values. It is 'a'.")
    _refused(lambda: nmi.mi(X, Y, rigorous=nmi.Rigorous(min_fit_points=-3), **KSG), ValueError,
             r"nmi.Rigorous\(min_fit_points=...\) must be a whole number of at least 0. It is -3.")
    _refused(lambda: nmi.mi(X, Y, permutation=nmi.Permutation(min_shift_fraction=0.6), **KSG), ValueError,
             r"nmi.Permutation\(min_shift_fraction=...\) must be a number of at least 0.0 and below 0.5. It is 0.6.")


def test_the_settings_of_the_groups_take_their_bounds(no_training):
    """A fraction of the rows lies between 0 and 1, a width holds a unit and a batch holds two rows."""
    _refused(lambda: nmi.mi(X, Y, split=nmi.Split(train_fraction=2.0), **NET), ValueError,
             r"nmi.Split\(train_fraction=...\) must be a number above 0.0 and below 1.0. It is 2.0.")
    _refused(lambda: nmi.mi(X, Y, model=nmi.Model(hidden_dim=0), **NET), ValueError,
             r"nmi.Model\(hidden_dim=...\) must be a whole number of at least 1 or a list of whole numbers of at least "
             r"1. It is 0.")
    _refused(lambda: nmi.mi(X, Y, training=nmi.Training(max_epochs=1, batch_size=1), **QUIET), ValueError,
             r"nmi.Training\(batch_size=...\) must be a whole number of at least 2. It is 1.")


def test_a_choice_that_a_network_reads_is_checked_before_any_work(no_training):
    """The rule of the epoch, the output of a decoder and the pooling of the CNN are checked before any work."""
    _refused(lambda: nmi.mi(X, Y, evaluation=nmi.Evaluation(epoch_selection_method='foo'), **NET), ValueError,
             r"nmi.Evaluation\(epoch_selection_method=...\) must be one of 'plateau_start' or 'peak'. It is 'foo'.")
    _refused(lambda: nmi.mi(X, Y, model=nmi.Model(use_decoder=True, decoder_output_activation_x='foo'), **NET),
             ValueError, r"nmi.Model\(decoder_output_activation_x=...\) must be one of 'linear', 'sigmoid' or "
                         r"'softmax'. It is 'foo'.")
    _refused(lambda: nmi.mi(X, Y, window_size=5, model=nmi.Model(encoder='cnn', pooling_method='max'), **NET),
             ValueError, r"nmi.Model\(pooling_method=...\) must be one of 'flatten' or 'mean'. It is 'max'.")


def test_data_that_no_call_can_read_are_refused(no_training):
    """An empty array, an array of strings and rows of three axes for an encoder of images are refused."""
    _refused(lambda: nmi.mi(np.zeros((0, 3)), np.zeros((0, 3)), **KSG), ValueError, r"`x` holds no data.")
    _refused(lambda: nmi.mi(np.array([['a'], ['b']]), np.array([['a'], ['b']]), **KSG), TypeError,
             r"`x` must contain numeric data and holds type <U1.")
    _refused(lambda: nmi.mi(RNG.normal(size=(200, 3, 5)), RNG.normal(size=(200, 3, 5)),
                            model=nmi.Model(encoder='cnn2d'), **NET),
             ValueError, r"Model\(encoder='cnn2d'\) reads images, rows of shape \(samples, channels, height, width\). "
                         r"The rows of `x` are of the shape \(200, 3, 5\).")


THIRD = {
    'conditional_mi': lambda third, base, **window: nmi.conditional_mi(base, base, given=third, **window, **KSG),
    'interaction_information': lambda third, base, **window: nmi.interaction_information(base, base, third, **window,
                                                                                       **KSG),
    'conditional_transfer_entropy': lambda third, base, **window: nmi.conditional_transfer_entropy(
        source=base, target=base, given=third, history_window=window['window_size'], **KSG),
}


@pytest.mark.parametrize('function', list(THIRD))
def test_the_third_signal_of_a_call_passes_the_checks_of_the_first_two(no_training, function):
    """The signal that a quantity conditions on is refused for what the first two signals are refused for: rows of
    one axis, values that are no numbers, labels that cannot be sorted and a spike time that is NaN."""
    call, word = THIRD[function], 'w' if function == 'interaction_information' else 'given'
    text = np.array([['a', 'b']] * 240)
    _refused(lambda: call(nmi.Continuous(text), nmi.Continuous(X), window_size=4), TypeError,
             rf"`{word}` must contain numeric data and holds type <U1.")
    # A function over time reads a spike signal at its bin. It takes no labels and no rows built already.
    over_time = function == 'conditional_transfer_entropy'
    binned = dict(bin_size=0.5) if over_time else {}
    _refused(lambda: call(nmi.Spikes([np.r_[np.nan, SPIKES[0]], SPIKES[1]], **binned), nmi.Spikes(SPIKES, **binned),
                          window_size=1.0),
             ValueError, rf"`{word}` holds 1 spike time that is NaN or infinite, in channel 0.")
    if not over_time:
        mixed = np.array([['a', 3]] * 240, dtype=object)
        _refused(lambda: call(nmi.Categorical(mixed), nmi.Categorical(LABELS), window_size=4), TypeError,
                 rf"The labels of `{word}` cannot be sorted. .* They are of the types int and str.")
        _refused(lambda: call(X[:, 0], X), nmi.exceptions.DataShapeError,
                 rf"`{word}` holds the rows of the call as given, of shape \(samples, channels\) or \(samples, "
                 rf"channels, window\). It is a 1-D array. The rows of one channel are the column data\[:, None\]")


@pytest.mark.parametrize('faulty', ['a', 'b', 'c'])
def test_each_signal_of_a_custom_quantity_is_checked_under_the_name_that_the_caller_gave(no_training, faulty):
    """Every signal of a dict of signals passes the checks of one stream. The refusal names the signal with its key."""
    trains = {name: [np.r_[np.nan, SPIKES[0]]] if name == faulty else [SPIKES[0]] for name in 'abc'}
    signals = {name: nmi.Spikes(train, bin_size=0.5) for name, train in trains.items()}
    spec = {'A': [('a', -1)], 'B': [('b', 0)], 'C': [('c', -1)]}
    _refused(lambda: nmi.custom_quantity(signals, spec, **KSG), ValueError,
             rf"`{faulty}` holds 1 spike time that is NaN or infinite, in channel 0.")


def test_values_that_read_as_numbers_run_as_rows_and_as_a_signal_under_a_window():
    """Bools and objects that are numbers read as numbers. A call takes them as rows built already and as the record
    of a signal that its window cuts, and it returns what it returns for the same values as floats."""
    floats, seeded = (X > 0).astype(float), dict(seed=0, **KSG)
    for values in (X > 0, (X > 0).tolist(), floats.astype(object)):
        assert nmi.mi(np.asarray(values), Y, **seeded).estimate == nmi.mi(floats, Y, **seeded).estimate
        of_floats = nmi.mi(nmi.Continuous(floats), nmi.Continuous(Y), window_size=2, **seeded).estimate
        assert nmi.mi(nmi.Continuous(values), nmi.Continuous(Y), window_size=2, **seeded).estimate == of_floats
    of_floats = nmi.mi(nmi.Continuous(torch.tensor(floats)), nmi.Continuous(torch.tensor(Y)), window_size=2,
                       **seeded).estimate
    assert nmi.mi(nmi.Continuous(torch.tensor(X > 0)), nmi.Continuous(torch.tensor(Y)), window_size=2,
                  **seeded).estimate == of_floats


@pytest.mark.parametrize('text', [['1', '2', '10'], [b'1', b'2', b'3'], [0, '1', 2.0]],
                         ids=['text of digits', 'bytes of digits', 'numbers and text'])
def test_text_among_objects_is_no_number(text):
    """An array of objects reads as numbers when each object is a number. Text is refused also where it spells a
    number, in each form of a continuous signal: a record under a window, a plain array under a window, rows built
    already and the third signal of a call. Text as labels is no fault (tests/test_labels.py)."""
    values = np.empty((len(LABELS), 1), dtype=object)
    for row, label in enumerate(np.ravel(LABELS)):
        values[row, 0] = text[int(label) % 3]
    floats = np.ravel(LABELS)[:, None].astype(float)
    for call, word in [(lambda: nmi.mi(nmi.Continuous(values), nmi.Continuous(floats), window_size=1, **KSG), 'x'),
                       (lambda: nmi.mi(values, floats, window_size=1, **KSG), 'x'),
                       (lambda: nmi.mi(values, floats, **KSG), 'x'),
                       (lambda: nmi.conditional_mi(floats, floats, given=nmi.Continuous(values), window_size=1,
                                                   **KSG), 'given')]:
        _refused(call, TypeError, rf"`{word}` must contain numeric data and holds type object.")


def test_objects_that_are_numbers_read_as_the_floats_of_their_values():
    """Each kind of object that is a number gives the estimate of the same values as floats, and None among them is
    refused as a value that is not finite."""
    import decimal
    import fractions
    floats = np.ravel(LABELS)[:, None].astype(float)
    of_floats = nmi.mi(nmi.Continuous(floats), nmi.Continuous(Y[:len(floats)]), window_size=1, seed=0, **KSG).estimate
    for kind in (float, int, decimal.Decimal, fractions.Fraction, np.float32):
        values = np.empty(floats.shape, dtype=object)
        for row, value in enumerate(np.ravel(LABELS)):
            values[row, 0] = kind(int(value))
        assert nmi.mi(nmi.Continuous(values), nmi.Continuous(Y[:len(floats)]), window_size=1, seed=0,
                      **KSG).estimate == of_floats
    values[0, 0] = None
    _refused(lambda: nmi.mi(nmi.Continuous(values), nmi.Continuous(Y[:len(floats)]), window_size=1, **KSG),
             ValueError, r"`x` holds 1 value that is NaN or infinite, in channel 0.")


def test_nan_and_infinity_are_refused(no_training):
    """A NaN is refused for every number. Infinity is refused where the code cannot use it, as for a share."""
    _refused(lambda: nmi.mi(X, Y, evaluation=nmi.Evaluation(peak_fraction=float('nan')), **NET), ValueError,
             r"nmi.Evaluation\(peak_fraction=...\) must be a finite number of at least 0.0 and at most 1.0. It is "
             r"nan.")
    _refused(lambda: nmi.mi(X, Y, model=nmi.Model(dropout=float('inf')), **NET), ValueError,
             r"nmi.Model\(dropout=...\) must be a finite number of at least 0.0 and at most 1.0. It is inf.")
    _refused(lambda: nmi.mi(X, Y, rigorous=nmi.Rigorous(max_failed_fraction=float('nan')), **KSG), ValueError,
             r"nmi.Rigorous\(max_failed_fraction=...\) must be a finite number")
    _refused(lambda: nmi.mi(X, Y, estimator=nmi.Estimator('smile', clip=float('nan')), **NET), ValueError,
             r"nmi.Estimator\('smile', clip=...\) must be a number of at least 0.0 or 'none'. It is nan.")


def test_a_share_above_one_is_refused(no_training):
    """A setting that is a share of a whole, of the epochs, of the rungs or of the slots, lies between 0 and 1."""
    _refused(lambda: nmi.mi(X, Y, evaluation=nmi.Evaluation(peak_fraction=1.5), **NET), ValueError,
             r"nmi.Evaluation\(peak_fraction=...\) must be a number of at least 0.0 and at most 1.0. It is 1.5.")
    _refused(lambda: nmi.mi(X, Y, rigorous=nmi.Rigorous(max_failed_fraction=1.5), **KSG), ValueError,
             r"nmi.Rigorous\(max_failed_fraction=...\) must be a number of at least 0.0 and at most 1.0. It is 1.5.")
    _refused(lambda: nmi.mi(nmi.Spikes(SPIKES, start_pad_fraction=1.5), nmi.Spikes(SPIKES), window_size=1.0, **KSG),
             ValueError, r"nmi.Spikes\(start_pad_fraction=...\) of `x` must be a number of at least 0.0 and at most "
                         r"1.0. It is 1.5.")


def test_a_word_of_a_choice_in_a_grid_is_checked(no_training):
    """A word in a grid takes the choices of its setting, as the same word in its group does."""
    _refused(lambda: nmi.mi(X, Y, sweep_grid={'split_method': ['blocked', 'foo']}, **NET), ValueError,
             r"nmi.Split\(split_method=...\) in sweep_grid must be one of 'blocked' or 'random'. It is 'foo'.")
    _refused(lambda: nmi.mi(X, Y, sweep_grid={'estimator': ['KSG']}, **QUIET), ValueError,
             r"nmi.Estimator\(name=...\) in sweep_grid must be one of 'infonce', .* It is 'KSG'.")
    _refused(lambda: nmi.mi(X, Y, sweep_grid={'estimator': [nmi.Estimator('ksg')]}, **QUIET), TypeError,
             r"nmi.Estimator\(name=...\) in sweep_grid must be one of .* It is Estimator\('ksg'\).")
    _refused(lambda: nmi.mi(X, Y, sweep_grid={'critic': ['sep']}, **NET), ValueError,
             r"nmi.Model\(critic=...\) in sweep_grid must be one of 'separable', 'hybrid' or 'concat'. It is 'sep'.")


def test_a_word_that_no_reader_compared_is_refused(no_training):
    """A word that the code compared with one word only, so that any other word ran as that word or as off."""
    _refused(lambda: nmi.coding_precision(X, Y, corruption_levels=[0.0, 3.0], corrupted_signal='foo', **NET),
             ValueError, r"coding_precision\(corrupted_signal=...\) must be one of 'x', 'y' or 'both'. It is 'foo'.")
    _refused(lambda: nmi.mi(X, Y, training=nmi.Training(max_epochs=1, use_mixed_precision='foo'), **QUIET),
             ValueError, r"nmi.Training\(use_mixed_precision=...\) must be one of True, False or 'auto'. It is 'foo'.")


def test_a_group_of_a_spec_that_would_be_left_out_is_refused(no_training):
    """A spec of custom_quantity takes the groups 'A', 'B' and 'C' only, so a group 'c' is no condition."""
    _refused(lambda: nmi.custom_quantity({'x': X, 'y': Y, 'w': W}, {'A': [('x', 0)], 'B': [('y', 0)],
                                                                    'c': [('w', 0)]}, **KSG),
             ValueError, r"A spec takes the groups 'A', 'B' and 'C'. This spec also has 'c'. The call would leave it out.")


@pytest.mark.parametrize('chunks', [[1, 2.5, 3], [0, 1, 2], [], [1], [1, 1]])
def test_the_values_of_n_chunks_are_checked(no_training, chunks):
    """A line of the fit of the ladder needs two different values of gamma, each a whole number of at least 1. A value
    that stands twice is no fault, because the fit counts the different values."""
    _refused(lambda: nmi.mi(X, Y, rigorous=nmi.Rigorous(n_chunks=chunks), **KSG), ValueError,
             r"nmi.Rigorous\(n_chunks=...\) must be None or a range or a list of whole numbers of at least 1 that holds "
             r"at least 2 different values.")


def test_an_empty_list_is_refused(no_training):
    """A list of windows, of pairs or of corruption levels needs one value at least."""
    _refused(lambda: nmi.transfer_entropy(source=X, target=Y, history_window=[], **KSG), ValueError,
             r"history_window is an empty list. It needs one value at least.")
    _refused(lambda: nmi.mi(X, pairwise=[], **KSG), TypeError,
             r"pairwise=... must be True, for every pair of channels, or a list of one or more pairs of channel "
             r"indices, as in pairwise=\[\(0, 1\), \(2, 5\)\]. It is \[\].")
    _refused(lambda: nmi.coding_precision(X, Y, corruption_levels=[], **NET), ValueError,
             r"coding_precision\(corruption_levels=...\) must be a list of one or more numbers of at least 0.0. It "
             r"is \[\].")


def test_a_pair_names_two_channels_of_the_signals():
    """A channel that the signal does not have and a channel with itself among the channels of one signal are
    refused. With a second signal, channel 1 of `x` and channel 1 of `y` are a pair."""
    _refused(lambda: nmi.mi(X, pairwise=[(0, 9)], **KSG), ValueError,
             r"pairwise=... must be a list of pairs, each of two channels of `x` from 0 to 2. It is \[\(0, 9\)\].")
    _refused(lambda: nmi.mi(X, pairwise=[(0, -1)], **KSG), ValueError,
             r"pairwise=... must be a list of pairs, each of two channels of `x` from 0 to 2. It is \[\(0, -1\)\].")
    _refused(lambda: nmi.mi(X, pairwise=[(1, 1)], **KSG), ValueError,
             r"pairwise=... must be a list of pairs of two different channels of `x`. It is \[\(1, 1\)\]. The pairs of "
             r"the channels of one signal fill a matrix with a zero diagonal.")
    assert np.isfinite(nmi.mi(X, Y, pairwise=[(1, 1)], **KSG).dataframe['estimate_mean'].iloc[0])


def test_custom_split_indices_address_the_rows_of_the_task():
    """An index beyond the rows and an empty set are refused, and two sets that share rows warn. A gap that leaves
    no training row is refused with the setting."""
    def split(train, test):
        return lambda: nmi.mi(X, Y, split=nmi.Split(train_indices=train, test_indices=test), **NET)
    _refused(split([0, 1, 999], list(range(150, 240))), ValueError,
             r"nmi.Split\(train_indices=...\) must be a list of one or more indices of the 240 rows, from 0 to 239. It "
             r"is \[0, 1, 999\].")
    _refused(split([], list(range(150, 240))), ValueError,
             r"nmi.Split\(train_indices=...\) must be a list of one or more indices of the 240 rows, from 0 to 239. It "
             r"is \[\]. The network needs rows to train on.")
    with pytest.warns(UserWarning, match=r"Split\(train_indices=...\) and Split\(test_indices=...\) share 10 rows"):
        split(list(range(160)), list(range(150, 240)))()
    _refused(lambda: nmi.mi(X, Y, split=nmi.Split(split_gap_fraction=100.0), **NET), ValueError,
             r"Split\(split_gap_fraction=100\) leaves a gap of .* so no row is left to train on.")


@pytest.mark.parametrize('widths', [[16, 0], [16, -4], ['a']])
def test_the_items_of_a_list_of_widths_are_checked(no_training, widths):
    """Each width of a list holds a unit at least."""
    _refused(lambda: nmi.mi(X, Y, model=nmi.Model(hidden_dim=widths), **NET), ValueError,
             r"nmi.Model\(hidden_dim=...\) must be a whole number of at least 1 or a list of whole numbers of at "
             r"least 1.")


@pytest.mark.parametrize('given, kind', [('a', "the string 'a'"), (5, 'of the type int')])
def test_a_signal_of_another_kind_is_refused(no_training, given, kind):
    """The conditioning signal is checked as the first two signals are."""
    _refused(lambda: nmi.conditional_mi(X, Y, given=given, **KSG), TypeError,
             r"`given` must be array-like \(a numpy array, a torch.Tensor, a list, a tuple or a table of pandas\) or a "
             rf"record of a signal, such as nmi.Continuous\(data\). It is {kind}.")


@pytest.mark.parametrize('names', [['a'], ['a', 'b', 'c', 'd'], 'abc', 5])
def test_the_channel_names_give_one_name_for_each_channel(no_training, names):
    """A record gives one name for each of its channels, so a heatmap of the pairs labels every channel."""
    _refused(lambda: nmi.mi(nmi.Continuous(X, channel_names=names), pairwise=True, window_size=5, **KSG), ValueError,
             r"nmi.Continuous\(channel_names=...\) of `x` must be a list of 3 names, one for each channel.")


def test_the_keys_of_a_dict_of_settings_are_checked(no_training):
    """A key that the optimiser, the scheduler or an augmentation does not take gets the message of the rule on a
    name, before any work."""
    _refused(lambda: nmi.mi(X, Y, training=nmi.Training(max_epochs=1, optimizer_params={'lrr': 1}), **QUIET),
             TypeError, r"nmi.Training\(optimizer_params=...\) takes no setting `lrr` beside "
                        r"nmi.Training\(optimizer='adam'\).")
    _refused(lambda: nmi.mi(X, Y, training=nmi.Training(max_epochs=1, scheduler='step', scheduler_params={'foo': 1}),
                            **QUIET),
             TypeError, r"nmi.Training\(scheduler_params=...\) takes no setting `foo` beside "
                        r"nmi.Training\(scheduler='step'\).")
    _refused(lambda: nmi.mi(X, Y, training=nmi.Training(max_epochs=1, augmentation_params={'foo': 1}), **QUIET),
             TypeError, r"nmi.Training\(augmentation_params=...\) has no augmentation `foo`.")
    _refused(lambda: nmi.mi(X, Y, training=nmi.Training(max_epochs=1, augmentation_params={'gaussian_noise': {'sd': 1}}),
                            **QUIET),
             TypeError, r"The augmentation 'gaussian_noise' of nmi.Training\(augmentation_params=...\) has no setting "
                        r"`sd`.")


def test_more_choices_are_checked_before_any_work(no_training):
    """The tracked rows, the evaluated rows and the corruption method are checked before any work."""
    _refused(lambda: nmi.mi(X, Y, output=nmi.Output(track_embeddings='foo'), **NET), ValueError,
             r"nmi.Output\(track_embeddings=...\) must be True or False, None, a whole number of at least 0, a number "
             r"of at least 0.0 and at most 1.0 or 'full'. It is 'foo'.")
    _refused(lambda: nmi.mi(X, Y, output=nmi.Output(track_train_mi='foo'), **NET), ValueError,
             r"nmi.Output\(track_train_mi=...\) must be True or False")
    _refused(lambda: nmi.mi(X, Y, evaluation=nmi.Evaluation(train_eval_rows='foo'), **NET), ValueError,
             r"nmi.Evaluation\(train_eval_rows=...\) must be a whole number of at least 1, 'full' or None. It is 'foo'.")
    _refused(lambda: nmi.coding_precision(X, Y, corruption_levels=[0.0, 0.5], corruption_method='foo', **NET),
             ValueError, r"coding_precision\(corruption_method=...\) must be one of 'rounding' or 'noise'. It is 'foo'.")


def test_a_count_outside_its_range_is_refused(no_training):
    """A count of draws, of workers or a corruption level below its bound is refused."""
    _refused(lambda: nmi.coding_precision(X, Y, corruption_levels=[0.0, 0.5], corruption_method='noise',
                                          n_noise_draws=0, **NET),
             ValueError, r"coding_precision\(n_noise_draws=...\) must be a whole number of at least 1. It is 0.")
    _refused(lambda: nmi.mi(X, Y, n_workers=-1, **KSG), ValueError,
             r"n_workers=... must be a whole number of at least 1. It is -1.")
    _refused(lambda: nmi.coding_precision(X, Y, corruption_levels=[0.0, -1.0], **NET), ValueError,
             r"coding_precision\(corruption_levels=...\) must be a list of one or more numbers of at least 0.0. It is "
             r"\[0.0, -1.0\].")


def test_a_refusal_for_data_too_short_names_the_setting():
    """A window, a history or a stride that the data cannot hold is refused with the setting that asks for it."""
    _refused(lambda: nmi.mi(X, Y, window_size=1000, **KSG), ValueError,
             r"hold no window of 1000 samples .* A shorter window_size or step_size gives windows.")
    _refused(lambda: nmi.transfer_entropy(source=X, target=Y, history_window=1000, **KSG), ValueError,
             r"The offsets that history_window=1000 and future_window=1 set span -1000 to 0 steps")
    _refused(lambda: nmi.transfer_entropy(source=X, target=Y, history_window=2, stride=1000, **KSG), ValueError,
             r"too few to keep one row in every 1000 \(stride=1000\)")
    _refused(lambda: nmi.dimensionality(X, embedding_dims=[1], n_restarts=1, reference_dim=2,
                                        channel_split_method='lagged', temporal_lag=1000, **NET),
             ValueError, r"dimensionality\(temporal_lag=...\) must be shorter than the 240 samples of `x`")


def test_a_numpy_number_is_the_number_of_python():
    """A NumPy number, bool or string counts as the one of Python, in a group, a grid, a list, a lag and an argument
    of the call, as a count takes a NumPy integer."""
    numbers = dict(training=nmi.Training(max_epochs=np.int64(1), learning_rate=np.float32(1e-3)), **QUIET)
    assert len(nmi.mi(X, Y, **numbers).dataframe) == 1
    assert len(nmi.mi(X, Y, lag=np.arange(3), equalize_rows=np.bool_(True), seed=np.int64(3), **KSG).dataframe) == 3
    assert len(nmi.mi(X, Y, sweep_grid={'max_epochs': list(np.arange(1, 3))}, **QUIET).dataframe) == 2
    assert len(nmi.mi(X, Y, rigorous=nmi.Rigorous(n_chunks=list(np.arange(1, 4))), **KSG).dataframe) == 1
    assert len(nmi.mi(X, Y, model=nmi.Model(hidden_dim=[np.int64(8), 4]), **NET).dataframe) == 1


def test_values_that_the_code_can_use_run():
    """A value that the meaning of its setting allows runs: a repeated value of gamma, a fit that asks for fewer
    points, a threshold of 0 for a warning and one row for the training estimate."""
    assert len(nmi.mi(X, Y, rigorous=nmi.Rigorous(n_chunks=[1, 1, 2, 3], min_fit_points=1), **KSG).dataframe) == 1
    assert len(nmi.mi(X, Y, evaluation=nmi.Evaluation(train_eval_rows=1), **NET).dataframe) == 1
    with pytest.warns(UserWarning, match=r"nmi.Categorical\(encoding_method='full_trajectory'\) gives each window"):
        nmi.mi(nmi.Categorical(LABELS, sample_rate=100.0, encoding_method='full_trajectory',
                               warn_encoding_width_above=0),
               nmi.Continuous(Y, sample_rate=100.0), window_size=0.05, **KSG)


def test_the_device_of_the_networks_is_checked_where_a_network_trains():
    """A call that trains no network does not read the device of the networks, so it does not check it against this
    machine. Its kind is checked in every call, and the device that holds the rows must be on this machine."""
    absent = next((device for device in ('cuda', 'mps') if device not in nmi.devices.devices_of_this_machine()), None)
    if absent is None:
        pytest.skip("This machine has every kind of device.")
    assert len(nmi.mi(X, Y, device=absent, **KSG).dataframe) == 1
    _refused(lambda: nmi.mi(X, Y, device=absent, **NET), ValueError,
             rf"device=... must be a device of this machine, .* It is '{absent}'.")
    _refused(lambda: nmi.mi(X, Y, training=nmi.Training(dataset_device=absent), **KSG), ValueError,
             rf"nmi.Training\(dataset_device=...\) must be 'auto' or a device of this machine, .* It is '{absent}'.")


def test_the_public_functions_that_read_a_setting_check_it():
    """The functions of the estimators, extract_embeddings, create_dataset and build_critic check what they read
    with the entries that a call reads, and a parameter of a quantity has the same form."""
    _refused(lambda: nmi.estimators.ksg.ksg_mi(X, Y, n_neighbors=-1), ValueError,
             r"ksg_mi\(n_neighbors=...\) must be a whole number of at least 1. It is -1.")
    _refused(lambda: nmi.data.create_dataset(X, Y, window_size=2, device='tpu'), ValueError,
             r"create_dataset\(device=...\) must be a device of the kind 'cpu', 'cuda' or 'mps'. It is 'tpu'.")
    _refused(lambda: nmi.models.factory.build_critic('hybrid', dict(input_dim_x=3, input_dim_y=3, embedding_dim=4,
                                                                    hidden_dim=8, n_layers=2, hidden_dim_head=[])),
             ValueError, r"nmi.Model\(hidden_dim_head=...\) must be a whole number of at least 1, a list of one or more "
                         r"whole numbers of at least 1 or None. It is \[\].")
    _refused(lambda: nmi.transfer_entropy(source=X, target=Y, history_window=2, both_directions='yes', **KSG),
             TypeError, r"transfer_entropy\(both_directions=...\) must be True or False. It is 'yes'.")


def test_rows_too_few_for_the_split_of_dimensionality_are_refused_with_the_reason():
    """dimensionality() splits its rows once for all its fits. A lagged split that leaves one row gives
    no split, and the refusal names the lag."""
    _refused(lambda: nmi.dimensionality(X[:200], channel_split_method='lagged', temporal_lag=199, embedding_dims=[1],
                                        n_restarts=1, reference_dim=2, **NET),
             ValueError, r"Split\(train_fraction=0.9\) of 1 row is less than one row, so no row is left to train on. "
                         r"More data leaves training rows. dimensionality\(temporal_lag=199\) leaves 1 row.")
