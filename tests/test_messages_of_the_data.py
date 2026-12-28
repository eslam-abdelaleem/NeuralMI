# tests/test_messages_of_the_data.py
"""A message about a signal says what the call received and what the library needs, in the names of the call.

- A setting that the record of a signal writes and that the call does not read gets a warning with the reason.
- An irregular first interval of the time stamps gives one warning for each signal, with and without a ``sample_rate``.
- A step without a window and a window without a raw signal are refused with the settings of the call and the reason.
- Each message names a signal by the argument that took it. A bin that is longer than the window gives one warning.
- ``create_dataset`` and ``build_offset_arrays`` refuse a signal without data and an object that is no signal with the
  message of a call. ``build_offset_arrays`` refuses what ``create_dataset`` refuses and reads the forms that a call
  reads. A list of parts with different shapes and a list of words are refused with their own reasons.
- A message writes a function of the caller by its name.
- The text of a record counts the samples and the channels of its data, for a list as for an array.
- The shift of the windows on a grid in time is a draw of torch.
- The probability of ``channel_dropout`` is called ``prob``. A refused setting names the augmentations that have it.
- A signal of one axis is refused with the form that the function of the call reads.
- A hint is another name than the one that the call writes. It can name an augmentation, a setting of an augmentation or
  an argument of a transform.
- The line of the data check gives a constant signal the scale 0.
- A spec of another form is refused with the form of a spec. A signal that no group of the spec reads is left out with
  a warning that names it.
- The pairs of a conditional quantity read the third signal at the lag of the call.
- A refusal for too little data and a refusal of a signal for its shape have the class that the page names.
- A signal without a sample in the stretch of time that the signals share stops the call with this reason.
"""
import io
import logging
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

import neural_mi as nmi
from neural_mi.data import build_offset_arrays, create_dataset
from neural_mi.data.shifters import GridShifter
from neural_mi.defaults import AUGMENTATION_DEFAULTS
from neural_mi.estimators import ksg_mi
from neural_mi.places import class_place, function_place, grid_place, name_error
from neural_mi.transforms import PCA

GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
SMALL = dict(model=nmi.Model(hidden_dim=4, n_layers=1, embedding_dim=2), show_progress=False, seed=0, device='cpu')
_rng = np.random.default_rng(0)
X = _rng.normal(size=(400, 2))
Y = X @ np.array([[1.0, 0.3], [0.2, 1.0]]) + _rng.normal(size=(400, 2))
W = X[:, :1] + _rng.normal(size=(400, 1))
ROWS = X[:, :, None]
LABELS = _rng.integers(0, 3, (400, 1))
CLOCK = np.arange(400) / 100
JITTER = CLOCK + _rng.uniform(-1e-3, 1e-3, 400)
FIRST = np.concatenate([[-0.05], CLOCK[1:]])
LATE = CLOCK + 0.004 * (np.arange(400) > 0)          # a first interval of 1.4 periods
SHORT_PAUSE = CLOCK + 0.004 * (np.arange(400) > 202)          # one pause of 1.4 periods
UNEVEN = [np.zeros((400, 2)), np.zeros((400, 1))]
WORDS = np.array(['left', 'up', 'down'])[LABELS[:, 0]]
SPIKES = [np.sort(_rng.uniform(0, 4, 60)) for _ in range(3)]
BURST = SPIKES + [np.sort(_rng.uniform(0, 4, 900))]
STANDARD = nmi.Preprocessing(channel_transform='std')
SPEC = {'A': [('x', -1)], 'B': [('x', 0)]}


def _said(fn):
    """The result of ``fn()``, the lines of the log and the texts of the warnings."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    nmi.logger.addHandler(handler)
    nmi.set_verbosity('debug')
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = fn()
    finally:
        nmi.set_verbosity('warning')
        nmi.logger.removeHandler(handler)
    return result, stream.getvalue().splitlines(), [str(w.message) for w in caught]


def _unread(fn):
    return [text for text in _said(fn)[2] if 'given but not used' in text]


def _scales(fn):
    """What the line of the data check says about the scale of the signals of ``fn()``."""
    return [line.split('Their scale is ')[1] for line in _said(fn)[1] if 'Their scale is ' in line]


def _refusal(fn):
    """The type and the text of the error of ``fn()``."""
    with pytest.raises(Exception) as error:
        fn()
    return type(error.value).__name__, str(error.value)


class TestTheSettingsOfARecordThatACallDoesNotRead:
    """A setting that is accepted is read. A setting that the call does not read gets a warning that names it. The
    warning says what the setting does and why the call does not read it (``reference/MESSAGES.md``)."""

    FIRST_INTERVAL = ("warn_period_deviation_above. warn_period_deviation_above compares the first interval between "
                      "two time stamps with the median interval.")

    @pytest.mark.parametrize('record, text', [
        (nmi.Continuous(X, warn_period_deviation_above=0.01),
         f"nmi.Continuous() of the signal `x` given but not used: {FIRST_INTERVAL} The signal has no time stamps."),
        (nmi.Continuous(X, interpolation_method='linear', warn_bridged_fraction_above=0.2),
         "nmi.Continuous() of the signal `x` given but not used: warn_bridged_fraction_above. "
         "warn_bridged_fraction_above counts the values that an interpolation fills in a pause between two time "
         "stamps. The signal has no time stamps."),
        (nmi.Categorical(LABELS, warn_encoding_width_above=1),
         "nmi.Categorical() of the signal `x` given but not used: warn_encoding_width_above. "
         "warn_encoding_width_above counts the columns of a window under encoding_method='full_trajectory'. The "
         "signal has another encoding_method."),
        (nmi.Categorical(LABELS, min_coverage_fraction=0.5),
         "nmi.Categorical() of the signal `x` given but not used: min_coverage_fraction. min_coverage_fraction sets "
         "the share of the slots of a window that must hold a label. The call cuts the windows by sample number, so "
         "every slot holds a label."),
    ], ids=['the first interval', 'filled values', 'a wide encoding', 'the share of the labels'])
    def test_a_signal_without_time_stamps(self, record, text):
        said = _unread(lambda: nmi.mi(record, nmi.Continuous(Y), window_size=5, **KSG))
        assert said == [f"Settings of {text} Remove it from the record."]

    def test_time_stamps_on_one_regular_clock(self):
        x = nmi.Continuous(X, timestamps=CLOCK, warn_period_deviation_above=0.01)
        said = _unread(lambda: nmi.mi(x, nmi.Continuous(Y, timestamps=CLOCK), window_size=0.05, **KSG))
        assert said == [f"Settings of nmi.Continuous() of the signal `x` given but not used: {self.FIRST_INTERVAL} The "
                        f"signal has time stamps on a regular clock, so the call cuts the windows by sample number. "
                        f"Remove it from the record."]

    def test_time_stamps_on_one_regular_clock_beside_a_sample_rate(self):
        x = nmi.Continuous(X, timestamps=CLOCK, sample_rate=100, gap_factor=1.2)
        said = _unread(lambda: nmi.mi(x, nmi.Continuous(Y, timestamps=CLOCK, sample_rate=100), window_size=0.05, **KSG))
        assert said == ["Settings of nmi.Continuous() of the signal `x` given but not used: gap_factor. gap_factor "
                        "sets which pause between two time stamps is a hole. The signal has time stamps on a regular "
                        "clock, so the call cuts the windows by sample number. Remove it from the record."]

    @pytest.mark.parametrize('gap', [1.2, 1.5])
    def test_a_short_pause_beside_a_sample_rate(self, gap):
        """The time stamps lie on no regular clock. ``gap_factor`` says whether their pause of 1.4 periods is a hole."""
        x = nmi.Continuous(X, timestamps=SHORT_PAUSE, sample_rate=100, gap_factor=gap)
        assert _unread(lambda: create_dataset(x, window_size=0.05)) == []
        assert _unread(lambda: nmi.mi(x, nmi.Continuous(Y, timestamps=SHORT_PAUSE, sample_rate=100), window_size=0.05,
                                      **KSG)) == []

    @pytest.mark.parametrize('record', [
        nmi.Continuous(X, timestamps=JITTER, warn_period_deviation_above=0.5, gap_factor=2.5),
        nmi.Continuous(X, timestamps=JITTER, interpolation_method='linear', warn_bridged_fraction_above=0.2),
        nmi.Categorical(LABELS, timestamps=JITTER, encoding_method='full_trajectory', warn_encoding_width_above=100,
                        min_coverage_fraction=0.5),
        nmi.Spikes(SPIKES, padding_value=-1.0, burst_factor=9.0, drop_empty_windows=True),
        nmi.Spikes(SPIKES, bin_size=0.01, convert_counts_to_rates=True, drop_empty_windows=False),
    ], ids=['time stamps', 'an interpolation', 'labels', 'spike times', 'counts'])
    def test_a_setting_that_the_call_reads_gets_no_warning(self, record):
        """This test pins calls without the warning."""
        assert _unread(lambda: nmi.mi(record, nmi.Continuous(Y, timestamps=CLOCK), window_size=0.05, **KSG)) == []

    def test_signals_with_the_same_unread_settings_share_one_warning(self):
        said = _unread(lambda: nmi.conditional_mi(nmi.Continuous(X, gap_factor=3), nmi.Continuous(Y, gap_factor=3),
                                                  given=nmi.Continuous(W), window_size=5, **KSG))
        assert said == ["Settings of nmi.Continuous() of the signals `x` and `y` given but not used: gap_factor. "
                        "gap_factor sets which pause between two time stamps is a hole. The signals have no time "
                        "stamps. Remove it from the records."]

    def test_the_settings_of_the_other_form_of_a_spike_record(self):
        x = nmi.Spikes(SPIKES, bin_size=0.05, padding_value=0.0, burst_factor=9.0)
        said = _unread(lambda: nmi.mi(x, nmi.Spikes(SPIKES, bin_size=0.05), window_size=0.1, **KSG))
        assert said == ["Settings of nmi.Spikes() of the signal `x` given but not used: padding_value and "
                        "burst_factor. padding_value and burst_factor are read only without bin_size, where each "
                        "window holds the spike times. With bin_size a window holds the counts of its bins, so "
                        "nmi.Spikes() does not read them. Remove them from the record."]

    @pytest.mark.parametrize('record, grid', [
        (nmi.Continuous(X, timestamps=JITTER, warn_bridged_fraction_above=0.2),
         {'interpolation_method': [None, 'linear']}),
        (nmi.Spikes(SPIKES, convert_counts_to_rates=True), {'bin_size': [0.01, 0.025]}),
    ], ids=['an interpolation in one configuration', 'a bin in every configuration'])
    def test_a_configuration_of_a_grid_that_reads_the_setting(self, record, grid):
        """``reference/MESSAGES.md`` says "a setting is listed when no configuration reads it"."""
        assert _unread(lambda: nmi.mi(record, nmi.Continuous(Y, timestamps=JITTER), window_size=0.05, sweep_grid=grid,
                                      **KSG)) == []

    def test_a_grid_without_a_configuration_that_reads_the_setting(self):
        said = _unread(lambda: nmi.mi(nmi.Spikes(SPIKES, padding_value=-1.0), nmi.Continuous(Y, timestamps=CLOCK),
                                      window_size=0.05, sweep_grid={'bin_size': [0.01, 0.025]}, **KSG))
        assert len(said) == 1
        assert said[0].startswith("Settings of nmi.Spikes() of the signal `x` given but not used: padding_value. ")

    def test_create_dataset_that_keeps_every_window(self):
        def said(drop):
            return _unread(lambda: create_dataset(nmi.Spikes(SPIKES, drop_empty_windows=drop), window_size=0.05,
                                                  keep_every_window=True))
        assert said(False) == []
        assert said(True) == ["Settings of nmi.Spikes() of the signal `x` given but not used: drop_empty_windows. "
                              "drop_empty_windows leaves out the windows without a spike. "
                              "create_dataset(keep_every_window=True) keeps every window of the grid. Remove it from "
                              "the record."]


class TestTheFirstIntervalOfTheTimeStamps:
    """``reference/PARAMETERS.md`` says of ``warn_period_deviation_above`` "The call warns when the first interval of
    the time stamps differs from the median interval by more than this fraction of the median interval." The warning
    gives the period that the windows read. A call that prepares its rows several times raises it once for each signal,
    so no line counts how often it was raised."""

    @staticmethod
    def _first(call):
        return [text for text in _said(call)[2] if 'first inter-sample interval' in text]

    @staticmethod
    def _text(signal, period):
        return (f"The first inter-sample interval of the signal `{signal}` (0.014) differs from the median (0.01) by "
                f"more than nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the "
                f"period {period}. Check your time stamps for boundary artifacts.")

    @pytest.mark.parametrize('rate, period', [
        ({}, '0.01001, the mean of the intervals of one period'), ({'sample_rate': 100}, '0.01 of sample_rate=100'),
    ], ids=['time stamps', 'time stamps and a sample_rate'])
    def test_the_period_that_the_windows_read(self, rate, period):
        """The case without a rate pins the text."""
        x, y = nmi.Continuous(X, timestamps=LATE, **rate), nmi.Continuous(Y, timestamps=LATE, **rate)
        assert self._first(lambda: create_dataset(x, window_size=0.05)) == [self._text('x', period)]
        assert self._first(lambda: nmi.mi(x, y, window_size=0.05, **KSG)) == [
            self._text('x', period), self._text('y', period)]

    @pytest.mark.parametrize('rate', [{}, {'sample_rate': 100}], ids=['time stamps', 'time stamps and a sample_rate'])
    @pytest.mark.parametrize('call, signals', [
        (lambda x, y, w: nmi.mi(x, y, window_size=0.05, lag=[0, 0.05], **KSG), 'xy'),
        (lambda x, y, w: nmi.mi(x, y, sweep_grid={'window_size': [0.05, 0.1]}, **KSG), 'xy'),
        (lambda x, y, w: nmi.mi(x, y, sweep_grid={'window_size': [0.05, 0.1]}, equalize_rows=True, **KSG), 'xy'),
        (lambda x, y, w: nmi.mi(x, pairwise=True, window_size=0.05, **KSG), 'x'),
        (lambda x, y, w: nmi.mi(x, pairwise=True, window_size=0.05, lag=[0, 0.05], **KSG), 'x'),
        (lambda x, y, w: nmi.mi(x, y, window_size=0.02, rigorous=True, **GAUSSIAN), 'xy'),
        (lambda x, y, w: nmi.mi(x, y, window_size=0.05, permutation=nmi.Permutation(n_permutations=2), **KSG), 'xy'),
        (lambda x, y, w: nmi.conditional_mi(x, y, given=w, window_size=0.05, **KSG), ('x', 'y', 'given')),
        (lambda x, y, w: nmi.transfer_entropy(source=x, target=y, history_window=2, **KSG), ('source', 'target')),
        (lambda x, y, w: nmi.active_information_storage(x, history_window=[1, 2], **KSG), 'x'),
        (lambda x, y, w: nmi.dimensionality(x, window_size=0.05, training=nmi.Training(max_epochs=1), **SMALL), 'x'),
    ], ids=['a list of lags', 'a list of windows', 'equal rows', 'pairs', 'pairs under two lags', 'rigorous',
            'a permutation test', 'three signals', 'a function over time', 'a list of histories', 'dimensionality'])
    def test_a_call_raises_it_once_for_each_signal(self, call, signals, rate):
        x, y, w = (nmi.Continuous(data, timestamps=LATE, **rate) for data in (X, Y, W))
        said = self._first(lambda: call(x, y, w))
        assert [text.split('`')[1] for text in said] == list(signals)

    @pytest.mark.parametrize('rate', [{}, {'sample_rate': 100}], ids=['time stamps', 'time stamps and a sample_rate'])
    @pytest.mark.parametrize('call, signals', [
        (lambda x, y: create_dataset(x, window_size=0.05), 'x'),
        (lambda x, y: nmi.mi(x, y, window_size=0.05, **KSG), 'xy'),
        (lambda x, y: nmi.mi(x, y, window_size=0.05, lag=[0, 0.05], **KSG), 'xy'),
        (lambda x, y: nmi.mi(x, y, sweep_grid={'window_size': [0.05, 0.1]}, **KSG), 'xy'),
        (lambda x, y: nmi.transfer_entropy(source=x, target=y, history_window=4, **KSG), ('source', 'target')),
    ], ids=['create_dataset', 'mi', 'a list of lags', 'a list of windows', 'a function over time'])
    def test_a_call_without_a_row_raises_it_before_its_error(self, call, signals, rate):
        """These signals have a hole after every third sample, so every window and every row of a function over time
        crosses a hole. A wrong time stamp can be the reason why a call has no row."""
        holes = LATE + 0.05 * (np.arange(400) // 3)
        x, y = (nmi.Continuous(data, timestamps=holes, **rate) for data in (X, Y))

        def stopped():
            with pytest.raises(ValueError, match='^No (window|row of the quantity) is left'):
                call(x, y)
        assert [text.split('`')[1] for text in self._first(stopped)] == list(signals)


class TestAFunctionOfTheCaller:
    """A message says what the call received. It writes a function by its name, because the address of a function in
    the memory says nothing about it."""

    PAUSED = np.delete(np.arange(400), np.arange(100, 103))

    @staticmethod
    def _mine(result):
        def mine(timestamps, values, target_times):
            line = np.stack([np.interp(target_times, timestamps, column) for column in values.T], axis=1)
            return result(line)
        return mine

    def _call(self, result):
        x = nmi.Continuous(X[self.PAUSED], timestamps=CLOCK[self.PAUSED], gap_factor=6,
                           interpolation_method=self._mine(result))
        return lambda: nmi.mi(x, nmi.Continuous(Y, timestamps=CLOCK), window_size=0.05, **KSG)

    @pytest.mark.parametrize('result, returned', [
        (lambda line: line[:3], "an array of shape (3, 2)."),
        (lambda line: line * np.nan, "790 values that are NaN or infinite"),
    ], ids=['another shape', 'NaN'])
    def test_a_refusal(self, result, returned):
        kind, text = _refusal(self._call(result))
        assert kind == 'ValueError'
        assert text.startswith(f"nmi.Continuous(interpolation_method=mine) of the signal `x` returned {returned}")

    def test_a_warning_and_a_line_of_the_log(self):
        _, lines, said = _said(self._call(lambda line: line))
        assert [text for text in said if "nmi.Continuous(interpolation_method=mine) fills every pause of up to "
                                         "nmi.Continuous(gap_factor=6) periods." in text] != []
        assert [line for line in lines if "interpolation_method=mine reads them between samples." in line] != []

    def test_the_text_of_a_record(self):
        assert repr(nmi.Continuous(X, interpolation_method=self._mine(None))) == (
            'nmi.Continuous(400 samples × 2 channels, interpolation_method=mine)')
        assert repr(nmi.Continuous(X, interpolation_method='linear')).endswith("interpolation_method='linear')")


class TestAStepAndAWindowWithoutUse:
    """The message of a refusal says what the call received and what the library needs. It gives the reason."""

    @pytest.mark.parametrize('step', [{'step_size': 2}, {'step_fraction': 0.5}])
    @pytest.mark.parametrize('call', [lambda **step: create_dataset(X, X, **step),
                                      lambda **step: create_dataset(nmi.Continuous(X), **step),
                                      lambda **step: nmi.mi(X, Y, **step, **GAUSSIAN)],
                             ids=['create_dataset on rows', 'create_dataset on a record', 'mi'])
    def test_a_step_without_a_window(self, call, step):
        """The case of ``mi`` pins the text of a call."""
        name, = step
        assert _refusal(lambda: call(**step)) == (
            'ValueError', f"The call gives {name} without window_size. {name} moves the window that window_size sets, "
                          f"so pass window_size=... with it.")

    @pytest.mark.parametrize('window, given', [({'window_size': 5}, 'window_size sets'),
                                               ({'window_size': 5, 'step_size': 2}, 'window_size and step_size set')])
    @pytest.mark.parametrize('call', [lambda **window: create_dataset(ROWS, **window),
                                      lambda **window: nmi.mi(ROWS, ROWS, **window, **GAUSSIAN)],
                             ids=['create_dataset', 'mi'])
    def test_a_window_without_a_raw_signal(self, call, window, given):
        assert _refusal(lambda: call(**window)) == (
            'ValueError', f"{given} the window that cuts the rows of a raw signal. Every signal of this call holds "
                          f"rows that are built already, so the window has no signal to cut.")


class TestTheNameOfASignal:
    """A message says what the call received in the names of the call. A signal has the name of the argument that took
    it. One recording is the argument ``x``."""

    MESSAGES = {
        'a spike record under a transform': (
            lambda: nmi.transfer_entropy(source=nmi.Spikes(SPIKES, bin_size=0.05), history_window=1, **GAUSSIAN,
                                         target=nmi.Spikes(SPIKES, bin_size=0.05), preprocessing=STANDARD),
            "Preprocessing leaves `source`, a nmi.Spikes() signal, as it is."),
        'labels under a transform': (
            lambda: nmi.conditional_mi(X, Y, given=nmi.Categorical(LABELS), window_size=2, preprocessing=STANDARD,
                                       **GAUSSIAN),
            "Preprocessing leaves `given`, a nmi.Categorical() signal, as it is."),
        'rows under a filter in time': (
            lambda: nmi.conditional_mi(X[..., None], Y[..., None], given=W[..., None], **GAUSSIAN,
                                       preprocessing=nmi.Preprocessing(time_transform='ar')),
            "Preprocessing(time_transform=...) leaves `given` as it is in time"),
        'fewer components': (
            lambda: nmi.transfer_entropy(source=X, target=Y, history_window=1, **GAUSSIAN,
                                         preprocessing=nmi.Preprocessing(channel_transform=PCA(n_components=1))),
            "PCA keeps 1 of the 2 components of `source`, those of largest variance."),
        'a burst': (
            lambda: nmi.mi(nmi.Continuous(Y, timestamps=CLOCK), nmi.Spikes(BURST), window_size=0.1, **KSG),
            "Neuron 3 of the signal `y` sets the width of the rows."),
        'a burst left out': (
            lambda: nmi.mi(nmi.Continuous(Y, timestamps=CLOCK), nmi.Spikes(BURST, drop_bursty_neurons=True),
                           window_size=0.1, **KSG),
            "nmi.Spikes(drop_bursty_neurons=True) leaves out 1 neuron of the signal `y` (indices [3])."),
        'the sinc kernel': (
            lambda: nmi.mi(nmi.Continuous(Y, timestamps=CLOCK),
                           nmi.Continuous(X, timestamps=CLOCK + 0.004 * (np.arange(400) % 2),
                                          interpolation_method='sinc'), window_size=0.05, **KSG),
            "nmi.Continuous(interpolation_method='sinc') reads the signal `y` at time stamps that lie up to"),
        'labels that are numbered': (
            lambda: nmi.mi(nmi.Continuous(Y), nmi.Categorical(LABELS + 1), window_size=2, **KSG),
            "The library numbers the labels of the signal `y` in sorted order: 1, 2, 3."),
        'a wide encoding': (
            lambda: nmi.mi(nmi.Continuous(Y), nmi.Categorical(LABELS, encoding_method='full_trajectory',
                                                              warn_encoding_width_above=5), window_size=2, **KSG),
            "nmi.Categorical(encoding_method='full_trajectory') gives each window of the signal `y` 6 columns"),
        'spikes out of order': (
            lambda: nmi.mi(nmi.Continuous(Y, timestamps=CLOCK), nmi.Spikes([SPIKES[0][::-1]]), window_size=0.1, **KSG),
            "The spike times of neuron 0 of `y` are not sorted. The library sorts them."),
        'a lag on rows': (
            lambda: nmi.mi(X[..., None], Y, lag=2, **GAUSSIAN), "The signal `x` holds rows that are built already."),
        'the scale of spikes': (
            lambda: nmi.mi(nmi.Spikes(SPIKES), nmi.Continuous(Y, timestamps=CLOCK), window_size=0.5,
                           preprocessing=nmi.Preprocessing(warn_scale_factor_above=1.5),
                           **{**SMALL, 'model': nmi.Model(hidden_dim=4, n_layers=1, use_input_scaling=False),
                              'training': nmi.Training(max_epochs=1)}),
            "The rows of the spike signal `x` have a typical scale of"),
    }

    @pytest.mark.parametrize('case', MESSAGES)
    def test_a_warning_and_a_line_of_the_log(self, case):
        call, text = self.MESSAGES[case]
        _, lines, said = _said(call)
        assert [entry for entry in lines + said if text in entry] != []

    def test_each_of_two_signals_has_its_own_warning(self):
        _, _, said = _said(lambda: nmi.mi(nmi.Continuous(X, timestamps=FIRST, gap_factor=20),
                                          nmi.Continuous(Y, timestamps=FIRST, gap_factor=20), window_size=0.05, **KSG))
        assert [text.split(' (')[0] for text in said if 'first inter-sample' in text] == [
            "The first inter-sample interval of the signal `x`", "The first inter-sample interval of the signal `y`"]

    REFUSALS = {
        'spike times without a record': (
            lambda: nmi.transfer_entropy(source=(np.arange(3.0), np.arange(4.0)), target=Y, history_window=1, **KSG),
            "`source` is a tuple of 2 arrays with different lengths, so it has no rows. If each array contains the "
            "spike times of one neuron, pass nmi.Spikes(source, bin_size=...)."),
        'a training of named signals': (
            lambda: create_dataset({'position': X, 'speed': Y}, window_size=2).plan.build(),
            "The rows of a training read the signals `x` and `y`. This plan has the signals `position` and `speed`."),
        'signals of different lengths': (
            lambda: build_offset_arrays({'x': X, 'y': Y[:300]}, PAIR),
            "Every signal must have the same number of samples. `x` has 400 and `y` has 300."),
        'a signal that the data lack': (
            lambda: build_offset_arrays({'x': X}, {'A': [('z', 0)], 'B': [('x', 0)]}),
            "spec references `z`. data provides only `x`."),
        'four axes': (
            lambda: nmi.transfer_entropy(source=nmi.Continuous(np.zeros((400, 2, 2, 2))), target=Y, history_window=1,
                                         **KSG),
            "The data of nmi.Continuous() of `source` must be an array of shape (samples, channels), or of shape "
            "(samples,) for one channel. It has the shape (400, 2, 2, 2)."),
    }

    @pytest.mark.parametrize('case', REFUSALS)
    def test_a_refusal(self, case):
        call, text = self.REFUSALS[case]
        assert text in _refusal(call)[1]

    WINDOW = ("window_size=0.1, so each window holds one bin of 0.1. A window_size of at least the bin_size keeps the "
              "bins of the record.")
    STEP = ("0.01, the shortest time step of the signals. A function over time reads every signal at that step, so it "
            "counts the spikes in bins of 0.01.")

    @pytest.mark.parametrize('call, signals, longer', [
        (lambda x, y: create_dataset(x, y, window_size=0.1), '`x`', WINDOW),
        (lambda x, y: nmi.mi(x, x, window_size=0.1, **KSG), '`x` and `y`', WINDOW),
        (lambda x, y: nmi.transfer_entropy(source=x, target=y, history_window=1, **KSG), '`source`', STEP),
    ], ids=['create_dataset', 'mi of two signals', 'a function over time'])
    def test_a_bin_that_is_longer_than_the_window_gives_one_warning(self, call, signals, longer):
        said = _said(lambda: call(nmi.Spikes(SPIKES, bin_size=0.5), nmi.Continuous(Y, timestamps=CLOCK)))[2]
        assert [text for text in said if 'bin' in text] == [
            f"bin_size=0.5 in nmi.Spikes() of {signals} is longer than {longer}"]

    @pytest.mark.parametrize('offset, far, whose', [([1e7, 0.0], "Channel 0 of the signal `y` lies", "its"),
                                                    ([1e7, 1e7], "Channels [0, 1] of the signal `y` lie", "their")],
                             ids=['one channel', 'two channels'])
    def test_the_verb_agrees_with_the_number_of_the_channels(self, offset, far, whose):
        """The case of two channels pins the text."""
        said = _said(lambda: nmi.mi(X, Y + np.array(offset), **GAUSSIAN))[2]
        assert [text for text in said if text.startswith(f"{far} more than Preprocessing(warn_offset_above=100000) of "
                                                         f"{whose} standard deviations from zero.")] != []

    @pytest.mark.parametrize('call, scales', [
        (lambda: nmi.mi(X, 3 * X, **GAUSSIAN), "`x` 1 and `y` 3."),
        (lambda: nmi.conditional_mi(X, 3 * X, given=9 * X, **GAUSSIAN), "`x` 1, `given` 9 and `y` 3."),
        (lambda: nmi.transfer_entropy(source=X, target=3 * X, history_window=1, **GAUSSIAN),
         "`source` 1 and `target` 3."),
        (lambda: nmi.mi(X, pairwise=True, **GAUSSIAN), "`x` 1."),
    ], ids=['mi', 'conditional_mi', 'transfer_entropy', 'the pairs of one recording'])
    def test_the_line_of_the_data_check_gives_the_scale_of_each_signal(self, call, scales):
        assert _scales(call) == [scales]


class TestTheFormsOfASignal:
    """``reference/USING.md`` says "A call refuses a signal that holds a value that is NaN or infinite before any work.
    The message gives the argument, the count of such values and their channels." The two public functions of
    ``neural_mi.data`` read and refuse what a call reads and refuses."""

    @staticmethod
    def _with(value):
        rows = X.astype(object if isinstance(value, str) else float)
        rows[3, 1] = value
        return rows

    @pytest.mark.parametrize('make', [
        lambda f: f(np.nan), lambda f: f(np.inf), lambda f: f(1e300), lambda f: f('abc'), lambda f: X + 1j,
        lambda f: torch.tensor(X + 1j), lambda f: [np.zeros(3), np.zeros(4)], lambda f: 'abc',
    ], ids=['NaN', 'infinite', 'beyond 32 bits', 'text among objects', 'complex', 'a complex tensor',
            'lists of different lengths', 'a string'])
    def test_build_offset_arrays_refuses_what_create_dataset_refuses(self, make):
        rows = make(self._with)
        assert _refusal(lambda: build_offset_arrays({'x': rows}, SPEC)) == _refusal(lambda: create_dataset(rows))

    def test_a_value_that_is_no_number_gives_its_channel(self):
        assert _refusal(lambda: build_offset_arrays({'x': self._with(np.nan)}, SPEC)) == (
            'ValueError', "`x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value "
                          "before the call.")

    @pytest.mark.parametrize('form', [
        lambda v: v.astype(np.longdouble), lambda v: v.astype('>f8'), lambda v: v[::-1].copy()[::-1],
        lambda v: v.astype(object), lambda v: v.astype(str), lambda v: v.tolist(), torch.tensor,
        lambda v: torch.tensor(v, requires_grad=True), lambda v: [torch.tensor(row) for row in v],
    ], ids=['long doubles', 'big endian', 'a view with a negative stride', 'objects', 'text of numbers', 'a list',
            'a tensor', 'a tensor that requires grad', 'a list of tensors'])
    def test_build_offset_arrays_reads_the_forms_that_a_call_reads(self, form):
        """The cases of a list and of a tensor pin the forms that need no conversion of the library."""
        plain, read = build_offset_arrays({'x': X}, SPEC), build_offset_arrays({'x': form(X)}, SPEC)
        assert torch.equal(plain[0], read[0]) and torch.equal(plain[1], read[1])
        assert torch.equal(plain[0][:, :, 0], torch.tensor(X[:-1], dtype=torch.float32))

    @pytest.mark.parametrize('empty', [
        lambda: np.zeros((0, 2)), lambda: np.zeros((400, 0)), lambda: np.zeros((400, 2, 0)), lambda: [],
        lambda: torch.zeros(0, 2), lambda: (), lambda: pd.DataFrame(),
    ], ids=['no row', 'no channel', 'no sample in a row', 'an empty list', 'an empty tensor', 'an empty tuple',
            'an empty table'])
    def test_a_signal_without_data(self, empty):
        text = "holds no data."
        assert _refusal(lambda: nmi.mi(empty(), Y, **GAUSSIAN)) == ('InsufficientDataError', f"`x` {text}")
        assert _refusal(lambda: create_dataset(empty())) == ('InsufficientDataError', f"`x` {text}")
        assert _refusal(lambda: create_dataset(X, empty())) == ('InsufficientDataError', f"`y` {text}")
        assert _refusal(lambda: create_dataset({'x': X, 'w': empty()})) == ('InsufficientDataError', f"`w` {text}")
        assert _refusal(lambda: build_offset_arrays({'x': empty()}, SPEC)) == ('InsufficientDataError', f"`x` {text}")

    @pytest.mark.parametrize('record', [
        lambda: nmi.Continuous(np.zeros((0, 2))), lambda: nmi.Continuous(np.zeros((400, 0))),
        lambda: nmi.Continuous([]), lambda: nmi.Categorical(np.zeros((0, 1), dtype=int)),
    ], ids=['no sample', 'no channel', 'an empty list', 'no label'])
    def test_a_record_without_data(self, record):
        for call in (lambda: nmi.mi(record(), nmi.Continuous(Y), window_size=5, **GAUSSIAN),
                     lambda: create_dataset(record(), window_size=5)):
            assert _refusal(call) == ('InsufficientDataError', '`x` holds no data.')

    @pytest.mark.parametrize('thing, given', [
        (None, 'of the type NoneType'), (3.0, 'of the type float'), ({1, 2}, 'of the type set'),
        ({'a': 1}, 'of the type dict'), (iter([1.0]), 'of the type list_iterator'), ('x.npy', "the string 'x.npy'"),
    ], ids=['None', 'a number', 'a set', 'a dict', 'an iterator', 'the path of a file'])
    def test_an_object_that_is_no_signal(self, thing, given):
        text = ("must be array-like (a numpy array, a torch.Tensor, a list, a tuple or a table of pandas) or a record "
                f"of a signal, such as nmi.Continuous(data). It is {given}.")
        assert _refusal(lambda: nmi.custom_quantity({'x': thing, 'y': Y}, {'A': [('x', 0)], 'B': [('y', 0)]},
                                                    **GAUSSIAN)) == ('TypeError', f"`x` {text}")
        assert _refusal(lambda: create_dataset({'x': X, 'w': thing})) == ('TypeError', f"`w` {text}")
        assert _refusal(lambda: build_offset_arrays({'x': thing}, SPEC)) == ('TypeError', f"`x` {text}")

    @pytest.mark.parametrize('value', [np.array(3.0), torch.tensor(3.0)], ids=['an array', 'a tensor'])
    def test_an_array_of_a_single_value(self, value):
        text = "`x` is a 0-D array, so it has no rows. A signal has the shape (n_samples, n_channels)."
        assert _refusal(lambda: create_dataset(value)) == ('DataShapeError', text)
        assert _refusal(lambda: build_offset_arrays({'x': value}, SPEC)) == ('DataShapeError', text)
        assert _refusal(lambda: nmi.mi(value, Y, **GAUSSIAN)) == ('DataShapeError', text)
        assert _refusal(lambda: nmi.active_information_storage(value, history_window=1, **GAUSSIAN)) == (
            'DataShapeError', text)

    @pytest.mark.parametrize('form', [
        lambda v: v, lambda v: v.tolist(), torch.tensor, lambda v: [torch.tensor(row) for row in v],
    ], ids=['an array', 'a list', 'a tensor', 'a list of tensors'])
    def test_the_text_of_a_record_counts_its_samples(self, form):
        assert repr(nmi.Continuous(form(X))) == 'nmi.Continuous(400 samples × 2 channels)'
        assert repr(nmi.Continuous(form(X[:, 0]))) == 'nmi.Continuous(400 samples)'
        assert repr(nmi.Categorical(form(LABELS))) == 'nmi.Categorical(400 samples × 1 channel)'

    def test_a_record_goes_to_custom_quantity(self):
        assert _refusal(lambda: build_offset_arrays({'x': nmi.Continuous(X)}, SPEC)) == (
            'TypeError', "The signal `x` must be an array of shape (n_samples, n_channels). It is nmi.Continuous(400 "
                         "samples × 2 channels). nmi.custom_quantity() puts the records of signals on one grid of "
                         "rows and takes the same spec.")

    @pytest.mark.filterwarnings('ignore')
    def test_a_call_reads_a_recording_with_a_pause(self):
        """The grid of such a recording holds NaN in the rows of the pause. This test pins the call."""
        kept = np.delete(np.arange(400), np.arange(100, 110))
        paused = nmi.Continuous(X[kept], timestamps=CLOCK[kept])
        result = nmi.active_information_storage(paused, history_window=1, **GAUSSIAN)
        assert result.repeats.iloc[0]['retained_window_fraction'] == pytest.approx(388 / 399)

    @pytest.mark.parametrize('form', [tuple, list], ids=['a tuple', 'a list'])
    def test_two_arrays_are_two_rows(self, form):
        """The rows of a list and of a tuple are its parts, as they are for numpy. Two signals are the two arguments of
        a call."""
        assert create_dataset(form((X, Y))).x_data.shape == (2, 400, 2)
        for call in (lambda: create_dataset(form((X, Y)), Y), lambda: nmi.mi(form((X, Y)), Y, **GAUSSIAN)):
            kind, text = _refusal(call)
            assert kind == 'DataShapeError' and "`x` has 2 and `y` has 400" in text

    @pytest.mark.parametrize('form', [tuple, list], ids=['a tuple', 'a list'])
    def test_parts_of_different_shapes(self, form):
        """The message names the form that the call got."""
        name = form.__name__
        assert _refusal(lambda: nmi.mi(form((X, W)), Y, **GAUSSIAN)) == (
            'DataShapeError', f"`x` is a {name} of parts with different shapes, such as (400, 2) and (400, 1), so it "
                              f"has no rows. A signal has the shape (n_samples, n_channels).")
        assert _refusal(lambda: nmi.mi(nmi.Continuous(form((X[:, 0], Y[:9, 0]))), nmi.Continuous(Y), window_size=2,
                                       **GAUSSIAN)) == (
            'DataShapeError', f"The data of nmi.Continuous() of `x` is a {name} of arrays of different lengths, so it "
                              f"has no samples. A list with one array of spike times for each neuron is read by "
                              f"nmi.Spikes(...).")

    def test_a_tuple_of_tensors_is_the_pair_of_a_joint_term(self):
        """This test pins the rows of the X side of a joint term."""
        pair = (torch.tensor(X)[..., None], torch.tensor(Y)[..., None])
        assert [part.shape for part in create_dataset(pair).x_data] == [(400, 2, 1), (400, 2, 1)]
        uneven = (torch.tensor(X)[..., None], torch.tensor(W)[..., None])
        assert [part.shape for part in create_dataset(uneven, X).x_data] == [(400, 2, 1), (400, 1, 1)]

    @pytest.mark.parametrize('data, kind', [
        (lambda: [X, Y], 'list'), (lambda: (X, Y), 'tuple'), (lambda: X, 'ndarray'),
        (lambda: torch.tensor(X), 'Tensor'), (lambda: nmi.Continuous(X), 'Continuous'),
    ], ids=['a list', 'a tuple', 'an array', 'a tensor', 'a record'])
    def test_signals_without_names(self, data, kind):
        """The two functions that take a dict of signals refuse another value with one text."""
        for function, call in (('custom_quantity', lambda: nmi.custom_quantity(data(), SPEC, **GAUSSIAN)),
                               ('build_offset_arrays', lambda: build_offset_arrays(data(), SPEC))):
            assert _refusal(call) == (
                'TypeError', f"{function}() takes `data` as a dict of the signals of the call by name, as in {{'x': x, "
                             f"'y': y}}. It is of the type {kind}.")

    def test_a_dict_without_a_signal(self):
        assert _refusal(lambda: build_offset_arrays({}, SPEC)) == (
            'ValueError', "build_offset_arrays() takes `data` as a dict of the signals of the call by name, as in "
                          "{'x': x, 'y': y}. It holds no signal.")

    def test_pairs_of_a_name_and_a_signal(self):
        """``custom_quantity`` reads such pairs as ``dict()`` does."""
        spec = {'A': [('x', -1)], 'B': [('y', 0)]}
        named, paired = (build_offset_arrays(data, spec) for data in ({'x': X, 'y': Y}, [('x', X), ('y', Y)]))
        assert torch.equal(named[0], paired[0]) and torch.equal(named[1], paired[1])

    @pytest.mark.parametrize('parts', [
        lambda: UNEVEN, lambda: [torch.tensor(part) for part in UNEVEN], lambda: [part.tolist() for part in UNEVEN],
        lambda: [UNEVEN[0], torch.tensor(UNEVEN[1])],
    ], ids=['arrays', 'tensors', 'lists', 'an array and a tensor'])
    @pytest.mark.parametrize('call, name', [
        (lambda v: nmi.mi(v, Y, **GAUSSIAN), 'x'), (lambda v: nmi.mi(X, v, window_size=5, **GAUSSIAN), 'y'),
        (lambda v: nmi.conditional_mi(X, Y, given=v, **GAUSSIAN), 'given'),
        (lambda v: nmi.transfer_entropy(source=v, target=Y, history_window=1, **GAUSSIAN), 'source'),
        (lambda v: nmi.custom_quantity({'x': v}, SPEC, **GAUSSIAN), 'x'), (lambda v: create_dataset(v), 'x'),
        (lambda v: build_offset_arrays({'x': v}, SPEC), 'x'),
    ], ids=['mi', 'mi with a window', 'conditional_mi', 'transfer_entropy', 'custom_quantity', 'create_dataset',
            'build_offset_arrays'])
    def test_parts_with_different_shapes(self, call, name, parts):
        assert _refusal(lambda: call(parts())) == (
            'DataShapeError', f"`{name}` is a list of parts with different shapes, such as (400, 2) and (400, 1), so "
                              f"it has no rows. A signal has the shape (n_samples, n_channels).")

    @pytest.mark.parametrize('record', [nmi.Continuous, nmi.Categorical])
    def test_a_record_of_parts_with_different_shapes(self, record):
        for call in (lambda: nmi.mi(record(UNEVEN), nmi.Continuous(Y), window_size=5, **GAUSSIAN),
                     lambda: create_dataset(record(UNEVEN), window_size=5)):
            assert _refusal(call) == (
                'DataShapeError', f"The data of nmi.{record.__name__}() of `x` must be an array of shape (samples, "
                                  f"channels), or of shape (samples,) for one channel. It is a list of parts with "
                                  f"different shapes, such as (400, 2) and (400, 1).")

    @pytest.mark.parametrize('call', [
        lambda v: nmi.mi(nmi.Continuous(v), nmi.Continuous(Y), window_size=5, **KSG),
        lambda v: create_dataset(nmi.Continuous(v), window_size=5), lambda v: create_dataset(v),
        lambda v: build_offset_arrays({'x': v}, SPEC),
    ], ids=['a continuous signal of mi', 'a continuous signal of create_dataset', 'rows of create_dataset',
            'build_offset_arrays'])
    def test_a_list_of_text_gets_the_answer_of_its_array(self, call):
        """The words have different lengths. A word is one value of a list, so the list is no list of spike times."""
        assert _refusal(lambda: call(WORDS.tolist())) == _refusal(lambda: call(WORDS))


class TestTheShiftOnTheGridInTime:
    """The draws of ``neural_mi/data/shifters.py`` come from torch, with and without a generator. The seed of torch then
    sets each of them."""

    GRID = GridShifter({}, {}, np.arange(3.0), {}, 0.5, offsets=None)

    def test_the_seed_of_torch_gives_the_shift(self):
        shifts = []
        for torch_seed, numpy_seed in ((3, 5), (3, 6), (4, 5)):
            torch.manual_seed(torch_seed)
            np.random.seed(numpy_seed)
            shifts.append([self.GRID.random_shift() for _ in range(3)])
        assert shifts[0] == shifts[1] != shifts[2]
        assert all(0.0 <= shift < 0.5 for shift in shifts[0] + shifts[2])

    def test_a_draw_with_a_generator(self):
        """This test pins the number of a draw with a generator."""
        assert self.GRID.random_shift(torch.Generator().manual_seed(7)) == 0.26746127009391785


class TestTheProbabilityOfAChannelDropout:
    """A setting has one name everywhere. The probability of an augmentation is called ``prob``."""

    def test_every_augmentation_with_a_probability_calls_it_prob(self):
        names = {name for settings in AUGMENTATION_DEFAULTS.values() for name in settings}
        assert {name for name in names if name.startswith('p')} == {'prob', 'padding'}

    @pytest.mark.filterwarnings('ignore')
    def test_the_setting_of_a_call(self):
        """With the probability 1 the network trains on rows of zeros, so it learns nothing."""
        def estimate(prob):
            training = nmi.Training(max_epochs=20, learning_rate=1e-2,
                                    augmentation_params={'channel_dropout': {'prob': prob}})
            return nmi.mi(X, Y, training=training, **SMALL).estimate
        assert estimate(0.0) > 0.3 and estimate(1.0) < 0.05

    @pytest.mark.parametrize('params, reason', [
        ({'channel_dropout': {'p': 0.5}},
         "`p`. No other part of the library has it. reference/USING.md lists the settings of each augmentation."),
        ({'gaussian_noise': {'prob': 0.5}},
         "`prob`. It is a setting of the augmentations 'random_flip_vertical', 'random_flip_horizontal', "
         "'random_erase' and 'channel_dropout', as in training=nmi.Training(augmentation_params="
         "{'random_flip_vertical': {'prob': ...}})."),
        ({'random_crop': {'std': 1.0}},
         "`std`. It is a setting of the augmentation 'gaussian_noise', as in "
         "training=nmi.Training(augmentation_params={'gaussian_noise': {'std': ...}})."),
    ], ids=['no augmentation has it', 'four have it', 'one has it'])
    def test_a_setting_that_the_augmentation_does_not_have(self, params, reason):
        key, = params
        assert _refusal(lambda: nmi.mi(X, Y, training=nmi.Training(augmentation_params=params), **SMALL)) == (
            'TypeError', f"The augmentation {key!r} of nmi.Training(augmentation_params=...) has no setting {reason}")

    def test_a_near_name_is_the_hint(self):
        """This test pins the hint."""
        training = nmi.Training(augmentation_params={'gaussian_noise': {'std_': 1.0}})
        assert _refusal(lambda: nmi.mi(X, Y, training=training, **SMALL))[1].endswith("Did you mean `std`?")


class TestASignalOfOneAxis:
    """``reference/USING.md`` says about the functions over time "Plain arrays passed on their own are series of shape
    `(n_samples, n_channels)`". It says that the five functions that cut windows "take the window as their argument
    `window_size`"."""

    ONE = X[:, 0]
    FORMS = {'an array': lambda v: v, 'a list': lambda v: v.tolist(), 'a tuple': tuple, 'a series': pd.Series,
             'a tensor': torch.tensor}

    @pytest.mark.parametrize('call, name', [
        (lambda v: nmi.transfer_entropy(source=v, target=Y, history_window=1, **GAUSSIAN), 'source'),
        (lambda v: nmi.transfer_entropy(source=X, target=v, history_window=1, **GAUSSIAN), 'target'),
        (lambda v: nmi.active_information_storage(v, history_window=1, **GAUSSIAN), 'x'),
        (lambda v: nmi.mi_rate(X, v, history_window=1, half_window_x=1, **GAUSSIAN), 'y'),
        (lambda v: nmi.custom_quantity({'a': v}, spec={'A': [('a', -1)], 'B': [('a', 0)]}, **GAUSSIAN), 'a'),
    ], ids=['the source', 'the target', 'storage', 'mi_rate', 'custom_quantity'])
    def test_a_function_over_time(self, call, name):
        for make in self.FORMS.values():
            assert _refusal(lambda: call(make(self.ONE))) == (
                'DataShapeError', f"`{name}` is a 1-D array. A function over time reads a plain array as a series of "
                                  f"shape (n_samples, n_channels). The series of one channel is the column "
                                  f"data[:, None] of an array.")
        assert np.isfinite(_said(lambda: call(self.ONE[:, None]))[0].estimate)

    @pytest.mark.filterwarnings('ignore')
    @pytest.mark.parametrize('call, name', [
        (lambda v: nmi.mi(v, Y, **GAUSSIAN), 'x'),
        (lambda v: nmi.conditional_mi(X, Y, given=v, **GAUSSIAN), 'given'),
        (lambda v: nmi.interaction_information(X, Y, v, **GAUSSIAN), 'w'),
        (lambda v: nmi.dimensionality(v, **SMALL), 'x'),
        (lambda v: nmi.coding_precision(X, v, corruption_levels=[0.1], **SMALL), 'y'),
    ], ids=['mi', 'conditional_mi', 'interaction_information', 'dimensionality', 'coding_precision'])
    def test_a_function_that_takes_a_window(self, call, name):
        for make in self.FORMS.values():
            kind, text = _refusal(lambda: call(make(self.ONE)))
            assert kind == 'DataShapeError' and text.startswith(f"`{name}` holds the rows of the call as given")
            assert text.endswith("The rows of one channel are the column data[:, None] of an array, and "
                                 "window_size=... cuts a signal of one channel into rows.")


class TestAHint:
    """``reference/MESSAGES.md`` says about a name that a place does not have "The message says where the library has
    the name, with the form to write". A hint is another name than the one that the call writes."""

    def test_an_argument_of_the_function_as_a_key_of_its_grid(self):
        assert _refusal(lambda: nmi.mi(X, Y, sweep_grid={'pairwise': [True]}, **GAUSSIAN)) == (
            'TypeError', "sweep_grid of mi() takes no key `pairwise`. It is an argument of mi(), conditional_mi(), "
                         "transfer_entropy() and conditional_transfer_entropy(), as in mi(..., pairwise=...).")

    def test_no_hint_repeats_the_name(self):
        places = [grid_place('mi'), grid_place('transfer_entropy'), function_place('mi'), class_place('Training')]
        names = {name for place in places for name in place.has}
        texts = {(place.start, name): str(name_error(place, name)) for place in places for name in names}
        assert [key for key, text in texts.items() if f"Did you mean `{key[1]}`?" in text] == []

    NOISE = "training=nmi.Training(augmentation_params={'gaussian_noise': "
    WITH_PROB = ("It is a setting of the augmentations 'random_flip_vertical', 'random_flip_horizontal', "
                 "'random_erase' and 'channel_dropout', as in training=nmi.Training(augmentation_params="
                 "{'random_flip_vertical': {'prob': ...}}).")

    @pytest.mark.parametrize('call, text', [
        (lambda: nmi.mi(X, Y, std=0.5, **GAUSSIAN),
         f"mi() takes no `std`. It is a setting of the augmentation 'gaussian_noise', as in {NOISE}{{'std': ...}}}})."),
        (lambda: nmi.mi(X, Y, prob=0.5, **GAUSSIAN), f"mi() takes no `prob`. {WITH_PROB}"),
        (lambda: nmi.Training(prob=0.5), f"nmi.Training() has no setting `prob`. {WITH_PROB}"),
        (lambda: nmi.Training(gaussian_noise={'std': 0.1}),
         f"nmi.Training() has no setting `gaussian_noise`. It is an augmentation, as in {NOISE}...}})."),
        (lambda: nmi.mi(X, Y, sweep_grid={'gaussian_noise': [True]}, **GAUSSIAN),
         f"sweep_grid of mi() takes no key `gaussian_noise`. It is an augmentation, as in {NOISE}...}})."),
        (lambda: nmi.Training(kernel_size=3),
         "nmi.Training() has no setting `kernel_size`. It is a setting of nmi.Model(), as in "
         "model=nmi.Model(kernel_size=...). It is a setting of the augmentation 'gaussian_blur', as in "
         "training=nmi.Training(augmentation_params={'gaussian_blur': {'kernel_size': ...}})."),
        (lambda: nmi.Preprocessing(n_components=2),
         "nmi.Preprocessing() has no setting `n_components`. It is an argument of nmi.transforms.PCA(), as in "
         "preprocessing=nmi.Preprocessing(channel_transform=nmi.transforms.PCA(n_components=...))."),
        (lambda: nmi.mi(X, Y, order=2, **GAUSSIAN),
         "mi() takes no `order`. It is an argument of nmi.transforms.ARWhitening(), as in "
         "preprocessing=nmi.Preprocessing(time_transform=nmi.transforms.ARWhitening(order=...))."),
    ], ids=['the setting of one augmentation', 'the setting of four', 'a setting in the group of the augmentations',
            'an augmentation as a setting', 'an augmentation as a key of a grid', 'a setting of a group as well',
            'an argument of a transform of the channels', 'an argument of a transform in time'])
    def test_a_name_of_an_augmentation_or_of_a_transform(self, call, text):
        assert _refusal(call) == ('TypeError', text)

    def test_every_name_of_an_augmentation_has_a_place(self):
        names = {name for augmentation, settings in AUGMENTATION_DEFAULTS.items() for name in (augmentation, *settings)}
        assert [name for name in sorted(names | {'custom'})
                if 'augmentation' not in _refusal(lambda: nmi.mi(X, Y, **{name: 1}, **GAUSSIAN))[1]] == []

    @pytest.mark.parametrize('name, near', [('embeding_dim', 'embedding_dim'), ('n_layer', 'n_layers')])
    def test_a_near_name_is_the_hint(self, name, near):
        """This test pins the hint on a misspelt name."""
        assert f"Did you mean `{near}`?" in _refusal(lambda: nmi.mi(X, Y, sweep_grid={name: [2]}, **SMALL))[1]


class TestTheScaleOfTheDataCheck:
    """``constant_channels`` of ``neural_mi/transforms.py`` decides which channel is constant. The rounding of a mean
    gives such a channel a standard deviation above 0. The line of the data check follows the decision."""

    @pytest.mark.parametrize('kind', [np.float64, np.float32])
    @pytest.mark.parametrize('value', [0.1, 0.7, 5.0, 0.0])
    def test_a_constant_signal_has_the_scale_0(self, value, kind):
        """The rounding gives no scale above 0 for 5.0 and for 0.0. These cases pin the 0."""
        (scales,) = _scales(lambda: nmi.mi(np.full((400, 1), value, dtype=kind), Y, **GAUSSIAN))
        assert scales.startswith("`x` 0 and `y` ")

    def test_rows_whose_squares_exceed_32_bits(self):
        (scales,) = _scales(lambda: nmi.mi(X * 1e30, Y, **GAUSSIAN))
        assert scales.startswith("`x` 1e+30 and `y` ")
        assert not any('overflow' in text for text in _said(lambda: nmi.mi(X * 1e30, Y, **GAUSSIAN))[2])

    def test_a_constant_channel_beside_one_that_varies(self):
        """The scale is that of every value of the signal."""
        rows = np.column_stack([X[:, 0], np.full(400, 0.1)])
        (scales,) = _scales(lambda: nmi.mi(rows, Y, **GAUSSIAN))
        assert scales.startswith(f"`x` {np.std(rows):.3g} and `y` ")


class TestTheFormOfASpec:
    """The message of a refusal says what the call received and what the library needs."""

    DATA = {'x': X, 'y': Y}
    PAIRS = [('x', 0), ('x', 1)]

    def _rows(self, group, **others):
        return build_offset_arrays(self.DATA, {'A': group, 'B': [('y', 0)], **others})

    @pytest.mark.parametrize('group', [['x'], ['xy'], [('x', 0, 1)], [3], 5, [(['x'], 0)], 'x', ('x', 0), {'x': 0},
                                       [None]], ids=repr)
    @pytest.mark.parametrize('of', ['A', 'B', 'C'])
    def test_a_group_of_another_form(self, of, group):
        spec = {'A': [('x', 0)], 'B': [('y', 0)], of: group}
        refused = ('TypeError', f"Group {of!r} of the spec must be a list of pairs (name, offset), as in {{'A': [('x', "
                                f"0)], 'B': [('y', 0)]}}. It is {group!r}.")
        assert _refusal(lambda: build_offset_arrays(self.DATA, spec)) == refused
        assert _refusal(lambda: nmi.custom_quantity(self.DATA, spec=spec, **GAUSSIAN)) == refused

    @pytest.mark.parametrize('offset', [0.5, 'a', None, True])
    def test_an_offset_that_is_no_whole_number(self, offset):
        assert _refusal(lambda: self._rows([('x', offset)])) == (
            'TypeError', f"The offset of `x` in group 'A' must be a whole number. It is {offset!r}. An offset counts "
                         f"time steps.")

    @pytest.mark.parametrize('group', [
        tuple(PAIRS), [['x', 0], ['x', 1]], [('x', np.int64(0)), ('x', np.int32(1))], [('x', 0.0), ('x', 1.0)],
        dict.fromkeys(PAIRS),
    ], ids=['a tuple of pairs', 'pairs as lists', 'NumPy integers', 'whole floats', 'the keys of a dict'])
    def test_the_other_forms_of_a_group_run(self, group):
        """This test pins the forms that a group can have."""
        wanted = self._rows(self.PAIRS)
        for read in (self._rows(group), self._rows(iter(group), C=None), self._rows(group, C=())):
            assert torch.equal(read[0], wanted[0]) and torch.equal(read[1], wanted[1]) and read[2] is None

    def test_an_array_of_pairs_runs(self):
        assert torch.equal(self._rows(np.array(self.PAIRS, dtype=object))[0], self._rows(self.PAIRS)[0])


@pytest.mark.filterwarnings('ignore')

class TestASignalThatNoGroupReads:
    """The rows of a call contain only the samples that every signal of the call has. A signal that no group of the spec
    reads would change them, so both functions that take a spec leave it out and name it."""

    CLOCKED = {'x': nmi.Continuous(X, sample_rate=10.0), 'y': nmi.Continuous(Y, sample_rate=10.0)}
    UNREAD = {
        'a shorter array': ({'x': X, 'y': Y}, W[:300]),
        'NaN': ({'x': X, 'y': Y}, np.full((400, 1), np.nan)),
        'another rate': (CLOCKED, nmi.Continuous(W[:200], sample_rate=3.0)),
        'no clock': (CLOCKED, W),
        'spikes in long bins': (CLOCKED, nmi.Spikes([np.linspace(0.0, 20.0, 50)], bin_size=0.5)),
    }

    @staticmethod
    def _said(call):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            value = call()
        return value, [str(w.message) for w in caught]

    @pytest.mark.parametrize('case', UNREAD)
    @pytest.mark.parametrize('first', [False, True], ids=['last', 'first'])
    def test_it_changes_nothing_and_is_named(self, case, first):
        read, w = self.UNREAD[case]
        data = {'w': w, **read} if first else {**read, 'w': w}
        alone, silent = self._said(lambda: nmi.custom_quantity(read, PAIR, **GAUSSIAN))
        beside, messages = self._said(lambda: nmi.custom_quantity(data, PAIR, **GAUSSIAN))
        assert beside.estimate == alone.estimate
        assert messages == ["No group of the spec reads `w`. custom_quantity() leaves the signal out."] + silent
        assert set(beside.settings['signals']) == {'x', 'y'}

    def test_several_are_named_in_one_message(self):
        _, messages = self._said(lambda: nmi.custom_quantity({'x': X, 'v': W, 'y': Y, 'w': W}, PAIR, **GAUSSIAN))
        assert messages == ["No group of the spec reads `v` and `w`. custom_quantity() leaves these signals out."]

    def test_the_builder_of_the_rows_does_the_same(self):
        alone = build_offset_arrays({'x': X, 'y': Y}, PAIR)
        beside, messages = self._said(lambda: build_offset_arrays({'x': X, 'w': W[:300], 'y': Y}, PAIR))
        assert messages == ["No group of the spec reads `w`. build_offset_arrays() leaves the signal out."]
        assert all(torch.equal(a, b) for a, b in zip(alone[:2], beside[:2]))

    def test_a_name_that_the_data_lack_is_refused_with_every_signal_of_the_data(self):
        spec = {'A': [('x', 0)], 'B': [('z', 0)]}
        for call in (lambda: nmi.custom_quantity({'x': X, 'y': Y, 'w': W[:300]}, spec, **GAUSSIAN),
                     lambda: build_offset_arrays({'x': X, 'y': Y, 'w': W[:300]}, spec)):
            assert _refusal(call)[1] == "spec references `z`. data provides only `w`, `x` and `y`."


class TestThePairsOfAConditionalQuantityUnderALag:
    """The library refuses only what it cannot do. A pair of channels under a lag has the value of its two channels as
    two signals with the same lag and the same third signal."""

    # The first channel of Y follows the first channel of X by 2 rows. The second one leads the second channel of X.
    DRIVE = np.random.default_rng(1).normal(size=(400, 1))
    XS = np.random.default_rng(2).normal(size=(400, 2)) + 0.6 * DRIVE
    YS = (np.column_stack([np.roll(XS[:, 0], 2), np.roll(XS[:, 1], -2)])
          + 0.5 * np.random.default_rng(3).normal(size=(400, 2)))
    NETWORK = dict(model=nmi.Model(hidden_dim=16, n_layers=1, embedding_dim=2), show_progress=False, seed=3,
                   device='cpu', training=nmi.Training(max_epochs=25, batch_size=64, learning_rate=5e-3))

    @staticmethod
    def _of_each(result, *keys):
        """The estimate of each row of ``result`` under the values of ``keys``."""
        return {tuple(int(row[key]) for key in keys): row['estimate_mean'] for _, row in result.dataframe.iterrows()}

    def _of_each_pair(self, *signals, **settings):
        return self._of_each(nmi.conditional_mi(*signals, given=self.DRIVE, **{'pairwise': True, **settings}),
                             'channel_x', 'channel_y')

    def _alone(self, i, j, second, **settings):
        return nmi.conditional_mi(self.XS[:, [i]], second[:, [j]], given=self.DRIVE, **settings).estimate

    @pytest.mark.parametrize('window', [{}, {'window_size': 1}], ids=['rows as given', 'windows of one sample'])
    @pytest.mark.parametrize('lag, related', [(2, (0, 0)), (-2, (1, 1))])
    @pytest.mark.parametrize('settings', [GAUSSIAN, KSG], ids=['gaussian', 'ksg'])
    def test_two_signals(self, settings, lag, related, window):
        """The case with ``window_size=1`` pins the values of a call that cuts windows. ``related`` is the pair whose
        second channel follows the first one at the lag."""
        settings = dict(settings, lag=lag, **window)
        values = self._of_each_pair(self.XS, self.YS, **settings)
        assert values == {(i, j): self._alone(i, j, self.YS, **settings) for i in (0, 1) for j in (0, 1)}
        assert values.pop(related) > 1.0 and max(values.values()) < 0.2

    @pytest.mark.parametrize('settings', [GAUSSIAN, KSG], ids=['gaussian', 'ksg'])
    def test_one_recording(self, settings):
        values = self._of_each_pair(self.XS, lag=2, **settings)
        assert values and values == {pair: self._alone(*pair, self.XS, lag=2, **settings) for pair in values}

    @pytest.mark.parametrize('settings', [GAUSSIAN, KSG], ids=['gaussian', 'ksg'])
    def test_a_list_of_lags(self, settings):
        result = nmi.conditional_mi(self.XS, self.YS, given=self.DRIVE, pairwise=True, lag=[-2, 0, 2], **settings)
        assert self._of_each(result, 'channel_x', 'channel_y', 'lag') == {
            (i, j, lag): self._alone(i, j, self.YS, lag=lag, **settings)
            for i in (0, 1) for j in (0, 1) for lag in (-2, 0, 2)}

    @pytest.mark.parametrize('lag, related', [(2, (0, 0)), (-2, (1, 1))])
    def test_a_network(self, lag, related):
        settings = dict(self.NETWORK, lag=lag)
        values = self._of_each_pair(self.XS, self.YS, pairwise=[related, (0, 1)], **settings)
        assert values == {pair: self._alone(*pair, self.YS, **settings) for pair in (related, (0, 1))}
        assert values[related] > 0.5 > values[(0, 1)]

    @pytest.mark.parametrize('window', [{}, {'window_size': 1}], ids=['rows as given', 'windows of one sample'])
    def test_a_permutation_test(self, window):
        """The case with ``window_size=1`` pins the p-values of a call that cuts windows."""
        settings = dict(lag=2, permutation=nmi.Permutation(n_permutations=19), **window, **GAUSSIAN)
        table = nmi.conditional_mi(self.XS, self.YS, given=self.DRIVE, pairwise=True, **settings).dataframe
        alone = [nmi.conditional_mi(self.XS[:, [int(i)]], self.YS[:, [int(j)]], given=self.DRIVE, **settings)
                 for i, j in zip(table['channel_x'], table['channel_y'])]
        assert table['p_value'].tolist() == [result.dataframe['p_value'].iloc[0] for result in alone]
        assert table['p_value'].min() == pytest.approx(0.05) and table['p_value'].max() > 0.05


def _holes(every):
    """The record of X without each sample at a multiple of ``every``."""
    kept = np.arange(400) % every != 0
    return nmi.Continuous(X[kept], timestamps=CLOCK[kept])


def _later(shift):
    """The record of the first 60 samples of Y, stamped ``shift`` later than those of X."""
    return nmi.Continuous(Y[:60], timestamps=CLOCK[:60] + shift)


class TestTheClassOfAnError:
    """``reference/USING.md`` names ``nmi.DataShapeError`` for a shape that a processor cannot read and
    ``nmi.InsufficientDataError`` for too little data for the request. A refusal for another reason is a plain
    ``ValueError``. A script that catches ``ValueError`` catches all three."""

    EARLY = nmi.Continuous(X[:60], timestamps=CLOCK[:60])
    TOO_LITTLE = {
        'an array without a row': (lambda: ksg_mi(X[:0], Y[:0]), 'must be an array of one or more rows'),
        'a window beyond the signal': (lambda: nmi.mi(X[:8], Y[:8], window_size=20, **GAUSSIAN),
                                       'hold no window of 20'),
        'a window beyond the signal of create_dataset': (lambda: create_dataset(X[:8], window_size=20),
                                                         'hold no window of 20'),
        'a window beyond a signal at its own period': (
            lambda: nmi.mi(nmi.Spikes([np.array([0.5, 2.0])], duration=5),
                           nmi.Continuous(Y[:3], timestamps=[0.0, 1.0, 2.0]), window_size=4, **GAUSSIAN),
            'A window takes 4 samples of the signal `y`'),
        'a window beyond the shared stretch': (
            lambda: nmi.mi(TestTheClassOfAnError.EARLY, _later(0.5), window_size=0.2, **GAUSSIAN),
            'is shorter than one window'),
        'no shared stretch': (lambda: nmi.mi(TestTheClassOfAnError.EARLY, _later(1.0), window_size=0.2, **GAUSSIAN),
                              'share no stretch of time'),
        'a hole in every window': (lambda: nmi.mi(_holes(5), Y, window_size=0.1, **GAUSSIAN), 'No window is left'),
        'a lag beyond rows as given': (lambda: nmi.mi(X[:40], Y[:40], lag=40, **GAUSSIAN), 'hold no row with lag=40'),
        'a lag beyond the last window': (lambda: nmi.mi(X[:40], Y[:40], lag=38, window_size=5, **GAUSSIAN),
                                         'start at its sample 38'),
        'offsets beyond the signal': (
            lambda: nmi.transfer_entropy(source=X[:8], target=Y[:8], history_window=20, **GAUSSIAN),
            'leave no row in a series of 8 steps'),
        'a hole in every row over time': (
            lambda: nmi.active_information_storage(_holes(5), history_window=10, **GAUSSIAN),
            'No row of the quantity is left'),
        'a stride beyond the rows': (
            lambda: nmi.transfer_entropy(source=X[:20], target=Y[:20], history_window=1, stride=50, **GAUSSIAN),
            'too few to keep one row in every 50'),
        'as many dimensions as rows': (lambda: nmi.mi(X[:4], Y[:4], **GAUSSIAN), 'needs more rows than the dimensions'),
        'as many neighbours as rows': (lambda: nmi.mi(X[:4], Y[:4], **KSG), 'KSG needs 4 neighbours for each row'),
        'no training row': (lambda: nmi.mi(X[:1], Y[:1], **SMALL), 'no row is left to train on'),
        'no training row of dimensionality': (lambda: nmi.dimensionality(X[:1], Y[:1], embedding_dims=[1], **SMALL),
                                              'no row is left to train on'),
        'a temporal_lag beyond the signal': (
            lambda: nmi.dimensionality(X[:20], channel_split_method='lagged', temporal_lag=20, **SMALL),
            'must be shorter than the 20 samples of `x`'),
        'no room for a shift': (
            lambda: nmi.mi(X[:9, :1], Y[:9, :1],
                           permutation=nmi.Permutation(n_permutations=2, min_shift_fraction=0.45), **KSG),
            'leaves no circular shift of the 9 samples'),
        'every chunk as small as its dimensions': (
            lambda: nmi.mi(X[:20], Y[:20], rigorous=nmi.Rigorous(n_chunks=[5, 6]), **GAUSSIAN),
            'Smaller values of Rigorous(n_chunks=...)'),
    }
    SHAPES = {
        'one value in a record': (lambda: create_dataset(nmi.Continuous(np.array(3.0)), window_size=5),
                                  'It has the shape ()'),
        'windows in a record': (lambda: nmi.mi(nmi.Continuous(np.zeros((400, 2, 5))), Y, window_size=5, **GAUSSIAN),
                                'It has the shape (400, 2, 5)'),
        'spike times in a record of a signal': (lambda: create_dataset(nmi.Continuous(SPIKES + [CLOCK]), window_size=5),
                                                'is a list of arrays of different lengths'),
        'an array in a record of spikes': (lambda: create_dataset(nmi.Spikes(X), window_size=5),
                                           'must be a list with one 1-D array of spike times for each neuron'),
        'windows in build_offset_arrays': (lambda: build_offset_arrays({'x': np.zeros((400, 2, 5))}, SPEC),
                                           'Expected (n_samples, n_channels)'),
        'windows in a function over time': (
            lambda: nmi.transfer_entropy(source=np.zeros((400, 2, 5)), target=Y, history_window=1, **GAUSSIAN),
            'builds its rows from (n_samples, n_channels) series'),
        'signals of different lengths': (lambda: nmi.mi(X[:50], Y[:40], **GAUSSIAN), 'differ in their number of rows'),
        'series of different lengths': (lambda: build_offset_arrays({'x': X[:50], 'y': Y[:40]}, PAIR),
                                        'must have the same number of samples'),
        'time stamps of two axes': (lambda: create_dataset(nmi.Continuous(X, timestamps=X), window_size=5),
                                    'must give one time for each sample'),
        'a time stamp too few': (lambda: create_dataset(nmi.Continuous(X, timestamps=CLOCK[1:]), window_size=5),
                                 'has 400 samples and 399 time stamps'),
        'a single value in a direct call': (lambda: ksg_mi(np.array(3.0), Y), 'must be an array of one or more rows'),
        'parts of different shapes in a direct call': (lambda: ksg_mi([X, Y[:, :1]], Y),
                                                       'is a list of parts with different shapes'),
        'different numbers of rows in a direct call': (lambda: ksg_mi(X[:300], Y), 'must have the same number of rows'),
    }
    ANOTHER_REASON = {
        'gaps that cover the rows': (
            lambda: nmi.mi(X, Y, split=nmi.Split(split_method='blocked', split_gap_fraction=10.0), **SMALL),
            'The gaps and the blocks cover all 400 rows'),
        'one channel for two halves': (lambda: nmi.dimensionality(X[:, :1], **SMALL), 'needs at least 2 channels'),
        'a record without a signal': (lambda: create_dataset(nmi.Continuous(None), window_size=5), 'holds no data'),
        'no lag': (lambda: nmi.mi(X, Y, lag=[], **GAUSSIAN), 'lag is an empty list'),
        'windows beside a window_size': (lambda: nmi.mi(ROWS, Y, window_size=5, **GAUSSIAN),
                                         'cannot share a call with a signal that a window cuts'),
    }

    @pytest.mark.filterwarnings('ignore')
    @pytest.mark.parametrize('kind, name', [
        (kind, name) for kind, calls in (('InsufficientDataError', TOO_LITTLE), ('DataShapeError', SHAPES),
                                         ('ValueError', ANOTHER_REASON)) for name in calls])
    def test_the_class_of_a_refusal(self, kind, name):
        call, text = {**self.TOO_LITTLE, **self.SHAPES, **self.ANOTHER_REASON}[name]
        raised, message = _refusal(call)
        assert text in message and raised == kind

    @pytest.mark.parametrize('kind', [nmi.InsufficientDataError, nmi.DataShapeError])
    def test_both_classes_are_a_ValueError_of_the_library(self, kind):
        assert issubclass(kind, ValueError) and issubclass(kind, nmi.NeuralMIError)


# The record PAUSED has 21 samples, a pause and 21 more samples. Every sample of INSIDE lies inside the pause.
PAUSED = nmi.Continuous(X[:42], timestamps=np.r_[np.arange(21.0), np.arange(100.0, 121.0)])
INSIDE = nmi.Continuous(Y[:21], timestamps=np.arange(40.0, 61.0))
PAIR = {'A': [('x', 0)], 'B': [('y', 0)]}
TRANSFORMS = {'none': {}, 'ar': dict(preprocessing=nmi.Preprocessing(time_transform='ar')),
              **{name: dict(preprocessing=nmi.Preprocessing(channel_transform=name))
                 for name in ('std', 'zca', 'pca', 'copula')}}


@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.filterwarnings('ignore')
class TestASignalWithoutASampleInTheSharedStretch:
    """The signals share a stretch of time that lies inside a pause of one of them. The call stops, and its message
    says what it received. No transform of a call changes the reason. A signal that no group of a spec reads changes
    nothing."""

    CASES = {
        'x': (
            lambda **k: nmi.mi(PAUSED, INSIDE, window_size=5, **GAUSSIAN, **k),
            "The signal `x` has no sample in the stretch of time that every signal covers, from 40 to 61. The first "
            "window starts at a sample of this signal, so the call has no window."),
        'x under a lag': (
            lambda **k: nmi.mi(PAUSED, INSIDE, window_size=5, lag=3, **GAUSSIAN, **k),
            "The signal `x` has no sample in the stretch of time that every signal covers with lag=3, from 40 to 58. "
            "The first window starts at a sample of this signal, so the call has no window."),
        'y': (
            lambda **k: nmi.mi(INSIDE, PAUSED, window_size=5, **GAUSSIAN, **k),
            "No window is left. 3 of 3 windows were dropped (100%). The signal `y` has a pause longer than 1.5 sample "
            "periods (gap_factor) inside 3 of them. Most such pauses are 80 periods long. The longest pause is 80 "
            "periods. An interpolation fills the most frequent of them. y=nmi.Continuous(data, "
            "interpolation_method='linear', gap_factor=80.5) keeps 3 of the 3 windows."),
        'the source': (
            lambda **k: nmi.transfer_entropy(source=PAUSED, target=INSIDE, history_window=2, **GAUSSIAN, **k),
            "The signal `source` has no sample in the stretch of time that every signal covers, from 40 to 61. The "
            "first row starts at a sample of this signal, so the call has no row."),
        'the target': (
            lambda **k: nmi.transfer_entropy(source=INSIDE, target=PAUSED, history_window=2, **GAUSSIAN, **k),
            "No row of the quantity is left, because every row reads a row of the grid that has no sample of its own "
            "in the signal `target`. A row of the quantity spans 3 rows of the grid. No stretch of the signal "
            "`target` between two holes is that long."),
        'the target in pairs of channels': (
            lambda **k: nmi.transfer_entropy(source=INSIDE, target=PAUSED, history_window=2, pairwise=True, **GAUSSIAN,
                                             **k),
            "No row of the quantity is left, because every row reads a row of the grid that has no sample of its own "
            "in the signal `target`. A row of the quantity spans 3 rows of the grid. No stretch of the signal "
            "`target` between two holes is that long."),
        'a signal of a spec': (
            lambda **k: nmi.custom_quantity({'x': INSIDE, 'y': PAUSED}, PAIR, **GAUSSIAN, **k),
            "No row of the quantity is left, because every row reads a row of the grid that has no sample of its own "
            "in the signal `y`. A row of the quantity spans 1 row of the grid. No stretch of the signal `y` between "
            "two holes is that long."),
    }

    @pytest.mark.parametrize('case', CASES)
    def test_the_call_stops_with_the_reason(self, case):
        call, text = self.CASES[case]
        assert {name: _refusal(lambda: call(**settings)) for name, settings in TRANSFORMS.items()} == {
            name: ('InsufficientDataError', text) for name in TRANSFORMS}

    def test_create_dataset_stops_with_the_same_reason(self):
        assert _refusal(lambda: create_dataset(PAUSED, INSIDE, window_size=5)) == (
            'InsufficientDataError', self.CASES['x'][1])

    @pytest.mark.parametrize('transform', TRANSFORMS)
    def test_a_signal_that_no_group_reads(self, transform):
        signals = {'x': nmi.Continuous(X, timestamps=np.arange(400.0)),
                   'y': nmi.Continuous(Y, timestamps=np.arange(400.0))}
        unread = nmi.Continuous(X[:42], timestamps=np.r_[np.arange(-50.0, -29.0), np.arange(500.0, 521.0)])
        with_it, without = (nmi.custom_quantity(data, PAIR, **GAUSSIAN, **TRANSFORMS[transform]).estimate
                            for data in ({**signals, 'w': unread}, signals))
        assert with_it == without

    @pytest.mark.parametrize('moves, window, end', [
        (False, 10, '.'), (True, 6, ' plus the step that the shift of the rows leaves at its end.')],
        ids=['rows that stay', 'rows that move'])
    def test_the_message_names_the_first_start_of_a_window(self, moves, window, end):
        """X has its first sample of the shared stretch at 55, so the first window starts there. A window of 6 has room
        until 61, and the message says why the call has none."""
        late = nmi.Continuous(X[:42], timestamps=np.r_[np.arange(21.0), np.arange(55.0, 76.0)])
        training = nmi.Training(max_epochs=1, use_random_window_offset=moves)
        assert _refusal(lambda: nmi.mi(late, INSIDE, window_size=window, training=training, **SMALL)) == (
            'InsufficientDataError',
            f"The signals hold no window of {window} with a step of {window}. The earliest start of a window is 55. "
            f"The stretch of time that every signal covers ends at 61. The time between them is shorter than one "
            f"window{end}")
