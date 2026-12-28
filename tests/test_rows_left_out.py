# tests/test_rows_left_out.py
"""A call says which rows, samples and spikes it leaves out.

The library creates no samples by default. It says so when it loses samples. Each test below builds data with a
known count of what a call leaves out and reads the count from the message of the call: the gaps of the blocked
split, the samples outside the stretch that every signal covers, the spikes after the `duration` of a record and
beyond the cap of `max_spikes_per_window`, and the rows that `equalize_rows` keeps.
"""
import io
import logging
import re
import warnings

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.data import create_dataset

KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
FAST = dict(training=nmi.Training(max_epochs=1), model=nmi.Model(hidden_dim=8, embedding_dim=2), show_progress=False,
            seed=0)


def _said(fn):
    """The lines of the log and the texts of the warnings of ``fn()``, with its result."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    nmi.logger.addHandler(handler)
    nmi.set_verbosity('info')
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = fn()
    finally:
        nmi.set_verbosity('warning')
        nmi.logger.removeHandler(handler)
    return result, stream.getvalue().splitlines(), [str(w.message) for w in caught]


class TestTheGapsOfTheSplit:

    def test_the_log_gives_the_rows_that_the_gaps_leave_out(self):
        x, y = np.random.default_rng(0).normal(size=(2, 300, 1))
        result, lines, _ = _said(lambda: nmi.mi(x, y, **FAST))
        found = [re.match(r"The gaps of the blocked split leave out (\d+) of the 300 rows, 3 on each side of every "
                          r"held-out block\. The network trains on (\d+) rows\.$", line) for line in lines]
        found = [m for m in found if m]
        assert len(found) == 1
        left_out, trained = int(found[0].group(1)), int(found[0].group(2))
        # 30 rows are held out in 5 blocks of 6, and the gaps leave out at most 2 * 3 rows for each block.
        assert left_out + trained + 30 == 300 and left_out <= 30
        assert trained == int(result.repeats['train_eval_rows'][0])

    def test_a_gap_that_reaches_into_another_block_counts_no_held_out_row(self):
        """At least one row lies between two blocks, so a gap of 3 rows after a block of 6 can reach into the next
        block. The line counts the rows that are neither held out nor trained on."""
        from neural_mi.training.split import create_blocked_split
        for seed in range(20):
            stream = io.StringIO()
            handler = logging.StreamHandler(stream)
            nmi.logger.addHandler(handler)
            nmi.set_verbosity('info')
            try:
                train, test = create_blocked_split(300, 0.9, 5, np.random.default_rng(seed), split_gap_fraction=0.5)
            finally:
                nmi.set_verbosity('warning')
                nmi.logger.removeHandler(handler)
            left_out = int(re.search(r"leave out (\d+) of the 300 rows", stream.getvalue()).group(1))
            assert left_out == 300 - len(test) - len(train)
            assert re.search(rf"The network trains on {len(train)} rows\.", stream.getvalue())

    @pytest.mark.parametrize('gap, warns', [(0.5, False), (2.5, False), (5.0, True)])
    def test_the_call_warns_when_the_gaps_leave_fewer_than_half_of_the_rows(self, gap, warns):
        """600 rows hold out 60 in 5 blocks of 12, so 540 rows are not held out. A gap of 5 blocks leaves the training
        fewer than Evaluation(warn_retained_window_fraction_below=0.5) of them."""
        x, y = np.random.default_rng(0).normal(size=(2, 600, 1))
        _, lines, said = _said(lambda: nmi.mi(x, y, split=nmi.Split(split_gap_fraction=gap), **FAST))
        warned = [text for text in said if 'Split(split_gap_fraction=...) than' in text]
        assert len(warned) == (1 if warns else 0)
        if warns:
            assert re.match(r"The network trains on \d+ of the 540 rows that are not held out \(\d+%\), below "
                            r"Evaluation\(warn_retained_window_fraction_below=0\.5\)\. The gaps of the blocked split "
                            r"leave out \d+ of the 600 rows, 60 on each side of every held-out block\.", warned[0])
        assert any(line.startswith("The gaps of the blocked split") for line in lines) != warns

    def test_a_split_without_a_gap_says_nothing(self):
        x, y = np.random.default_rng(0).normal(size=(2, 300, 1))
        _, lines, _ = _said(lambda: nmi.mi(x, y, split=nmi.Split(split_gap_fraction=0.0), **FAST))
        assert not any(line.startswith("The gaps of the blocked split") for line in lines)


class TestSignalsOfDifferentLength:

    def test_records_that_cover_different_stretches_say_how_many_samples_are_left_out(self):
        x = np.random.default_rng(0).normal(size=(400, 1))
        _, lines, said = _said(lambda: nmi.mi(nmi.Continuous(x, sample_rate=10),
                                              nmi.Continuous(x[:300], sample_rate=10), window_size=1.0, **KSG))
        assert ("The signals cover different stretches of time. The windows read the stretch from 0 to 30 that every "
                "signal covers, so they leave out 100 of the 400 samples of `x`.") in lines
        assert not any('differ in length' in text for text in said)

    def test_a_late_start_is_counted_as_well(self):
        x = np.random.default_rng(0).normal(size=(400, 1))
        _, lines, _ = _said(lambda: nmi.mi(nmi.Continuous(x, sample_rate=10),
                                           nmi.Continuous(x[50:], timestamps=5.0 + np.arange(350) / 10),
                                           window_size=1.0, **KSG))
        assert ("The signals cover different stretches of time. The windows read the stretch from 5 to 40 that every "
                "signal covers, so they leave out 50 of the 400 samples of `x`.") in lines

    def test_spike_trains_in_any_order_cover_the_stretch_of_the_sorted_trains(self):
        """A population of spike trains covers the stretch from its earliest spike to its latest one. The line of
        the log names that stretch for trains whose times come in another order than time."""
        rng = np.random.default_rng(0)
        x = [np.sort(rng.uniform(0, 100, 150)) for _ in range(3)]
        y = [train[train < 60] for train in x]

        def stretch(x, y):
            _, lines, _ = _said(lambda: nmi.mi(nmi.Spikes(x), nmi.Spikes(y), window_size=1.0, **KSG))
            return [line for line in lines if 'cover different stretches' in line]

        said = stretch(x, y)
        assert len(said) == 1
        start, end = map(float, re.search(r"the stretch from (\S+) to (\S+) that", said[0]).groups())
        assert start == pytest.approx(min(train.min() for train in x), abs=1e-3)
        assert end == pytest.approx(max(train.max() for train in y), abs=1e-3)
        assert stretch([train[::-1].copy() for train in x], [train[::-1].copy() for train in y]) == said
        assert stretch([rng.permutation(train) for train in x], [rng.permutation(train) for train in y]) == said

    def test_two_plain_arrays_of_different_length_warn_with_both_counts(self):
        x = np.random.default_rng(0).normal(size=(300, 1))
        result, _, said = _said(lambda: nmi.mi(x, x[:250], window_size=5, **KSG))
        assert ("The signals `x` and `y` have no clock and differ in length. `x` has 300 samples and `y` has 250. The "
                "call reads them on one clock from their first samples, so it leaves out the last 50 samples of `x`. "
                "Signals of different length can have different sample rates. A record with its rate, as in "
                "nmi.Continuous(data, sample_rate=...), puts each signal on a clock of its own.") in said
        assert int(result.repeats['n_windows_built'][0]) == 49

    def test_a_quantity_over_time_reads_the_first_samples_of_plain_arrays_of_different_length(self):
        rng = np.random.default_rng(0)
        source, target = rng.normal(size=(2, 300, 1))
        longer, _, said = _said(lambda: nmi.transfer_entropy(source=source, target=target[:250], history_window=2,
                                                              **KSG))
        assert any(text.startswith("The signals `source` and `target` have no clock and differ in length. `source` "
                                   "has 300 samples and `target` has 250.") for text in said)
        cut = nmi.transfer_entropy(source=source[:250], target=target[:250], history_window=2, **KSG)
        assert longer.dataframe['estimate_mean'][0] == cut.dataframe['estimate_mean'][0]

    def test_rows_built_before_the_call_are_still_refused(self):
        x = np.random.default_rng(0).normal(size=(300, 1))
        with pytest.raises(ValueError, match="differ in their number of rows"):
            nmi.mi(x, x[:250], **KSG)

    def test_signals_of_one_length_say_nothing(self):
        x = np.random.default_rng(0).normal(size=(300, 1))
        _, lines, said = _said(lambda: nmi.mi(nmi.Continuous(x, sample_rate=10), nmi.Continuous(x, sample_rate=10),
                                              window_size=1.0, **KSG))
        assert not any('stretches of time' in line for line in lines)
        assert not any('differ in length' in text for text in said)


class TestSpikes:

    @staticmethod
    def _trains():
        rng = np.random.default_rng(1)
        # The first spike lies at 0, so that the grid starts at 0 and its windows end at 20.
        return [np.concatenate([[0.0], np.sort(rng.uniform(0.01, 30, 2699))])]

    def test_the_spikes_after_the_duration_are_counted(self):
        trains = self._trains()
        after = int(np.sum(trains[0] >= 20.0))
        _, lines, _ = _said(lambda: nmi.mi(nmi.Spikes(trains, duration=20), nmi.Spikes(trains, duration=20),
                                           window_size=1.0, **KSG))
        for name in ('x', 'y'):
            assert (f"nmi.Spikes(duration=20) ends the signal `{name}` at 20. The windows leave out {after} of its "
                    f"2700 spikes, because these come at or after that time.") in lines

    def test_the_cap_of_the_slots_gives_the_dropped_spikes(self):
        # A recording of 4 s. Windows of 1 s from 0: 5, 1 and 3 spikes. The fourth window is the step that the grid
        # keeps at its end for the offset of the windows. A cap of 2 drops 3 + 0 + 1 of the 9 spikes of the three
        # windows.
        trains = [np.array([0.0, 0.1, 0.2, 0.3, 0.4, 1.5, 2.1, 2.2, 2.3, 3.5, 3.9])]
        _, _, said = _said(lambda: create_dataset(nmi.Spikes(trains, duration=4.0, max_spikes_per_window=2),
                                                  window_size=1.0))
        assert ("The fullest window of the signal `x` needs 5 slots, more than the 2 that "
                "nmi.Spikes(max_spikes_per_window=2) keeps. The cap drops 4 of the 9 spikes in the windows of the "
                "signal (44.4%).") in said

    def test_a_cap_that_drops_no_spike_says_nothing(self):
        """A train with one spike in every second has one spike in each window of 1 s. Two spikes that lie exactly one
        window apart give a row a spare slot, so a cap of 1 keeps fewer slots than the row has without it."""
        trains = [np.arange(20.0)]
        without, _, _ = _said(lambda: create_dataset(nmi.Spikes(trains), window_size=1.0))
        rows, _, said = _said(lambda: create_dataset(nmi.Spikes(trains, max_spikes_per_window=1), window_size=1.0))
        assert tuple(without.x_data.shape) == (18, 1, 2) and tuple(rows.x_data.shape) == (18, 1, 1)
        assert not any('fullest window' in text for text in said)

    def test_the_cap_warns_about_the_signal_that_loses_a_spike(self):
        """Both signals have a cap below the slots of their fullest window. The cap of `x` drops no spike, and the cap
        of `y` drops one of the two spikes of each window."""
        x, y = [np.arange(40.0)], [np.sort(np.r_[np.arange(40.0), np.arange(40.0) + 0.5])]
        _, _, said = _said(lambda: create_dataset(nmi.Spikes(x, max_spikes_per_window=1),
                                                  nmi.Spikes(y, max_spikes_per_window=1), window_size=1.0))
        assert [text for text in said if 'fullest window' in text] == [
            "The fullest window of the signal `y` needs 3 slots, more than the 1 that "
            "nmi.Spikes(max_spikes_per_window=1) keeps. The cap drops 38 of the 76 spikes in the windows of the "
            "signal (50.0%)."]

    def test_each_signal_keeps_its_own_warning_of_the_cap(self):
        rng = np.random.default_rng(0)
        x, y = [np.sort(rng.uniform(0, 30, 2700))], [np.sort(rng.uniform(0, 30, 1700))]
        _, _, said = _said(lambda: nmi.mi(nmi.Spikes(x, max_spikes_per_window=2),
                                          nmi.Spikes(y, max_spikes_per_window=2), window_size=1.0, **KSG))
        assert sum(text.startswith("The fullest window of the signal `x`") for text in said) == 1
        assert sum(text.startswith("The fullest window of the signal `y`") for text in said) == 1


class TestTheRowsOfEqualizeRows:

    def test_the_count_and_the_data_check_read_the_rows_that_are_kept(self):
        x, y = np.random.default_rng(0).normal(size=(2, 400, 1))
        _, lines, _ = _said(lambda: nmi.transfer_entropy(source=x, target=y, history_window=[2, 50],
                                                          equalize_rows=True, **KSG))
        assert sum(line == "TE(source→target): 350 rows with every offset in the series." for line in lines) == 2
        assert not any("398 rows" in line for line in lines)
        assert sum(line.startswith("Data check: 350 rows reach the estimator") for line in lines) == 2


class TestTheOffsetOfTheWindowsWithAnEstimatorThatTrainsNothing:
    """The plan of a call with a window keeps one step at the end of its grid for the offset of the windows, so
    use_random_window_offset decides how many windows every estimator reads."""

    def test_the_setting_changes_the_windows_and_warns_about_nothing(self):
        x, y = np.random.default_rng(0).normal(size=(2, 400, 1))
        default = nmi.mi(x, y, window_size=10, step_size=10, **KSG)
        off, _, said = _said(lambda: nmi.mi(x, y, window_size=10, step_size=10,
                                            training=nmi.Training(use_random_window_offset=False), **KSG))
        assert int(default.repeats['n_windows_built'][0]) == 39 and int(off.repeats['n_windows_built'][0]) == 40
        assert not any('have no effect' in text for text in said)

    def test_a_grid_over_the_setting_runs(self):
        x, y = np.random.default_rng(0).normal(size=(2, 400, 1))
        result = nmi.mi(x, y, window_size=10, step_size=10, sweep_grid={'use_random_window_offset': [True, False]},
                        **KSG)
        assert result.repeats['n_windows_built'].tolist() == [39, 40]

    def test_without_a_window_the_setting_has_no_effect(self):
        x, y = np.random.default_rng(0).normal(size=(2, 400, 1))
        _, _, said = _said(lambda: nmi.mi(x, y, training=nmi.Training(use_random_window_offset=False), **KSG))
        assert any(text.startswith("These settings have no effect in this call and are ignored: "
                                   "Training(use_random_window_offset=...)") for text in said)
        with pytest.raises(ValueError, match="sweep_grid varies 'use_random_window_offset'"):
            nmi.mi(x, y, sweep_grid={'use_random_window_offset': [True, False]}, **KSG)


def test_create_dataset_builds_the_windows_of_a_default_call():
    x, y = np.random.default_rng(0).normal(size=(2, 400, 1))
    rows = create_dataset(x, y, window_size=10, step_size=10)
    call = nmi.mi(x, y, window_size=10, step_size=10, **KSG)
    assert len(rows) == rows.n_windows_built == int(call.repeats['n_windows_built'][0]) == 39
