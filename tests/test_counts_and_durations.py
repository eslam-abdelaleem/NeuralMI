# tests/test_counts_and_durations.py
"""A count of samples and a duration follow one rule each.

A count is a whole number: one check reads every count, takes a float with a whole value such as 2.0 and refuses a
fraction and a bool with one text. A fraction of a count becomes the next whole number that honours it, and the call
says the count once. A window, a step and a lag are durations: the result records them as the plan used them, and a
warning says when a duration is no whole number of the samples or the bins of a signal. The period of a signal is
measured in one place, and a start between two samples reads the sample that the reader of the grid reads.
"""
import io
import logging
import warnings
from collections import OrderedDict

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.analysis.permutation import circular_room
from neural_mi.data.plan import RowPlan, resolve_stream
from neural_mi.training.split import block_layout

KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
_rng = np.random.default_rng(0)
X, Y = _rng.normal(size=(300, 1)), _rng.normal(size=(300, 1))


def _said(fn):
    """The texts of the warnings of ``fn``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fn()
    return [str(w.message) for w in caught]


def _logged(fn):
    """The lines of the log of ``fn`` at the info level."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    nmi.logger.addHandler(handler)
    nmi.set_verbosity('info')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fn()
    finally:
        nmi.set_verbosity('warning')
        nmi.logger.removeHandler(handler)
    return stream.getvalue().splitlines()


class TestTheRecordOfTheRows:
    """The result records the window and the step as the plan cut them."""

    def test_a_window_and_a_step_of_a_fraction_of_a_sample(self):
        """A window of 2.5 samples takes 3 samples, and a step of 0.5 samples steps by 1 sample."""
        r = nmi.mi(X, Y, window_size=2.5, step_size=0.5, **KSG)
        assert r.repeats[['row_span', 'row_step']].iloc[0].tolist() == [3.0, 1.0]

    @pytest.mark.parametrize('more, span, step', [(dict(window_size=[4, 2]), [4.0, 2.0], [4.0, 2.0]),
                                                  (dict(window_size=4, step_size=[4, 1, 2]), 4.0, [4.0, 1.0, 2.0])])
    def test_a_list_records_the_span_and_the_step_that_each_value_read(self, more, span, step):
        """settings holds the value that every configuration read, or each value once in the order of the call."""
        r = nmi.mi(X, Y, **more, **KSG)
        assert (r.settings['row_span'], r.settings['row_step']) == (span, step)

    def test_the_step_on_the_grid_in_time_stays_a_duration(self):
        """With an interpolation the plan reads the grid in time. The step stays 0.25 s, and a window of 0.5 s takes
        13 samples of 25 Hz and the reach of the line beyond them."""
        t = np.arange(300) / 25.0
        r = nmi.mi(nmi.Continuous(X, timestamps=t), nmi.Continuous(Y, timestamps=t, interpolation_method='linear'),
                   window_size=0.5, step_size=0.25, **KSG)
        assert r.repeats['row_step'][0] == pytest.approx(0.25)
        assert r.repeats['row_span'][0] == pytest.approx(13 * 0.04 + 0.04)


class TestACountIsAWholeNumber:
    """One check reads every count. It takes a float with a whole value and refuses a fraction and a bool."""

    @pytest.mark.parametrize('call', [
        lambda: nmi.transfer_entropy(source=X, target=Y, history_window=2.0, **KSG),
        lambda: nmi.transfer_entropy(source=X, target=Y, history_window=2, stride=2.0, **KSG),
        lambda: nmi.mi(X, Y, n_repeats=2.0, **KSG),
        lambda: nmi.mi(X, Y, estimator=nmi.Estimator('ksg', n_neighbors=4.0), show_progress=False),
        lambda: nmi.custom_quantity({'x': X, 'y': Y}, {'A': [('x', -1.0)], 'B': [('y', 0)]}, **KSG),
    ], ids=['history_window', 'stride', 'n_repeats', 'n_neighbors', 'offset of a spec'])
    def test_a_whole_float_counts(self, call):
        call()

    def test_a_whole_float_gives_the_number_of_the_whole_number(self):
        one = nmi.transfer_entropy(source=X, target=Y, history_window=2.0, **KSG).dataframe['estimate_mean'][0]
        two = nmi.transfer_entropy(source=X, target=Y, history_window=2, **KSG).dataframe['estimate_mean'][0]
        assert one == two
        assert nmi.mi(X, Y, n_repeats=2.0, **KSG).dataframe['n_repeats'][0] == 2

    def test_the_transforms_take_a_whole_float(self):
        from neural_mi.transforms import PCA, ARWhitening
        assert PCA(2.0).n_components == 2 and ARWhitening(3.0).order == 3

    @pytest.mark.parametrize('call, text', [
        (lambda: nmi.transfer_entropy(source=X, target=Y, history_window=2.5, **KSG),
         r"transfer_entropy\(history_window=\.\.\.\) must be a whole number of at least 1\. It is 2\.5\."),
        (lambda: nmi.transfer_entropy(source=X, target=Y, history_window=2, stride=True, **KSG),
         r"transfer_entropy\(stride=\.\.\.\) must be a whole number of at least 1\. It is True\."),
        (lambda: nmi.mi(X, Y, n_repeats=1.5, **KSG), r"n_repeats=\.\.\. must be a whole number of at least 1\. It is 1\.5\."),
        (lambda: nmi.custom_quantity({'x': X, 'y': Y}, {'A': [('x', -0.5)], 'B': [('y', 0)]}, **KSG),
         r"The offset of `x` in group 'A' must be a whole number\. It is -0\.5\. An offset counts time steps\."),
    ], ids=['history_window', 'stride', 'n_repeats', 'offset of a spec'])
    def test_a_fraction_is_refused_with_one_text(self, call, text):
        with pytest.raises(TypeError, match=text):
            call()


class TestAFractionThatBecomesACount:
    """The labels that keep a categorical window are the next whole number that honours the fraction. The call says
    the blocks of the split and the bounds of a circular shift once."""

    def test_the_layout_of_the_blocks(self):
        """The blocks and the gap that the split uses, which the data check gives."""
        assert block_layout(300, 0.9, 5, 0.5) == (30, 5, 6, 3)

    def test_more_blocks_than_held_out_rows(self):
        """A block holds one row at least, and the data check says how many blocks the split holds out."""
        assert block_layout(300, 0.9, 1000, 0.5)[:3] == (30, 30, 1)
        lines = _logged(lambda: nmi.mi(X, Y, split=nmi.Split(n_test_blocks=1000), training=nmi.Training(max_epochs=1),
                                       model=nmi.Model(hidden_dim=8, embedding_dim=2), show_progress=False, seed=0))
        assert any('30 of them held out in 30 blocks of 1 row, with a gap of 0 rows on each side of each block' in line
                   for line in lines)

    @pytest.mark.parametrize('n_blocks, how', [
        (61, 'in 61 blocks of 3 or more rows, with a gap of 0 rows on each side of each block'), (62, 'at random'),
        (1000, 'at random')])
    def test_blocks_without_room_are_held_out_at_random(self, n_blocks, how):
        """300 rows with 240 held out. The 60 other rows lie between 61 blocks at most. With more blocks the split
        holds out rows at random, and the data check says so."""
        lines = _logged(lambda: nmi.mi(X, Y, split=nmi.Split(train_fraction=0.2, n_test_blocks=n_blocks,
                                                             split_gap_fraction=0.0),
                                       training=nmi.Training(max_epochs=1),
                                       model=nmi.Model(hidden_dim=8, embedding_dim=2), show_progress=False, seed=0))
        assert any(f'240 of them held out {how}. ' in line for line in lines)

    def test_the_bounds_of_a_circular_shift_are_said_once(self):
        x, y = np.random.default_rng(0).normal(size=(2, 300, 1))
        lines = _logged(lambda: nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=3), **KSG))
        lo, hi = circular_room(300, 0.1)
        assert sum(f"by {lo} to {hi} samples" in line for line in lines) == 1

    def test_the_labels_that_keep_a_categorical_window(self):
        """With 7 labels in each window of 100 slots, min_coverage_fraction=0.07 keeps every window, and 0.08 keeps
        none. 0.07 * 100 is 7.000000000000001 in floats, so the call dropped every window."""
        k = np.arange(6000)
        stamped = (k % 100) < 7
        labels = nmi.Categorical((k[stamped] % 2).astype(int), timestamps=k[stamped] / 100.0,
                                 min_coverage_fraction=0.07)
        signal = nmi.Continuous(np.random.default_rng(0).normal(size=(6000, 1)), timestamps=k / 100.0)
        rows = nmi.data.create_dataset(signal, labels, window_size=1.0)
        assert rows.n_windows_retained == rows.n_windows_built == 58
        with pytest.raises(ValueError, match=r"has labels in fewer than 8 of the 100 slots of 58 of them "
                                             r"\(min_coverage_fraction=0\.08\)"):
            nmi.data.create_dataset(signal, nmi.Categorical((k[stamped] % 2).astype(int), timestamps=k[stamped] / 100.0,
                                                            min_coverage_fraction=0.08), window_size=1.0)


class TestAWindowThatIsNoWholeNumberOfBins:

    def test_a_spike_window_warns_with_its_bins(self):
        spikes = [np.sort(_rng.uniform(0, 60, 1200))]
        said = _said(lambda: nmi.mi(nmi.Spikes(spikes, bin_size=0.4), nmi.Spikes(spikes, bin_size=0.4),
                                    window_size=5.0, **KSG))
        assert ("In bins of the signals `x` and `y`, window_size=5 is 12.5. Each window takes 13 bins of 0.384615."
                in said)


class TestThePeriodOfASignal:
    """The period of a signal is measured in one place (grid.sample_clock)."""

    def test_a_quantity_over_time_on_a_clock_with_jitter_keeps_its_rows(self):
        """The median of stamps with jitter is off by a few parts in ten thousand, so a quantity over time read 596
        of 599 rows and said that the signal reads between its samples."""
        n = 600
        t = np.arange(n) / 100.0 + np.random.default_rng(1).uniform(-0.0002, 0.0002, n)
        lines = _logged(lambda: nmi.transfer_entropy(source=nmi.Continuous(X.repeat(2, 0), timestamps=t),
                                                     target=nmi.Continuous(Y.repeat(2, 0), timestamps=t),
                                                     history_window=1, **KSG))
        assert any('Data check: 599 rows reach the estimator' in line for line in lines)
        assert not any('between its samples' in line for line in lines)

    def test_the_warning_about_the_first_interval_names_the_period_that_the_windows_read(self):
        t = np.r_[0.0, np.arange(1, 300) / 100.0 + 0.005]
        said = _said(lambda: nmi.mi(nmi.Continuous(X, timestamps=t), nmi.Continuous(Y, timestamps=t),
                                    window_size=0.05, **KSG))
        warning = next(text for text in said if text.startswith('The first inter-sample interval'))
        assert 'the mean of the intervals of one period' in warning


class TestASampleRateBesideTimeStamps:
    """A record that holds time stamps and a sample rate gives its period twice. The call stops when the two periods
    differ by more than a hundredth of the period of the time stamps, and the message gives both. A rate that agrees
    with the time stamps gives the period, and a refusal of a window names it. Labels that are read at their time
    stamps lie on no clock, so their rate gives the length of a slot."""

    @staticmethod
    def _stamps():
        rng, k = np.random.default_rng(0), np.arange(300)
        return {'a regular clock': k / 100.0,
                'stamps off by about 10 % of a period': k / 100.0 + rng.normal(0, 0.001, 300),
                'intervals with a noise of 2 %': np.r_[0.0, np.cumsum(0.01 * (1 + rng.normal(0, 0.02, 299)))],
                'a rate that falls by 0.2 %': 0.01 * k * (1 + 1e-3 * k / 300),
                'every 50th sample missing': np.delete(np.arange(306) / 100.0, np.arange(49, 306, 50))}

    @pytest.mark.parametrize('record', [nmi.Continuous, lambda data, **kw: nmi.Categorical(np.arange(len(data)) % 3, **kw)])
    @pytest.mark.parametrize('rate, period', [(50, '0.02'), (200, '0.005')])
    def test_a_rate_that_conflicts_with_the_stamps_stops_the_call(self, record, rate, period):
        t = np.arange(300) / 100.0
        with pytest.raises(ValueError, match=rf"gives its period twice: {period} by sample_rate={rate} and 0\.01 by its "
                                             rf"time stamps\."):
            nmi.mi(record(X, timestamps=t, sample_rate=rate), nmi.Continuous(Y, timestamps=t), window_size=0.1, **KSG)

    def test_a_grid_over_the_rate_checks_each_value(self):
        t = np.arange(300) / 100.0
        with pytest.raises(ValueError, match=r"0\.02 by sample_rate=50 and 0\.01 by its time stamps"):
            nmi.mi(nmi.Continuous(X, timestamps=t), nmi.Continuous(Y, timestamps=t), window_size=0.1,
                   sweep_grid={'sample_rate': [100, 50]}, **KSG)

    @pytest.mark.parametrize('kind', ['a regular clock', 'stamps off by about 10 % of a period',
                                      'intervals with a noise of 2 %', 'a rate that falls by 0.2 %',
                                      'every 50th sample missing'])
    def test_the_right_rate_beside_each_kind_of_stamps_runs(self, kind):
        t = self._stamps()[kind]
        x = np.random.default_rng(1).normal(size=(len(t), 1))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            nmi.mi(nmi.Continuous(x, timestamps=t, sample_rate=100), nmi.Continuous(x, timestamps=t, sample_rate=100),
                   window_size=0.1, **KSG)

    def test_labels_read_at_their_time_stamps_take_a_rate(self):
        events = np.sort(np.random.default_rng(2).uniform(0, 30, 100))
        x = nmi.Continuous(np.random.default_rng(3).normal(size=(3000, 1)), timestamps=np.arange(3000) / 100.0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            nmi.data.create_dataset(x, nmi.Categorical(np.arange(100) % 3, timestamps=events, reading_method='timestamps',
                                              sample_rate=10), window_size=0.5)

    def test_a_window_longer_than_the_samples_at_the_rate(self):
        # Y starts 3.3 periods after X, so the call reads both on the grid in time.
        t = np.arange(300) / 1000.0
        with pytest.raises(ValueError, match=r"A window takes 500 samples of the signal `x` at its sample period of "
                                             r"0\.001, from nmi\.Continuous\(sample_rate=1000\)\. The signal holds 300 "
                                             r"samples\."):
            nmi.mi(nmi.Continuous(X, timestamps=t, sample_rate=1000),
                   nmi.Continuous(Y, timestamps=t + 0.0033, sample_rate=1000), window_size=0.5, **KSG)


class TestAStartBetweenTwoSamples:
    """Two signals are cut by their sample numbers only when the first sample of each is the sample that a start at
    the first sample of X reads: the nearest, and the earlier one at a tie."""

    @staticmethod
    def _first_row(delta):
        data = np.arange(50.0).reshape(50, 1)
        t = np.arange(50) / 100.0
        x = resolve_stream(data, t, 'continuous', {'window_size': 0.01})
        y = resolve_stream(data + 1000, t + delta / 100.0, 'continuous', {'window_size': 0.01})
        plan = RowPlan(OrderedDict(x=x, y=y))
        windows = plan.rows()['windows']
        return plan.route, float(windows['x'][0, 0, 0]), float(windows['y'][0, 0, 0])

    @pytest.mark.parametrize('delta, expected', [
        (0.3, ('unfold', 0.0, 1000.0)),
        (0.47, ('grid', 1.0, 1000.0)),
        (0.5, ('grid', 1.0, 1000.0)),
        (-0.52, ('unfold', 0.0, 1000.0)),
        (-0.6, ('grid', 0.0, 1001.0)),
    ])
    def test_the_pairs_of_samples_follow_the_reader(self, delta, expected):
        """Y lies ``delta`` periods after X. A start at X's sample 1 reads Y 0.53 periods after Y's sample 0 when Y
        is 0.47 periods late, so it reads Y's sample 0."""
        assert self._first_row(delta) == expected


class TestTheWords:

    def test_no_text_of_the_package_says_timepoint(self):
        import pathlib
        package = pathlib.Path(nmi.__file__).parent
        found = [str(p.relative_to(package)) for p in package.rglob('*.py') if 'timepoint' in p.read_text().lower()]
        assert not found
