"""dimensionality(): the MI against embedding dimension and where it saturates.

The procedure is tested with a stand-in for the fitting step that returns known
curves, so the grid, the early stop, the extension, the readings and the warnings
are checked exactly and fast. One small real run checks the wiring end to end.
"""
import itertools
import logging
import math
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.analysis import dimensionality as dim
from neural_mi.analysis.dimensionality import dimensionality_steps, lagged_streams
from neural_mi.analysis.analyses import analysis_settings
from neural_mi.analysis.estimate import stream_plan
from neural_mi.analysis.runner import drive
from neural_mi.data.plan import Stream
from tests.plan_factory import halves_of


def run_dimensionality_analysis(x, params, y_data=None, user_set_keys=None, **given):
    """The analysis with its settings resolved from ``given``, as a call resolves them. A call hands the analysis the
    plan of its streams (data.plan.RowPlan), so raw rows become records without a processor."""
    own = analysis_settings('dimensionality', given)
    streams = {name: data if isinstance(data, Stream) else Stream(data)
               for name, data in (('x', x), ('y', y_data)) if data is not None}
    steps = dimensionality_steps(stream_plan(lagged_streams(streams, own), params), params, has_y=y_data is not None,
                                 user_set_keys=set(params) if user_set_keys is None else user_set_keys, **own)
    return drive([steps], n_workers=1)[0]
from neural_mi.analysis.analyses import ANALYSES

# The settings of the function at their defaults, declared in ANALYSES.
_SETTINGS = ANALYSES['dimensionality'].settings
CONFIRM = _SETTINGS['confirm_steps']['default']

BITS = math.log(2)          # one bit in nats
TOTAL = 4 * BITS            # the fake curves carry 4 bits


class FakeFits:
    """Stands in for ``_fit``, a step of the runner: every network reads ``curve(k, split, restart)``, and the step
    returns the fits without handing a batch to the runner."""

    def __init__(self, curve, pr=3.0, test_ratio=0.97, test_eval_rows=1000, eval_blocks=1):
        self.curve, self.pr, self.test_ratio, self.test_eval_rows = curve, pr, test_ratio, test_eval_rows
        self.eval_blocks = eval_blocks
        self.calls, self.params, self.splits = [], [], []

    def __call__(self, views, ks, n_restarts):
        self.calls.append(list(ks))
        self.splits.append([v[0] for v in views])
        out = []
        for channel_split_id, _rows, params in views:
            self.params.append(params)
            for k in ks:
                for r in range(n_restarts):
                    mi = self.curve(k, channel_split_id, r)
                    out.append(dict(channel_split_id=channel_split_id, embedding_dim=k, repeat_id=r, train_mi=mi,
                                    test_mi=self.test_ratio * mi, test_eval_rows=self.test_eval_rows,
                                    n_test_eval_blocks=self.eval_blocks, participation_ratio_singular=self.pr, participation_ratio_eig=self.pr,
                                    best_epoch=5, test_mi_history=[0.0] * 20))
        return out
        yield  # makes the method a generator, as the step that it stands in for is


def saturating_at(d):
    return lambda k, s, r: TOTAL * min(k, d) / d


@pytest.fixture
def xy():
    return torch.randn(200, 6), torch.randn(200, 6)


def analyse(monkeypatch, fake, x, y=None, **kwargs):
    monkeypatch.setattr(dim, '_fit', fake)
    kwargs.setdefault('n_restarts', 2)
    return run_dimensionality_analysis(x, {'split_method': 'random'}, y_data=y, **kwargs)


# ---------------------------------------------------------------------------
# The grid, the curve and the reading
# ---------------------------------------------------------------------------

class TestGrid:
    def test_a_small_participation_ratio_runs_one_to_ten(self, caplog):
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            assert dim._default_grid(3.0) == list(range(1, 11))
        assert not caplog.records

    def test_a_middle_ratio_runs_one_to_twenty_and_says_so(self, caplog):
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            assert dim._default_grid(7.0) == list(range(1, 21))
        assert '1 to 20' in caplog.text

    def test_a_large_ratio_runs_a_log_grid_to_twice_the_ratio(self, caplog):
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            grid = dim._default_grid(15.0)
        assert grid[0] == 1 and grid[-1] == 30 and len(grid) <= 10
        assert 'log scale' in caplog.text and 'embedding_dims' in caplog.text

    def test_the_log_grid_is_increasing_and_spans_its_range(self):
        grid = dim._log_grid(11, 63, dim.GRID_POINTS)
        assert grid[0] == 11 and grid[-1] == 63 and grid == sorted(set(grid))


class TestReading:
    def test_the_curve_is_the_running_maximum(self):
        assert dim._curve({1: 1.0, 2: 3.0, 3: 2.5, 4: 3.2}) == {1: 1.0, 2: 3.0, 3: 3.0, 4: 3.2}

    def test_the_reading_is_the_first_k_at_the_threshold(self):
        best = {1: 1.0, 2: 2.0, 3: 3.9, 4: 4.0, 64: 4.0}
        assert dim._reading(best, 0.95) == (3, 4.0)

    def test_the_best_restart_counts(self):
        fits = [dict(channel_split_id=0, embedding_dim=2, train_mi=v) for v in (1.0, 3.0, 2.0)]
        assert dim._best(fits, 0) == {2: 3.0}

    def test_three_consecutive_values_confirm(self):
        best = {1: 1.0, 2: 4.0, 3: 4.0, 4: 4.0}
        assert dim._confirmed(best, [1, 2, 3], 3.8, CONFIRM) is None
        assert dim._confirmed(best, [1, 2, 3, 4], 3.8, CONFIRM) == 2


# ---------------------------------------------------------------------------
# The procedure
# ---------------------------------------------------------------------------

class TestProcedure:
    def test_the_reading_matches_a_known_dimension(self, monkeypatch, xy):
        fits, info = analyse(monkeypatch, FakeFits(saturating_at(3)), *xy)
        assert info['dimension_at_most'] == 3
        assert info['dimension_at_most_per_split'] == {0: 3}
        assert info['dimension_at_most_std'] is None

    def test_the_reference_fit_runs_first(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(3))
        _, info = analyse(monkeypatch, fake, *xy)
        assert fake.calls[0] == [64] and info['reference_dim'] == 64

    def test_the_default_grid_stops_after_three_values_at_the_threshold(self, monkeypatch, xy, caplog):
        fake = FakeFits(saturating_at(3))
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            _, info = analyse(monkeypatch, fake, *xy)
        assert fake.calls[1:] == [[1, 2, 3], [4, 5, 6]]
        assert info['has_stopped_early'] and info['embedding_dims'] == [1, 2, 3, 4, 5, 6, 64]
        assert any('the grid stopped at embedding_dim=6' in r.getMessage() for r in caplog.records)

    def test_explicit_embedding_dims_are_all_fitted(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(3))
        _, info = analyse(monkeypatch, fake, *xy, embedding_dims=range(1, 9))
        assert fake.calls[1:] == [list(range(1, 9))]
        assert not info['has_stopped_early'] and info['dimension_at_most'] == 3

    def test_a_reference_close_to_its_ratio_is_refitted_larger(self, monkeypatch, xy, caplog):
        fake = FakeFits(saturating_at(3), pr=40.0)
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            _, info = analyse(monkeypatch, fake, *xy, embedding_dims=[1, 2, 3, 4])
        assert fake.calls[:2] == [[64], [160]] and info['reference_dim'] == 160
        assert any('refitted at embedding_dim=160' in r.getMessage() for r in caplog.records)

    def test_a_reference_you_set_is_kept(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(3), pr=40.0)
        _, info = analyse(monkeypatch, fake, *xy, reference_dim=16, embedding_dims=[1, 2, 3, 4])
        assert fake.calls[0] == [16] and info['reference_dim'] == 16

    def test_a_curve_still_climbing_past_the_grid_extends_it(self, monkeypatch, xy, caplog):
        fake = FakeFits(saturating_at(30), pr=3.0)
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            _, info = analyse(monkeypatch, fake, *xy)
        assert any('is extended over' in r.getMessage() for r in caplog.records)
        assert 28 <= info['dimension_at_most'] < 64
        # The extension stopped before its last value, and has_stopped_early says so.
        assert info['has_stopped_early'] and 63 not in info['embedding_dims']

    def test_each_split_stops_once_its_own_reading_is_confirmed(self, monkeypatch, xy):
        """A split that has confirmed its dimension fits no more values, so its fits are those of a call
        with that split alone."""
        fake = FakeFits(lambda k, s, r: TOTAL * min(k, 2 + 4 * s) / (2 + 4 * s))
        _, info = analyse(monkeypatch, fake, xy[0], n_channel_splits=2)
        assert fake.calls[1:] == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        assert fake.splits[1:] == [[0, 1], [0, 1], [1]]
        assert info['dimension_at_most_per_split'] == {0: 2, 1: 6} and info['has_stopped_early']

    def test_only_the_splits_short_of_the_threshold_are_extended(self, monkeypatch, xy):
        fake = FakeFits(lambda k, s, r: TOTAL * min(k, 2) / 2 if s == 0 else TOTAL * min(k, 30) / 30)
        _, info = analyse(monkeypatch, fake, xy[0], n_channel_splits=2)
        extended = [splits for ks, splits in zip(fake.calls[1:], fake.splits[1:]) if ks[0] > 10]
        assert extended and all(splits == [1] for splits in extended)
        assert info['dimension_at_most_per_split'][0] == 2

    def test_a_curve_saturating_only_at_the_reference_warns(self, monkeypatch, xy):
        fake = FakeFits(lambda k, s, r: TOTAL * k / 64)
        with pytest.warns(UserWarning, match='only at the reference'):
            _, info = analyse(monkeypatch, fake, *xy, embedding_dims=[1, 2, 4])
        assert info['dimension_at_most_per_split'][0] == 64

    def test_several_random_splits_give_a_median_and_a_spread(self, monkeypatch, xy):
        fake = FakeFits(lambda k, s, r: TOTAL * min(k, 2 + s) / (2 + s))
        _, info = analyse(monkeypatch, fake, xy[0], n_channel_splits=3, embedding_dims=range(1, 8))
        assert info['dimension_at_most_per_split'] == {0: 2, 1: 3, 2: 4}
        assert info['dimension_at_most'] == 3
        assert info['dimension_at_most_std'] == pytest.approx(1.0)

    def test_x_alone_is_split_five_times_by_default(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(2))
        _, info = analyse(monkeypatch, fake, xy[0], embedding_dims=[1, 2, 3])
        assert len(info['dimension_at_most_per_split']) == 5

    def test_the_restarts_share_one_held_out_set(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(2))
        analyse(monkeypatch, fake, xy[0], n_channel_splits=2, embedding_dims=[1, 2, 3])
        tests = [tuple(np.asarray(p['test_indices'])) for p in fake.params]
        assert len(set(tests)) == 1


class TestTheNextSmallerValue:
    """A grid on a log scale skips values below the reading. The last line of the log and the summary then name the
    next smaller value that was fitted."""

    def test_a_log_grid_names_the_next_smaller_value(self, monkeypatch, xy, caplog):
        fake = FakeFits(saturating_at(11), pr=15.0)
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            _, info = analyse(monkeypatch, fake, *xy)
        reading = info['dimension_at_most']
        below = max(k for k in info['embedding_dims'] if k < reading)
        assert below < reading - 1
        assert f"The next smaller embedding_dim that was fitted is {below}." in caplog.text

    def test_a_grid_of_every_value_names_none(self, monkeypatch, xy, caplog):
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            analyse(monkeypatch, FakeFits(saturating_at(3)), *xy)
        assert 'The next smaller embedding_dim' not in caplog.text

    def test_the_summary_names_it(self):
        from neural_mi.results import _summary_dimensionality
        from tests.results_factory import make_results
        result = make_results('dimensionality', [{'config_id': 0, 'channel_split_id': 0, 'embedding_dim': 14, 'repeat_id': 0,
                                                  'estimate': 1.0}], axis_keys=('channel_split_id', 'embedding_dim'),
                              details={0: {'dimension_at_most': 14, 'embedding_dims': [1, 2, 3, 5, 7, 10, 14, 21, 64],
                                           'plateau_fraction': 0.95, 'reference_dim': 64,
                                           'participation_ratio_singular': 15.0}})
        assert '  The next smaller embedding_dim that was fitted is 10.' in _summary_dimensionality(result, 'bits', 1)

    @pytest.mark.parametrize('reading, fitted, below', [
        (14, [1, 2, 3, 5, 7, 10, 14, 21, 64], 10), (3, [1, 2, 3, 4, 64], None), (3.5, [1, 2, 3, 4, 5], None),
        (None, [1, 2], None), (1, [1, 2], None)])
    def test_the_next_smaller_value(self, reading, fitted, below):
        from neural_mi.results import next_smaller_fitted
        assert next_smaller_fitted(reading, fitted) == below


def _summary_of_a_reading(reading, n_configs=1, spread=None):
    """The lines of summary() on the reported dimension of a result whose configurations all read ``reading``."""
    from neural_mi.results import _summary_dimensionality
    from tests.results_factory import make_results
    rows = [{'config_id': cid, 'hidden_dim': 8 * (cid + 1), 'channel_split_id': 0, 'embedding_dim': 2, 'repeat_id': 0,
             'estimate': 1.0} for cid in range(n_configs)]
    entry = {'dimension_at_most': reading, 'dimension_at_most_std': spread, 'embedding_dims': [1, 2, 3],
             'plateau_fraction': 0.95, 'reference_dim': 3, 'participation_ratio_singular': 2.0}
    result = make_results('dimensionality', rows, config_keys=('hidden_dim',) if n_configs > 1 else (),
                          axis_keys=('channel_split_id', 'embedding_dim'), details={cid: dict(entry) for cid in range(n_configs)})
    return [line for line in _summary_dimensionality(result, 'bits', n_configs) if 'Participation' not in line]


class TestTheTextsOfTheReportedDimension:
    """The line of the log, the summary and the title of the figure write the reported dimension with one text
    (visualize.plot.reported_dimension): a count of one in the singular, and the words of the warning for a result
    without a reported dimension."""

    @pytest.mark.parametrize('reading, text', [(None, 'no reported dimension'), (1, 'at most 1 embedding dimension'),
                                               (3, 'at most 3 embedding dimensions'),
                                               (2.5, 'at most 2.5 embedding dimensions')])
    def test_the_text_of_a_reading(self, reading, text):
        from neural_mi.visualize.plot import reported_dimension
        assert reported_dimension(reading) == text

    @pytest.mark.parametrize('curve, line', [
        (lambda k, s, r: 0.0, '--- Dimensionality: no reported dimension ---'),
        (saturating_at(1), '--- Dimensionality: at most 1 embedding dimension ---'),
        (saturating_at(3), '--- Dimensionality: at most 3 embedding dimensions ---'),
    ])
    def test_the_line_of_the_log(self, monkeypatch, xy, caplog, curve, line):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with caplog.at_level(logging.INFO, logger='neural_mi'):
                analyse(monkeypatch, FakeFits(curve), *xy, embedding_dims=range(1, 6))
        assert line in [record.getMessage() for record in caplog.records]
        assert 'None' not in caplog.text

    @pytest.mark.parametrize('reading, spread, line', [
        (None, None, '  No reported dimension'),
        (1, None, '  At most 1 embedding dimension carries 95% of the MI'),
        (3, None, '  At most 3 embedding dimensions carry 95% of the MI'),
        (2.5, 0.7, '  At most 2.5 embedding dimensions carry 95% of the MI ± 0.7 over splits'),
    ])
    def test_the_line_of_the_summary(self, reading, spread, line):
        assert _summary_of_a_reading(reading, spread=spread) == [line]

    @pytest.mark.parametrize('reading, title', [
        (None, 'no reported dimension'),
        (1, 'at most 1 embedding dimension carries 95% of the MI'),
        (3, 'at most 3 embedding dimensions carry 95% of the MI'),
    ])
    def test_the_title_of_the_figure(self, reading, title):
        from tests.results_factory import make_results
        rows = [{'config_id': 0, 'channel_split_id': 0, 'embedding_dim': k, 'repeat_id': 0, 'estimate': 1.0,
                 'mi_running_max': 1.0} for k in (1, 2, 3)]
        entry = {'dimension_at_most': reading, 'dimension_at_most_per_split': {0: reading}, 'plateau_mi': {0: 1.0},
                 'embedding_dims': [1, 2, 3], 'plateau_fraction': 0.95, 'reference_dim': 3,
                 'participation_ratio_singular': 2.0}
        ax = make_results('dimensionality', rows, axis_keys=('channel_split_id', 'embedding_dim'),
                          details={0: entry}).plot(show=False)
        assert ax.get_title() == title
        plt.close('all')

    def test_the_summary_names_each_configuration(self):
        assert _summary_of_a_reading(None, n_configs=2) == ['  No reported dimension  (configuration 0)',
                                                            '  No reported dimension  (configuration 1)']
        assert _summary_of_a_reading(1, n_configs=2)[1] == ('  At most 1 embedding dimension carries 95% of the MI'
                                                            '  (configuration 1)')

    def test_a_call_whose_networks_learn_nothing_says_that_it_reports_no_dimension(self, capsys):
        """A learning rate of 1e-9 leaves the networks where they start, so no curve rises above 0."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.dimensionality(np.random.default_rng(3).normal(size=(300, 4)), embedding_dims=[1, 2],
                                        reference_dim=3, n_restarts=1, n_channel_splits=1, seed=0, n_workers=1,
                                        training=nmi.Training(max_epochs=2, batch_size=64, learning_rate=1e-9),
                                        show_progress=False)
        assert any('they have no reported dimension' in str(w.message) for w in caught)
        assert result.get('dimension_at_most') is None
        result.summary()
        out = capsys.readouterr().out
        assert '  No reported dimension\n' in out and 'None' not in out


class TestWarnings:
    def test_restarts_that_disagree_below_the_reading_warn(self, monkeypatch, xy):
        fake = FakeFits(lambda k, s, r: TOTAL * min(k, 3) / 3 * (0.5 if r == 0 and k < 3 else 1.0))
        with pytest.warns(UserWarning, match='below the reported dimension differ by more than'):
            analyse(monkeypatch, fake, *xy, embedding_dims=range(1, 6))

    def test_a_held_out_plateau_far_below_the_training_side_warns(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(3), test_ratio=0.7)
        with pytest.warns(UserWarning, match='may then be too high'):
            analyse(monkeypatch, fake, *xy, embedding_dims=range(1, 6))

    def test_a_plateau_near_the_ceiling_warns(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(3), test_eval_rows=20)
        with pytest.warns(UserWarning, match='near its evaluation ceiling'):
            analyse(monkeypatch, fake, *xy, embedding_dims=range(1, 6))

    def test_the_ceiling_is_that_of_one_evaluation_block(self, monkeypatch, xy):
        """40 held-out rows scored in two blocks of 20 have the ceiling log(20), not log(40)."""
        for blocks, warned in ((1, False), (2, True)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                analyse(monkeypatch, FakeFits(saturating_at(3), test_eval_rows=40, eval_blocks=blocks), *xy,
                        embedding_dims=range(1, 6))
            assert any('near its evaluation ceiling' in str(w.message) for w in caught) == warned

    def test_a_reported_dimension_that_the_next_values_do_not_reach_warns(self, monkeypatch, xy):
        # One restart at k=2 comes out at the plateau. The best restarts at 3 and 4 stay below it.
        curve = lambda k, s, r: TOTAL if (k == 2 and r == 0) else TOTAL * min(k, 5) / 5
        with pytest.warns(UserWarning, match='falls below that share again'):
            _, info = analyse(monkeypatch, FakeFits(curve), *xy, embedding_dims=range(1, 9))
        assert info['dimension_at_most'] == 2

    def test_a_reported_dimension_at_the_end_of_the_grid_warns(self, monkeypatch, xy):
        with pytest.warns(UserWarning, match='among the last 2 values of the grid'):
            analyse(monkeypatch, FakeFits(saturating_at(3)), *xy, embedding_dims=[1, 2, 3, 4])

    def test_reference_restarts_that_differ_do_not_make_the_held_out_check_warn(self, monkeypatch, xy):
        """The check compares the held-out and training MI of the same reference networks, so one weaker
        restart lowers both of its medians."""
        curve = lambda k, s, r: TOTAL * min(k, 3) / 3 * (0.75 if k == 64 and r == 1 else 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            analyse(monkeypatch, FakeFits(curve), *xy, embedding_dims=range(1, 6))

    def test_views_that_share_nothing_have_no_reading(self, monkeypatch, xy):
        with pytest.warns(UserWarning, match='share no information'):
            _, info = analyse(monkeypatch, FakeFits(lambda k, s, r: 0.0), *xy, embedding_dims=[1, 2])
        assert info['dimension_at_most'] is None

    def test_a_clean_curve_raises_no_warning(self, monkeypatch, xy):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            analyse(monkeypatch, FakeFits(saturating_at(3)), *xy, embedding_dims=range(1, 6))


class TestThresholds:
    """The default grid reads the constants of the module (GRID_REACH and the constants after it). The warnings
    about the fits read the arguments of the function, and each warning names its argument."""

    def test_the_grid_settings_size_the_grid(self, monkeypatch):
        # A participation ratio of 3 at GRID_REACH=2 reaches 6.
        monkeypatch.setattr(dim, 'GRID_SMALL', 4)
        assert dim._default_grid(3.0) == list(range(1, 21))
        monkeypatch.setattr(dim, 'GRID_MEDIUM', 8)
        assert dim._default_grid(3.0) == list(range(1, 9))
        for name, value in (('GRID_SMALL', 10), ('GRID_MEDIUM', 20), ('GRID_REACH', 10.0), ('GRID_POINTS', 5)):
            monkeypatch.setattr(dim, name, value)
        grid = dim._default_grid(3.0)
        assert grid[0] == 1 and grid[-1] == 30 and len(grid) <= 5

    def test_confirm_steps(self):
        best = {1: 1.0, 2: 4.0, 3: 4.0, 4: 4.0}
        assert dim._confirmed(best, [1, 2, 3], 3.8, 2) == 2
        assert dim._confirmed(best, [1, 2, 3], 3.8, 3) is None

    def test_reference_fill_and_refit_reach(self, monkeypatch, xy):
        monkeypatch.setattr(dim, 'REFERENCE_FILL', 0.05)
        monkeypatch.setattr(dim, 'REFIT_REACH', 50.0)
        fake = FakeFits(saturating_at(3))
        analyse(monkeypatch, fake, *xy)
        # 2 x 3 reaches 0.05 of the reference 64, so the reference is fitted again at 50 x 3.
        assert fake.calls[:2] == [[64], [150]]

    def test_warn_restart_spread_above(self, monkeypatch, xy):
        curve = lambda k, s, r: TOTAL * min(k, 3) / 3 * (0.5 if r == 0 and k < 3 else 1.0)
        with pytest.warns(UserWarning, match=r'dimensionality\(warn_restart_spread_above=0.1\) '):
            analyse(monkeypatch, FakeFits(curve), *xy, embedding_dims=range(1, 6))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            analyse(monkeypatch, FakeFits(curve), *xy, embedding_dims=range(1, 6), warn_restart_spread_above=0.5)

    def test_warn_reference_held_out_shortfall_above_through_the_function(self, monkeypatch, xy):
        monkeypatch.setattr(dim, '_fit', FakeFits(saturating_at(3), test_ratio=0.7))
        x, y = (t.numpy() for t in xy)
        for gap, warned in ((None, True), (0.5, False)):
            settings = {} if gap is None else {'warn_reference_held_out_shortfall_above': gap}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                nmi.dimensionality(x, y, n_restarts=2, embedding_dims=range(1, 6), show_progress=False, **settings)
            messages = [str(w.message) for w in caught if 'may then be too high' in str(w.message)]
            assert bool(messages) == warned
            if warned:
                assert 'dimensionality(warn_reference_held_out_shortfall_above=0.1) ' in messages[0]


    def test_the_two_shortfall_settings_give_the_same_verdict(self):
        """The check of the network at the chosen epoch and the check of the reference networks warn for the same
        pair of a training value and a held-out value under the same share."""
        from neural_mi.training.epochs import falls_short
        for trained, held, share in [(1.0, 0.4, 0.5), (1.0, 0.6, 0.5), (1.0, 0.85, 0.1), (1.0, 0.95, 0.1),
                                     (2.0, 1.2, 0.3), (2.0, 1.5, 0.3), (0.0, -0.1, 0.1)]:
            network = falls_short(trained, held, 0.0, None, warn_held_out_shortfall_above=share, above_zero_se=0.0)
            reference = [{'channel_split_id': 0, 'train_mi': trained, 'test_mi': held}]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                dim._warn_about_fits([], reference, {}, {0: trained}, {}, 0.1, share)
            assert any('may then be too high' in str(w.message) for w in caught) == network, (trained, held, share)


class TestSettings:
    def test_the_analysis_trains_a_hybrid_critic_to_convergence(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(2))
        analyse(monkeypatch, fake, *xy, embedding_dims=[1, 2, 3])
        p = fake.params[0]
        assert p['critic'] == 'hybrid' and p['max_epochs'] == 500 and p['patience'] == 50

    def test_the_hybrid_critic_is_layer_normalised_here_only(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(2))
        analyse(monkeypatch, fake, *xy, embedding_dims=[1, 2, 3])
        assert fake.params[0]['norm_layer'] == 'layer'
        fake = FakeFits(saturating_at(2))
        monkeypatch.setattr(dim, '_fit', fake)
        with pytest.warns(UserWarning, match="critic='separable'"):
            run_dimensionality_analysis(xy[0], {'critic': 'separable', 'norm_layer': 'auto'},
                                        y_data=xy[1], embedding_dims=[1, 2, 3])
        assert fake.params[0]['norm_layer'] == 'auto'

    def test_a_norm_you_chose_is_kept(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(2))
        monkeypatch.setattr(dim, '_fit', fake)
        run_dimensionality_analysis(xy[0], {'norm_layer': 'none'}, y_data=xy[1],
                                    embedding_dims=[1, 2, 3], user_set_keys={'norm_layer'})
        assert fake.params[0]['norm_layer'] == 'none'

    def test_settings_you_chose_are_kept(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(2))
        monkeypatch.setattr(dim, '_fit', fake)
        run_dimensionality_analysis(xy[0], {'max_epochs': 7, 'patience': 3}, y_data=xy[1],
                                    embedding_dims=[1, 2, 3], user_set_keys={'max_epochs', 'patience'})
        assert fake.params[0]['max_epochs'] == 7 and fake.params[0]['patience'] == 3

    def test_halves_of_x_share_an_encoder_and_x_and_y_do_not(self, monkeypatch, xy):
        fake = FakeFits(saturating_at(2))
        analyse(monkeypatch, fake, xy[0], channel_split_method='spatial', embedding_dims=[1, 2, 3])
        assert fake.params[0]['use_shared_encoder'] is True
        fake = FakeFits(saturating_at(2))
        analyse(monkeypatch, fake, *xy, embedding_dims=[1, 2, 3])
        assert fake.params[0]['use_shared_encoder'] is False

    def test_a_concat_critic_is_refused_before_any_work(self, xy):
        """The analysis reads the critic's embedding of each side, which the concat critic does not give, in
        the call's critic or in any value of a grid."""
        with pytest.raises(ValueError, match=r"Model\(critic='concat'\) gives none"):
            nmi.dimensionality(xy[0], xy[1], model=nmi.Model(critic='concat'), show_progress=False)
        with pytest.raises(ValueError, match=r"Model\(critic='concat'\) gives none"):
            nmi.dimensionality(xy[0], xy[1], sweep_grid={'critic': ['hybrid', 'concat']}, show_progress=False)

    def test_a_separable_critic_warns(self, monkeypatch, xy):
        monkeypatch.setattr(dim, '_fit', FakeFits(saturating_at(2)))
        with pytest.warns(UserWarning, match="critic='separable'"):
            run_dimensionality_analysis(xy[0], {'critic': 'separable'}, y_data=xy[1],
                                        embedding_dims=[1, 2, 3])

    def test_n_channel_splits_with_y_is_refused(self, xy):
        with pytest.raises(ValueError, match='applies without `y`'):
            run_dimensionality_analysis(xy[0], {}, y_data=xy[1], n_channel_splits=3)

    def test_n_channel_splits_with_a_fixed_split_is_refused(self, xy):
        with pytest.raises(ValueError, match='would repeat one split'):
            run_dimensionality_analysis(xy[0], {}, channel_split_method='spatial', n_channel_splits=3)

    def test_first_side_channels_with_another_split_method_is_refused(self, xy):
        with pytest.raises(ValueError, match=r"dimensionality\(channel_split_method='spatial'\) gives another"):
            run_dimensionality_analysis(xy[0], {}, channel_split_method='spatial', first_side_channels=[0, 1])

    def test_first_side_channels_with_n_channel_splits_is_refused(self, xy):
        with pytest.raises(ValueError, match=r'dimensionality\(first_side_channels=\[0, 1\]\) splits `x` the same way'):
            run_dimensionality_analysis(xy[0], {}, first_side_channels=[0, 1], n_channel_splits=3)

    def test_an_unknown_split_method_is_refused(self, xy):
        """A call refuses a division of the channels that the library does not have before any work."""
        with pytest.raises(ValueError, match=r'dimensionality\(channel_split_method=...\) must be one of'):
            nmi.dimensionality(xy[0], channel_split_method='zigzag', show_progress=False)

    @pytest.mark.parametrize('kwargs', [dict(embedding_dims=[2, 64]),
                                        dict(embedding_dims=[2, 8], reference_dim=8)])
    def test_a_grid_that_reaches_the_reference_is_refused(self, xy, kwargs):
        with pytest.raises(ValueError, match='must be smaller than the reference'):
            run_dimensionality_analysis(xy[0], {}, y_data=xy[1], **kwargs)


# ---------------------------------------------------------------------------
# Splitting X
# ---------------------------------------------------------------------------

class TestHalves:
    def test_random_draws_one_assignment_per_split(self):
        halves = halves_of(torch.randn(50, 8), n_channel_splits=4)
        assert len(halves) == 4 and all(a.shape == (50, 4, 1) and b.shape == (50, 4, 1) for a, b, _ in halves)

    def test_random_splits_divide_the_channels_differently(self, caplog):
        """Four channels divide into only three pairs of halves, so five splits become three distinct
        ones: quietly for the default count, with a warning for a count you chose."""
        x = torch.arange(4.).repeat(10, 1)
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            halves = halves_of(x, n_channel_splits=5)
        pairs = {frozenset((frozenset(a[0, :, 0].tolist()), frozenset(b[0, :, 0].tolist()))) for a, b, _ in halves}
        assert len(halves) == len(pairs) == 3 and 'only 3 different pairs' in caplog.text
        with pytest.warns(UserWarning, match='only 3 different pairs'):
            halves_of(x, n_channel_splits=5, splits_chosen=True)

    def test_spatial_splits_at_the_midpoint_once(self):
        x = torch.arange(24.).reshape(3, 8)
        [(a, b, _)] = halves_of(x, channel_split_method='spatial', n_channel_splits=5)
        assert torch.equal(a[..., 0], x[:, :4]) and torch.equal(b[..., 0], x[:, 4:])

    def test_lagged_pairs_x_with_itself_later(self):
        x = torch.arange(10.).reshape(10, 1).repeat(1, 2)
        [(a, b, _)] = halves_of(x, channel_split_method='lagged', temporal_lag=2)
        assert torch.equal(a[..., 0], x[:-2]) and torch.equal(b[..., 0], x[2:])

    @pytest.mark.parametrize('shape', [(20, 6), (20, 6, 3)])
    def test_first_side_channels_take_the_named_channels_and_the_rest(self, shape):
        x = torch.randn(*shape)
        [(a, b, _)] = halves_of(x, first_side_channels=[0, 2, 4])
        rows = x if x.ndim == 3 else x[..., None]
        assert torch.equal(a, rows[:, [0, 2, 4]]) and torch.equal(b, rows[:, [1, 3, 5]])

    def test_unequal_halves_turn_off_a_shared_encoder_the_user_chose_with_a_warning(self):
        with pytest.warns(UserWarning, match='gives a first half with'):
            [(_, _, params)] = halves_of(torch.randn(20, 5), {'use_shared_encoder': True}, first_side_channels=[0, 1],
                                         shared_chosen=True)
        assert params['use_shared_encoder'] is False

    def test_unequal_halves_turn_off_the_shared_encoder_of_the_analysis_quietly(self, caplog, recwarn):
        with caplog.at_level(logging.INFO, logger='neural_mi'):
            [(_, _, params)] = halves_of(torch.randn(20, 5), {'use_shared_encoder': True}, 'spatial',
                                         shared_chosen=False)
        assert params['use_shared_encoder'] is False
        assert 'gives a first half with' in caplog.text and not recwarn

    @pytest.mark.parametrize('indices, match', [
        ([0, 9], 'must be a list of different channel indices from 0 to 3'), ([0, 1, 2, 3], 'holds every channel'), ([], 'is empty')])
    def test_bad_first_side_channels_are_refused(self, indices, match):
        with pytest.raises(ValueError, match=match):
            halves_of(torch.randn(20, 4), first_side_channels=indices)

    def test_image_splits_need_four_dimensional_input(self):
        with pytest.raises(ValueError, match='splits images and needs rows of shape'):
            halves_of(torch.randn(20, 4), channel_split_method='horizontal')

    @pytest.mark.parametrize('method, a_shape, b_shape', [
        ('horizontal', (5, 1, 2, 4), (5, 1, 2, 4)), ('vertical', (5, 1, 4, 2), (5, 1, 4, 2)),
        ('row_interleaved', (5, 1, 2, 4), (5, 1, 2, 4)), ('column_interleaved', (5, 1, 4, 2), (5, 1, 4, 2)),
        ('diagonal', (5, 1, 10), (5, 1, 6)), ('antidiagonal', (5, 1, 10), (5, 1, 6))])
    def test_image_splits_cut_the_picture(self, method, a_shape, b_shape):
        [(a, b, _)] = halves_of(torch.randn(5, 1, 4, 4), channel_split_method=method)
        assert tuple(a.shape) == a_shape and tuple(b.shape) == b_shape

    def test_triangular_splits_refuse_a_convolutional_encoder(self):
        with pytest.raises(ValueError, match='triangles of pixels'):
            halves_of(torch.randn(5, 1, 4, 4), {'encoder': 'cnn2d'}, 'diagonal')


# ---------------------------------------------------------------------------
# Through the call
# ---------------------------------------------------------------------------

SMALL = dict(n_restarts=1, reference_dim=4, embedding_dims=[1, 2],
             training=nmi.Training(max_epochs=3, batch_size=64), model=nmi.Model(hidden_dim=16),
             show_progress=False)


def _data():
    return nmi.generators.generate_nonlinear_from_latent(400, 2, 6, 1.0, seed=0, use_torch=False)[:2]


def test_run_returns_the_curve_and_the_reading():
    x, y = _data()
    r = nmi.dimensionality(x, y, output=nmi.Output(return_embeddings=True), seed=0, **SMALL)
    df = r.dataframe
    assert list(df['embedding_dim']) == [1, 2, 4]
    assert {'best_restart_mi', 'mi_running_max', 'channel_split_id', 'n_repeats'} <= set(df.columns)
    assert (np.diff(df['mi_running_max']) >= 0).all()
    assert r.get('dimension_at_most') in (1, 2, 4)
    entry = r.details[0]
    assert set(entry['embeddings']) == {(0, 1, 0), (0, 2, 0), (0, 4, 0)}
    assert 0 in entry['embeddings_at_reported_dim']
    r.summary()
    r.plot(show=False)


def test_an_embedding_dim_set_on_the_model_is_reported_as_ignored():
    x, y = _data()
    settings = dict(SMALL, model=nmi.Model(hidden_dim=16, embedding_dim=8))
    with pytest.warns(UserWarning, match=r"Model\(embedding_dim=...\) \(dimensionality\(\) sets it from dimensionality\(embedding_dims=...\)\)"):
        nmi.dimensionality(x, y, seed=0, **settings)


def test_an_encoder_of_its_own_for_y_is_reported_for_two_halves_of_one_recording_only():
    """Without ``y`` the second side is a half of X, and an encoder of its own for it is usually unintended. With
    ``y`` the two sides are two signals, as in mi()."""
    x, y = _data()
    settings = dict(SMALL, model=nmi.Model(hidden_dim=16, hidden_dim_y=8, use_shared_encoder=False), seed=0)

    def said(*signals):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.dimensionality(*signals, **settings)
        return [str(w.message) for w in caught if 'two halves of the same recording' in str(w.message)]
    [message] = said(x)
    assert message.startswith('Model(hidden_dim_y=...) was set for dimensionality().')
    assert said(x, y) == []


@pytest.mark.parametrize('settings, match', [
    (dict(n_restarts=0), r'dimensionality\(n_restarts=...\) must be a whole number of at least 1. It is 0.'),
    (dict(n_channel_splits=0), r'dimensionality\(n_channel_splits=...\) must be a whole number of at least 1 or None. '
                               r'It is 0.'),
    (dict(plateau_fraction=1.5), r'dimensionality\(plateau_fraction=\.\.\.\) must be a number above 0.0 and at most '
                                 r'1.0. It is 1.5.'),
    (dict(reference_dim=1), r"dimensionality\(reference_dim=...\) must be a whole number of at least 2, 'auto' or None. "
                            r"It is 1."),
    (dict(reference_dim='large'), r"dimensionality\(reference_dim=\.\.\.\) must be a whole number of at least 2, 'auto' "
                                  r"or None. It is 'large'."),
    (dict(embedding_dims='all'), r"dimensionality\(embedding_dims=\.\.\.\) must be a list, a tuple or a range of one or "
                                 r"more whole numbers of at least 1, 'auto' or None"),
    (dict(embedding_dims=[0, 2]), r"dimensionality\(embedding_dims=\.\.\.\) must be a list, a tuple or a range of one "
                                  r"or more whole numbers of at least 1"),
    (dict(embedding_dims=[]), r"dimensionality\(embedding_dims=\.\.\.\) must be a list, a tuple or a range of one or "
                              r"more whole numbers of at least 1")])
def test_bad_settings_are_refused_before_any_fit(settings, match):
    x, y = _data()
    with pytest.raises(ValueError, match=match):
        nmi.dimensionality(x, show_progress=False, **settings)


@pytest.mark.parametrize('asked, match', [({'sweep_grid': {'embedding_dim': [2, 4]}}, 'embedding_dims'),
                                          ({'n_repeats': 2}, 'n_restarts')])
def test_the_grid_cannot_vary_what_the_analysis_varies(asked, match):
    x, y = _data()
    with pytest.raises(ValueError, match=match):
        nmi.dimensionality(x, y, **asked, **SMALL)


def test_a_split_whose_networks_all_fail_has_no_dimension_and_says_so(monkeypatch):
    """A fit that failed to train has no value. A split whose fits all failed has no plateau, so nothing stops
    its grid early and it has no reported dimension. The warning says that its networks failed, not that its
    views share no information."""
    from neural_mi.exceptions import TrainingError
    from neural_mi.training.trainer import Trainer

    def train(self, dataset, settings):
        raise TrainingError("Training aborted: the test stops this network.")

    monkeypatch.setattr(Trainer, 'train', train)
    rng = np.random.default_rng(0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.dimensionality(rng.standard_normal((400, 4)), reference_dim=8, n_channel_splits=1,
                                    n_restarts=1, model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                                    training=nmi.Training(max_epochs=1, batch_size=64), n_workers=1,
                                    show_progress=False, seed=0)
    messages = [str(w.message) for w in caught]
    assert any('every network of split(s) [0] failed to train' in m for m in messages)
    assert not any('share no information' in m for m in messages)
    assert not result.get('has_stopped_early') and math.isnan(result.get('plateau_mi')[0])


def test_dimensionality_of_one_record_splits_its_channels_on_its_clock():
    """The second half of the channels of X reads with the clock of X, and a list of spike trains splits into lists
    of spike trains. The lagged split keeps the times of the first half for both halves."""
    import neural_mi as nmi
    rng = np.random.default_rng(0)
    spikes = [np.sort(rng.uniform(0, 60, 600)) for _ in range(4)]
    t = np.arange(0, 60, 0.01)
    c = np.sin(t)[:, None] + 0.1 * rng.normal(size=(len(t), 4))
    fast = dict(embedding_dims=[1, 2], training=nmi.Training(max_epochs=1), show_progress=False, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for record in (nmi.Spikes(spikes, bin_size=0.05), nmi.Continuous(c, timestamps=t)):
            assert nmi.dimensionality(record, window_size=0.3, **fast).get('dimension_at_most') is not None
        nmi.dimensionality(nmi.Continuous(c, timestamps=t), window_size=0.3, channel_split_method='lagged',
                           temporal_lag=5, **fast)
    with pytest.raises(ValueError, match="Spike times have no samples"):
        nmi.dimensionality(nmi.Spikes(spikes, bin_size=0.05), window_size=0.3, channel_split_method='lagged',
                           temporal_lag=5, **fast)


class TestARestartThatFailed:
    """A network that failed to train has no value (NaN). The spread of the restarts and the choice of the best
    restart leave it out in every order of the restarts. The result keeps the embeddings of the best restart."""

    @staticmethod
    def _curve(order):
        """Below k = 3 the three restarts give ``order`` as a share of the curve."""
        return lambda k, s, r: TOTAL * min(k, 3) / 3 * (order[r] if k < 3 else 1.0)

    @pytest.mark.parametrize('order', list(itertools.permutations((math.nan, 0.5, 1.0))))
    def test_restarts_that_disagree_warn_in_every_order(self, monkeypatch, xy, order):
        with pytest.warns(UserWarning, match='below the reported dimension differ by more than'):
            analyse(monkeypatch, FakeFits(self._curve(order)), *xy, embedding_dims=range(1, 6), n_restarts=3)

    @pytest.mark.parametrize('order', list(itertools.permutations((math.nan, 1.0, 1.0))))
    def test_restarts_that_agree_do_not_warn(self, monkeypatch, xy, order):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            analyse(monkeypatch, FakeFits(self._curve(order)), *xy, embedding_dims=range(1, 6), n_restarts=3)
        assert not [w for w in caught if 'differ by more than' in str(w.message)]

    @pytest.mark.parametrize('order', list(itertools.permutations((math.nan, 0.99, 1.0))))
    def test_the_embeddings_at_the_reported_dimension_are_those_of_the_best_restart(self, monkeypatch, order):
        class WithEmbeddings(FakeFits):
            def __call__(self, views, ks, n_restarts):
                fits = yield from super().__call__(views, ks, n_restarts)
                for f in fits:
                    if not math.isnan(f['train_mi']):
                        f['embeddings_x'] = np.full((2, 1), float(f['repeat_id']))
                return fits

        fake = WithEmbeddings(lambda k, s, r: TOTAL * min(k, 3) / 3 * order[r])
        monkeypatch.setattr(dim, '_fit', fake)
        x, y = np.random.default_rng(0).standard_normal((2, 200, 6))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.dimensionality(x, y, embedding_dims=[1, 2, 3, 4], n_restarts=3,
                                        output=nmi.Output(return_embeddings=True), show_progress=False, device='cpu',
                                        seed=0)
        found = result.details[0]['embeddings_at_reported_dim'][0]
        assert found['embeddings_x'][0, 0] == order.index(1.0)


class _OwnEncoder(torch.nn.Module):
    """An encoder of the caller, one linear layer on the flat row."""

    def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers):
        super().__init__()
        self.net = torch.nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.net(x.flatten(1))


class TestASettingOfTheSecondHalf:
    """Without ``y`` the two halves of X share one encoder by default. A setting that asks for a second encoder gives
    each half an encoder of its own, whether the halves have one width (4 channels) or two (3 channels)."""

    OF_THE_SECOND_HALF = {'encoder_y': 'mlp', 'custom_encoder_y': _OwnEncoder, 'hidden_dim_y': 16, 'n_layers_y': 2,
                          'embedding_dim_y': 3}

    @staticmethod
    def _call(n_channels, grid=None, **model):
        """The result and the warnings about the two halves of a call on ``n_channels`` channels."""
        x = _data()[0][:200, :n_channels]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.dimensionality(
                x, model=nmi.Model(**{'hidden_dim': 8, 'n_layers': 1, **model}), sweep_grid=grid, n_restarts=1,
                reference_dim=2, embedding_dims=[1], channel_split_method='spatial', seed=0, device='cpu',
                training=nmi.Training(max_epochs=2, batch_size=64), show_progress=False)
        return result, [str(w.message) for w in caught if 'two halves of the same recording' in str(w.message)]

    @staticmethod
    def _recorded(value):
        """The form of a setting in the record of a call. The record names a class by its module and its name."""
        return f'{__name__}.{value.__name__}' if isinstance(value, type) else value

    @staticmethod
    def _numbers(result, config_id=0):
        """The two values of every network of one configuration, in the order of the networks."""
        rows = result.repeats[result.repeats['config_id'] == config_id]
        return rows[['test_mi', 'train_mi']].to_numpy().tolist()

    def test_the_settings_are_those_that_the_critic_refuses_beside_a_shared_encoder(self):
        from neural_mi.models.factory import SECOND_ENCODER_SETTINGS, build_critic
        assert set(SECOND_ENCODER_SETTINGS) == set(self.OF_THE_SECOND_HALF)
        sizes = dict(input_dim_x=2, input_dim_y=2, n_channels_x=2, n_channels_y=2, use_shared_encoder=True)
        for name, value in self.OF_THE_SECOND_HALF.items():
            with pytest.raises(ValueError, match=rf"Model\({name}=...\) was set with Model\(use_shared_encoder=True\)"):
                build_critic('hybrid', {**sizes, name: value})

    @pytest.mark.parametrize('n_channels', [3, 4])
    @pytest.mark.parametrize('name', list(OF_THE_SECOND_HALF))
    def test_the_call_runs_with_an_encoder_for_each_half_and_says_so(self, name, n_channels):
        value = self.OF_THE_SECOND_HALF[name]
        result, [message] = self._call(n_channels, **{name: value})
        assert message.startswith(f'Model({name}=...) was set for dimensionality().')
        assert result.settings['use_shared_encoder'] is False
        assert result.settings[name] == self._recorded(value)
        # The networks are those of a call that asks for two encoders.
        asked, _ = self._call(n_channels, **{name: value, 'use_shared_encoder': False})
        assert self._numbers(result) == self._numbers(asked)

    @pytest.mark.parametrize('name', list(OF_THE_SECOND_HALF))
    def test_a_shared_encoder_that_the_caller_asks_for_is_refused_beside_it(self, name):
        with pytest.raises(ValueError, match=rf"Model\({name}=...\) was set with Model\(use_shared_encoder=True\)"):
            self._call(4, **{name: self.OF_THE_SECOND_HALF[name], 'use_shared_encoder': True})

    def test_the_halves_share_one_encoder_without_such_a_setting(self):
        default, said = self._call(4)
        shared, _ = self._call(4, use_shared_encoder=True)
        separate, _ = self._call(4, use_shared_encoder=False)
        assert said == [] and default.settings['use_shared_encoder'] is True
        assert self._numbers(default) == self._numbers(shared) != self._numbers(separate)

    @pytest.mark.parametrize('n_channels', [3, 4])
    @pytest.mark.parametrize('name, values, shared', [
        ('hidden_dim_y', [8, 16], False), ('hidden_dim_y', [None, 16], [True, False]),
        ('hidden_dim_y', [16, None], [False, True]), ('hidden_dim_y', [None], True),
        ('n_layers_y', [None, 0], [True, False]), ('encoder_y', ['mlp', None], [False, True]),
        ('custom_encoder_y', [None, _OwnEncoder], [True, False])])
    def test_each_configuration_of_a_grid_is_the_call_with_its_value(self, name, values, shared, n_channels):
        result, said = self._call(n_channels, grid={name: values})
        assert result.settings['use_shared_encoder'] == shared
        assert result.settings[name] == [self._recorded(value) for value in values]
        assert [message.split(' was set')[0] for message in said] == [f'Model({name}=...)'] * (shared is not True)
        for config_id, value in enumerate(values):
            alone, _ = self._call(n_channels, **({} if value is None else {name: value}))
            assert self._numbers(result, config_id) == self._numbers(alone), value

    def test_the_two_signals_of_a_call_with_y_keep_their_two_encoders(self):
        x, y = _data()
        settings = dict(SMALL, model=nmi.Model(hidden_dim=16, hidden_dim_y=8), seed=0)
        result = nmi.dimensionality(x[:200], y[:200], **settings)
        assert result.settings['use_shared_encoder'] is False
