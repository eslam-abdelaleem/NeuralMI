"""Every quantity combined from separately trained networks reads its terms by one rule.

``quantity.combine_terms`` pairs the terms' repeats by position. A term whose
network measured something enters as measured. A term whose network learned
nothing distinguishable from zero enters as 0, with a warning naming it. A term
whose network read negative on its training rows while its held-out value
stood clearly above zero has two readings that contradict each other: it has
no value, and neither has its repeat. The trainer words its own warning by the
same line (``epochs.stands_above_zero``).
"""
import math
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from neural_mi.analysis.assemble import aggregate
from neural_mi.analysis.quantity import combine_terms, term_values
from neural_mi.exceptions import DifferenceWarning
from neural_mi.defaults import default_of
from neural_mi.training.epochs import stands_above_zero

CLEAR_SE = default_of('above_zero_se')


def _net(raw, test=0.5, test_eval_rows=1000, nothing=False):
    """One network's result as the trainer reports it, in nats: the reported value is 0 when the network
    learned nothing or its training-side value came out negative, with the measured one in train_mi_raw."""
    reported = 0.0 if nothing or raw < 0 else raw
    return {'train_mi': reported, 'train_mi_raw': raw, 'test_mi': test, 'test_eval_rows': test_eval_rows,
            'is_all_negative': nothing}


# A network whose held-out value stood clearly above zero and whose training-side value then came out
# negative: the conditioning term of the mi_rate run that reported its joint term alone (2.41 for 0.17).
CONTRADICTING = _net(-0.05, test=1.29)
# A network that learned nothing, as a term that is zero does.
NOTHING = _net(0.2, test=-0.01, nothing=True)
# Both readings within noise of zero: 0.001 nats held out on 100 rows is far inside 3 standard errors.
WITHIN_NOISE = _net(-0.0002, test=0.001, test_eval_rows=100)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = fn(*args, **kwargs)
    return out, [w for w in caught if issubclass(w.category, DifferenceWarning)]


class TestStandsAboveZero:

    def test_the_line_is_clear_se_standard_errors(self):
        # sqrt(2 I / N) is the standard error of I nats on N rows, so I > CLEAR_SE sqrt(2 I / N)
        # is I > 2 CLEAR_SE^2 / N.
        line = 2 * CLEAR_SE ** 2 / 1000
        assert stands_above_zero(1.01 * line, 1000)
        assert not stands_above_zero(0.99 * line, 1000)

    @pytest.mark.parametrize('value', [0.0, -0.3, math.nan, None])
    def test_no_value_at_or_below_zero_stands_above_it(self, value):
        assert not stands_above_zero(value, 1000)

    def test_without_a_row_count_any_value_above_zero_counts(self):
        assert stands_above_zero(1e-6, None)


class TestTermValues:

    def test_a_measured_term_enters_as_measured(self):
        assert term_values([_net(0.4)]) == ([0.4], ['measured'])

    def test_a_network_that_learned_nothing_enters_as_zero_not_as_its_overfit_value(self):
        assert term_values([NOTHING]) == ([0.0], ['nothing'])

    def test_a_negative_reading_within_noise_of_zero_learned_nothing(self):
        assert term_values([WITHIN_NOISE]) == ([0.0], ['nothing'])

    def test_a_negative_reading_against_a_clear_held_out_value_fails(self):
        values, states = term_values([CONTRADICTING])
        assert math.isnan(values[0]) and states == ['failed']

    def test_a_repeat_without_a_value_fails(self):
        values, states = term_values([{'no_value': True}, {'train_mi': math.nan}])
        assert all(math.isnan(v) for v in values) and states == ['failed', 'failed']

    def test_an_estimate_without_a_network_is_a_measurement_whatever_its_sign(self):
        # A KSG term has no held-out reading, and a negative value is its bias around zero.
        assert term_values([{'train_mi': -0.01}]) == ([-0.01], ['measured'])


class TestCombineTerms:

    @staticmethod
    def _terms(joint, marginal):
        return [('J', 'j', joint, 1), ('M', 'm', marginal, -1)]

    def test_a_failed_term_fails_its_repeat_and_only_that_repeat(self):
        combined = combine_terms(self._terms([_net(1.0), _net(1.2), _net(1.4)],
                                             [_net(0.4), CONTRADICTING, _net(0.5)]))
        per_repeat = combined['per_repeat']
        assert per_repeat[0] == pytest.approx(0.6) and per_repeat[2] == pytest.approx(0.9)
        assert math.isnan(per_repeat[1])
        # Every term of the failed repeat is NaN, the healthy joint term included.
        assert math.isnan(combined['components']['j'][1]) and math.isnan(combined['components']['m'][1])
        assert combined['failed'] == [[], ['m'], []]
        assert combined['means'] == {'j': pytest.approx(1.2), 'm': pytest.approx(0.45)}
        assert combined['value'] == pytest.approx(0.75)

    def test_a_term_that_learned_nothing_enters_as_zero(self):
        combined = combine_terms(self._terms([_net(0.8)], [NOTHING]))
        assert combined['per_repeat'] == [pytest.approx(0.8)]
        assert combined['nothing'] == [['m']] and combined['failed'] == [[]]

    def test_with_every_repeat_failed_there_is_no_value(self):
        combined = combine_terms(self._terms([_net(1.0)], [CONTRADICTING]))
        assert math.isnan(combined['value'])
        assert all(math.isnan(v) for v in combined['means'].values())

    def test_a_repeat_one_term_lacks_fails(self):
        combined = combine_terms(self._terms([_net(1.0), _net(1.1)], [_net(0.4)]))
        assert combined['failed'] == [[], ['m']]
        assert combined['value'] == pytest.approx(0.6)

    def test_one_warning_names_the_failed_terms_and_counts_their_repeats(self):
        _, caught = _caught(combine_terms, self._terms([_net(1.0), _net(1.2)], [CONTRADICTING, _net(0.5)]),
                            quantity_name='Q', warn=True)
        assert len(caught) == 1
        message = str(caught[0].message)
        assert message.startswith('Q: 1 of 2 repeats are left out') and 'I(M) in 1' in message

    def test_the_warning_gives_the_reason_of_each_term_without_a_value(self):
        """A network that failed to train is one reason and two values that contradict each other are another. The
        warning gives the reasons that came up, each with its terms and the number of their repeats."""
        failed = {'train_mi': math.nan}
        trained, contradict = 'failed to train or gave no value', 'contradict each other'
        [caught] = _caught(combine_terms, self._terms([_net(1.0), _net(1.2)], [failed, failed]), quantity_name='Q',
                           warn=True)[1]
        message = str(caught.message)
        assert f'{trained} (I(M) in 2)' in message and contradict not in message
        [caught] = _caught(combine_terms, self._terms([_net(1.0), _net(1.2)], [CONTRADICTING, _net(0.5)]),
                           quantity_name='Q', warn=True)[1]
        message = str(caught.message)
        assert 'clearly above zero (I(M) in 1). The two values' in message and trained not in message
        [caught] = _caught(combine_terms, self._terms([failed, _net(1.2)], [_net(0.5), CONTRADICTING]),
                           quantity_name='Q', warn=True)[1]
        message = str(caught.message)
        assert message.startswith('Q: 2 of 2 repeats are left out') and contradict in message
        assert f'{trained} (I(J) in 1)' in message and 'clearly above zero (I(M) in 1)' in message

    def test_a_call_whose_networks_fail_to_train_gives_that_reason(self):
        import neural_mi as nmi
        x, w, y = np.random.default_rng(0).standard_normal((3, 200, 1))
        result, caught = _caught(nmi.conditional_mi, x, y, given=w, n_repeats=2, seed=0, show_progress=False,
                                 training=nmi.Training(max_epochs=3, learning_rate=1e30))
        [message] = [str(w.message) for w in caught if 'repeats are left out' in str(w.message)]
        assert result.repeats['failed_term'].notna().all()
        assert 'failed to train or gave no value (I(X,W;Y) in 2, I(W;Y) in 2)' in message
        assert 'contradict each other' not in message

    def test_a_warning_names_the_terms_that_learned_nothing(self):
        _, caught = _caught(combine_terms, self._terms([_net(1.0), _net(1.2)], [NOTHING, WITHIN_NOISE]),
                            quantity_name='Q', warn=True)
        assert len(caught) == 1
        message = str(caught[0].message)
        assert 'learned nothing distinguishable from zero' in message and 'I(M) in 2' in message

    def test_measured_terms_and_an_unreported_combination_are_quiet(self):
        _, caught = _caught(combine_terms, self._terms([_net(1.0)], [_net(0.4)]), quantity_name='Q', warn=True)
        assert caught == []
        _, caught = _caught(combine_terms, self._terms([_net(1.0)], [CONTRADICTING]), quantity_name='Q')
        assert caught == []


class TestDifferenceOfTwoNetworks:
    """A difference of two terms, as conditional MI, transfer entropy and the quantities built on them, mi_rate
    among them, combine it (quantity.combine_results)."""

    @staticmethod
    def _difference(joint, marginal):
        from neural_mi.analysis.quantity import combine_results
        from neural_mi.analysis.quantity import QUANTITIES
        combined, caught = _caught(combine_results, QUANTITIES['conditional_mi'],
                                   {'mi_xw_y': joint, 'mi_w_y': marginal}, warn=True)
        return (combined['value'], combined['means']['mi_xw_y'], combined['means']['mi_w_y']), caught

    def test_a_contradicting_conditioning_term_no_longer_leaves_the_joint_term_alone(self):
        (difference, *_), caught = self._difference([_net(2.41, test=2.46)], [CONTRADICTING])
        assert math.isnan(difference)
        assert any('1 of 1 repeats are left out' in str(w.message) for w in caught)

    def test_the_other_repeats_still_give_the_value(self):
        (difference, mi_joint, mi_marginal), _ = self._difference(
            [_net(2.41), _net(4.83)], [CONTRADICTING, _net(4.66)])
        assert difference == pytest.approx(0.17)
        assert (mi_joint, mi_marginal) == (pytest.approx(4.83), pytest.approx(4.66))

    def test_a_conditioning_term_that_learned_nothing_enters_as_zero_and_says_so(self):
        (difference, *_), caught = self._difference([_net(0.9)], [NOTHING])
        assert difference == pytest.approx(0.9)
        assert any('I(W;Y) in 1' in str(w.message) and 'learned nothing' in str(w.message) for w in caught)


class TestInteractionInformation:

    def test_a_failed_term_fails_the_repeat(self, monkeypatch):
        from neural_mi.analysis import runner
        from neural_mi.analysis.quantity import QUANTITIES
        from tests.plan_factory import estimates_of
        # The tasks of the terms in the order of the kind: I(X,W;Y), I(X;Y), I(W;Y), two repeats each.
        canned = [_net(0.9), _net(0.8), _net(0.1), _net(0.1), CONTRADICTING, _net(0.2)]
        monkeypatch.setattr(runner, 'run_tasks', lambda tasks, *a, **k: canned[:len(tasks)])
        from collections import OrderedDict
        from neural_mi.data.plan import RowPlan, Stream
        plan = RowPlan(OrderedDict((name, Stream(torch.zeros(20, 1, 1))) for name in ('x', 'w', 'y')))
        kind = QUANTITIES['interaction_information']
        produced, caught = _caught(estimates_of, plan, kind, {'units': 'nats'}, {'repeat_id': [0, 1]})
        values = [row['estimate'] for row in produced['rows']]
        assert math.isnan(values[0]) and values[1] == pytest.approx(0.8 - 0.1 - 0.2)
        assert any('1 of 2 repeats are left out' in str(c.message) and 'I(W;Y) in 1' in str(c.message)
                   for c in caught)


class TestRepeatRows:

    @staticmethod
    def _rows(quantity, terms, back=None):
        from neural_mi.analysis.estimate import _difference_rows
        from neural_mi.analysis.quantity import QUANTITIES
        kind = QUANTITIES[{'transfer': 'transfer_entropy', 'conditional': 'conditional_mi',
                           'interaction': 'interaction_information'}.get(quantity, quantity)]
        raw = {term.raw: results for term, results in zip(kind.terms, terms)}
        if back is not None:
            raw.update({term.raw: results for term, results in zip(QUANTITIES[kind.reverse].terms, back)})
        n = len(terms[0])
        rows, _ = _difference_rows(kind, raw, 0, {}, [], list(range(n)), False,
                                   both_directions=back is not None)
        return rows

    def test_a_failed_repeat_is_nan_and_names_its_term(self):
        rows = self._rows('conditional', [[_net(1.0), _net(1.2)], [_net(0.4), CONTRADICTING]])
        assert rows[0]['estimate'] == pytest.approx(0.6) and rows[0]['failed_term'] is None
        assert math.isnan(rows[1]['estimate']) and math.isnan(rows[1]['mi_xw_y'])
        assert rows[1]['failed_term'] == 'mi_w_y'

    def test_the_reverse_direction_fails_on_its_own(self):
        rows = self._rows('transfer', [[_net(0.5)], [_net(0.1)]], back=[[_net(0.3)], [CONTRADICTING]])
        assert rows[0]['estimate'] == pytest.approx(0.4)
        assert math.isnan(rows[0]['estimate_reverse']) and math.isnan(rows[0]['directionality_index'])
        assert rows[0]['failed_term'] == 'mi_source_past_source_future'

    def test_the_row_counts_the_failed_repeats_and_averages_the_others(self):
        runs = pd.DataFrame({'config_id': [0, 0, 0], 'estimate': [0.6, math.nan, 0.8],
                             'estimate_raw': [0.6, math.nan, 0.8]})
        row = aggregate(runs, ['config_id']).iloc[0]
        assert row['n_repeats'] == 3 and row['n_failed_repeats'] == 1 and row['n_zero_repeats'] == 0
        assert row['estimate_mean'] == pytest.approx(0.7)
        assert row['estimate_std'] == pytest.approx(np.std([0.6, 0.8], ddof=1))


class TestRigorousRungs:

    def test_a_rung_whose_term_failed_is_left_out_like_one_that_produced_nothing(self):
        from neural_mi.analysis.ladder import _drop_rungs
        group = pd.DataFrame({'gamma': [1, 2, 2, 3, 3, 3],
                              'train_mi': [0.5, 0.4, math.nan, 0.3, 0.0, 0.35]})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            kept, n_dropped, _ = _drop_rungs(group, '', 0.5, 5)
        assert n_dropped == 2
        assert kept['train_mi'].tolist() == [0.5, 0.3, 0.35]           # gamma 2 lost half its rungs
        assert any('2 of 6 rungs of the gamma ladder produced nothing' in str(w.message) for w in caught)


def _spikes(rng, start, rate=5.0, end=200.0, n=3):
    return [np.sort(rng.uniform(start, end, rng.poisson(rate * (end - start)))) for _ in range(n)]


class TestTermsReadTheSameRows:
    """The terms of a difference are trained in separate tasks that build their rows from one plan. A repeat whose
    terms read different rows is refused, because its difference would compare different stretches of the data."""

    JOINT = {'count': 400, 'origin': 0.05, 'step': 0.5, 'spans': {'x': 0.5, 'y': 0.5}, 'kept': None}

    def test_terms_on_different_rows_are_refused(self):
        late = {**self.JOINT, 'count': 320, 'origin': 40.0}
        terms = [('XW;Y', 'mi_xw_y', [{**_net(0.3), '_row_identity': self.JOINT}], 1),
                 ('W;Y', 'mi_w_y', [{**_net(0.1), '_row_identity': late}], -1)]
        with pytest.raises(ValueError, match=r"Conditional MI: I\(XW;Y\) and I\(W;Y\) read different rows "
                                             r"\(400 rows starting at 0.05, one every 0.5, Y over 0.5, "
                                             r"against 320 rows starting at 40"):
            combine_terms(terms, quantity_name='Conditional MI')

    def test_every_repeat_is_checked(self):
        late = {**self.JOINT, 'origin': 40.0}
        terms = [('XW;Y', 'mi_xw_y', [{**_net(0.3), '_row_identity': self.JOINT}] * 2, 1),
                 ('W;Y', 'mi_w_y', [{**_net(0.1), '_row_identity': self.JOINT}, {**_net(0.1), '_row_identity': late}], -1)]
        with pytest.raises(ValueError, match='read different rows'):
            combine_terms(terms)

    def test_terms_on_the_same_rows_combine(self):
        terms = [('XW;Y', 'mi_xw_y', [{**_net(0.3), '_row_identity': self.JOINT}], 1),
                 ('W;Y', 'mi_w_y', [{**_net(0.1), '_row_identity': dict(self.JOINT)}], -1)]
        assert combine_terms(terms)['value'] == pytest.approx(0.2)

    @pytest.mark.parametrize('quantity', ['conditional', 'interaction'])
    def test_spike_times_with_a_late_w_read_one_plan(self, quantity):
        # Every term reads the rows of one plan of X, W and Y, which starts where the latest stream
        # starts: W, 40 s in.
        import neural_mi as nmi
        rng = np.random.default_rng(0)
        x, y, w = _spikes(rng, 0.0), _spikes(rng, 0.0), _spikes(rng, 40.0)
        x, y, w = nmi.Spikes(x), nmi.Spikes(y), nmi.Spikes(w)
        settings = dict(window_size=0.5, estimator=nmi.Estimator('ksg'), show_progress=False)
        result = (nmi.conditional_mi(x, y, given=w, **settings) if quantity == 'conditional'
                  else nmi.interaction_information(x, y, w, **settings))
        sizes = set(result.details[0]['trainings']['test_eval_rows'])
        assert len(sizes) == 1 and sizes.pop() <= 320

    @pytest.mark.parametrize('quantity', ['conditional', 'interaction'])
    def test_streams_on_one_grid_combine(self, quantity):
        import neural_mi as nmi
        rng = np.random.default_rng(0)
        x, w = rng.standard_normal((2000, 2)), rng.standard_normal((2000, 2))
        y = x + w + rng.standard_normal((2000, 2))
        settings = dict(estimator=nmi.Estimator('ksg'), show_progress=False)
        result = (nmi.conditional_mi(x, y, given=w, **settings) if quantity == 'conditional'
                  else nmi.interaction_information(x, y, w, **settings))
        assert np.isfinite(result.estimate)
