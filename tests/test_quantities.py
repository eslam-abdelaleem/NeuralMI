# tests/test_quantities.py
"""The quantities that are the difference of several estimates, such as conditional MI and transfer entropy.

Each estimate is a term of the quantity. ``tests/test_known_answers.py`` compares the values with exact ones.
"""
import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.exceptions import InsufficientDataError
from tests.helpers import FAST, GAUSSIAN, KSG, noisy_copy, quietly, spike_trains, with_warnings

X, Y = noisy_copy(n=500, n_channels=1)
W = np.random.default_rng(5).standard_normal((500, 1))
# The calls of the functions whose value is a difference, and the columns of their terms.
DIFFERENCES = {
    'conditional_mi': (lambda **s: nmi.conditional_mi(X, Y, given=W, **s), ['mi_xw_y', 'mi_w_y']),
    'transfer_entropy': (lambda **s: nmi.transfer_entropy(source=X, target=Y, history_window=1, **s),
                         ['mi_both_pasts_target_future', 'mi_target_past_target_future']),
    'conditional_transfer_entropy': (
        lambda **s: nmi.conditional_transfer_entropy(source=X, target=Y, given=W, history_window=1, **s),
        ['mi_both_pasts_target_future', 'mi_target_past_target_future']),
    'interaction_information': (lambda **s: nmi.interaction_information(X, Y, W, **s), ['mi_xw_y', 'mi_x_y', 'mi_w_y']),
}


@pytest.mark.parametrize('name', DIFFERENCES)
def test_the_value_is_the_difference_of_its_terms(name):
    call, terms = DIFFERENCES[name]
    row = quietly(call, output=nmi.Output(units='nats'), **FAST).repeats.iloc[0]
    measured = row.get('estimate_raw', row['estimate'])
    assert measured == pytest.approx(row[terms[0]] - sum(row[term] for term in terms[1:]), abs=1e-6)


@pytest.mark.parametrize('name', DIFFERENCES)
def test_every_repeat_is_kept_and_the_result_averages_them(name):
    r = quietly(DIFFERENCES[name][0], n_repeats=3, **FAST)
    measured = r.repeats.get('estimate_raw', r.repeats['estimate'])
    assert len(measured) == 3 and r.dataframe['estimate_std'][0] == pytest.approx(measured.std())
    assert r.dataframe.get('estimate_raw_mean', r.dataframe['estimate_mean'])[0] == pytest.approx(measured.mean())


@pytest.mark.parametrize('call', [
    lambda k: nmi.active_information_storage(X, history_window=k, **GAUSSIAN),
    lambda k: nmi.predictive_information(X, history_window=k, **GAUSSIAN),
    lambda k: nmi.cross_predictive_information(source=X, target=Y, history_window=k, **GAUSSIAN),
    lambda k: nmi.transfer_entropy(source=X, target=Y, history_window=k, **GAUSSIAN),
    lambda k: nmi.conditional_transfer_entropy(source=X, target=Y, given=W, history_window=k, **GAUSSIAN)],
    ids=['storage', 'predictive', 'cross predictive', 'transfer', 'conditional transfer'])
def test_a_history_has_at_least_one_step(call):
    assert np.isfinite(quietly(call, 1).estimate)
    with pytest.raises(ValueError, match='history_window'):
        call(0)


def test_offsets_that_leave_no_row_name_the_settings_that_set_them():
    spec = {'A': [('x', 0)], 'B': [('y', 600)]}
    for call, start, end in (
            (lambda: nmi.mi_rate(X, Y, history_window=2, half_window_x=1000, **GAUSSIAN),
             'history_window=2 and half_window_x=1000 set span -1000 to 1000', 'Shorter windows or a longer recording'),
            (lambda: nmi.transfer_entropy(source=X, target=Y, history_window=2, lag=600, **GAUSSIAN),
             'history_window=2, future_window=1 and lag=600 set span -2 to 600', 'A lag closer to 0 or a longer'),
            (lambda: nmi.custom_quantity({'x': X, 'y': Y}, spec, **GAUSSIAN),
             'spec=... set span 0 to 600', 'Offsets closer to each other or a longer recording')):
        with pytest.raises(InsufficientDataError) as refused:
            quietly(call)
        assert start in str(refused.value) and end in str(refused.value)


def test_a_value_below_zero_is_reported_as_zero_with_the_measured_one_beside_it():
    r, texts = with_warnings(nmi.conditional_mi, W, Y, given=X, **KSG)
    assert r.repeats['estimate_raw'][0] < 0 == r.estimate and any('reported as 0' in text for text in texts)


def test_interaction_information_keeps_its_sign():
    r = quietly(nmi.interaction_information, X, Y, X + 0.1 * W, **GAUSSIAN)
    assert r.estimate < -0.1


def test_a_small_difference_of_large_terms_gives_a_warning():
    """The error of each term is a small part of the term and a large part of the difference."""
    r, texts = with_warnings(nmi.conditional_mi, X + 0.1 * W, Y, given=X, model=nmi.Model(hidden_dim=16),
                             training=nmi.Training(max_epochs=20), device='cpu', seed=0, show_progress=False)
    assert r.dataframe['error_amplification'][0] > 10
    assert any('error-amplification factor' in text for text in texts)


def test_both_directions_of_transfer_entropy():
    """The source drives the target one step later."""
    source = np.random.default_rng(0).standard_normal((3000, 1))
    target = np.r_[np.zeros((1, 1)), source[:-1]] + np.random.default_rng(1).standard_normal((3000, 1))
    row = nmi.transfer_entropy(source=source, target=target, history_window=1, both_directions=True,
                               **GAUSSIAN).dataframe.iloc[0]
    assert row['estimate_mean'] == pytest.approx(0.5, abs=0.06) and row['estimate_reverse_mean'] < 0.02
    assert row['directionality_index_mean'] > 0.9


def test_a_signal_may_be_conditioned_on_labels():
    """The label shifts both signals. Given the label they are independent."""
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, 3000)
    x, y = (4.0 * label[:, None] + rng.standard_normal((3000, 1)) for _ in range(2))
    call = dict(window_size=1, **GAUSSIAN)
    plain = nmi.mi(nmi.Continuous(x), nmi.Continuous(y), **call).estimate
    given = quietly(nmi.conditional_mi, nmi.Continuous(x), nmi.Continuous(y), given=nmi.Categorical(label),
                    **call).estimate
    assert plain > 0.5 and given < 0.02


def test_spikes_over_time_are_read_in_their_bins():
    source, target = spike_trains(seed=0), spike_trains(seed=1)
    r = quietly(nmi.transfer_entropy, source=nmi.Spikes(source, bin_size=0.1), target=nmi.Spikes(target, bin_size=0.1),
                history_window=3, **FAST)
    assert np.isfinite(r.estimate)
    records = dict(source=nmi.Spikes(source), target=nmi.Spikes(target), history_window=3)
    with pytest.raises((TypeError, ValueError), match='bin_size'):
        nmi.transfer_entropy(**records, **FAST)
    assert len(quietly(nmi.transfer_entropy, **records, sweep_grid={'bin_size': [0.1, 0.2]}, **FAST).dataframe) == 2


def test_a_custom_quantity_warns_about_a_signal_that_no_group_reads():
    spec = {'A': [('x', 0)], 'B': [('y', 0)]}
    _, texts = with_warnings(nmi.custom_quantity, {'x': X, 'y': Y, 'w': W}, spec, **GAUSSIAN)
    assert any('`w`' in text for text in texts)


def test_a_custom_quantity_with_an_unknown_signal_stops():
    with pytest.raises((KeyError, ValueError), match='spec references `z`'):
        nmi.custom_quantity({'x': X, 'y': Y}, {'A': [('z', 0)], 'B': [('y', 0)]}, **GAUSSIAN)


def test_the_two_signals_of_a_direction_are_named():
    """The value changes when the two signals change places, so the call names them."""
    with pytest.raises(TypeError):
        nmi.transfer_entropy(X, Y, history_window=1, **GAUSSIAN)
